"""Padding and EOS cleanup for decoder-only on-policy generate."""

from __future__ import annotations

from collections.abc import Iterable

import torch


def collect_stop_token_ids(pad_token_id, eos_token_id) -> list[int]:
    ids: set[int] = set()
    for value in (pad_token_id, eos_token_id):
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            value = value.tolist()
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            ids.update(int(v) for v in value)
        else:
            ids.add(int(value))
    return sorted(ids)


def rollout_eos_ids(model, tokenizer):
    """Keep all model stop IDs. Qwen3 uses both end-of-message and end-of-text."""
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    return collect_stop_token_ids(tokenizer.eos_token_id, configured)


def generated_completions(output, prompt_width, eos_ids, pad_id):
    """Count the first sampled stop, even if it is also used for later padding."""
    tokens = output[:, prompt_width:]
    if not tokens.shape[1]:
        raise ValueError("Generation returned no completion tokens")
    _, mask = truncate_after_stop(tokens, eos_ids, pad_id)
    return [row[:n].detach() for row, n in zip(tokens, mask.sum(dim=1).tolist())]


def completion_logits(model, input_ids, attention_mask, prompt_width):
    """Return causal predictions from prompt_width - 1 through the penultimate token.

    With right padding, use the shortest prompt width and offset each row's
    completion inside this common window. Do not materialize the vocabulary
    projection for a long privileged prompt on Qwen3.
    """
    count = input_ids.shape[1] - prompt_width + 1
    if prompt_width < 1 or count < 2:
        raise ValueError("Scoring requires both a prompt and a completion")
    config = getattr(getattr(model, "module", model), "config", None)
    kwargs = {"logits_to_keep": count} if getattr(config, "model_type", None) == "qwen3" else {}
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs).logits
    if logits.shape[1] < count:
        raise ValueError("Model returned too few logits for the completion")
    return logits[:, -count:-1, :]


def repad_sequences(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    pad_token_id: int,
    padding_side: str,
    max_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuild a batch as left- or right-padded using the attention mask."""
    if padding_side not in ("left", "right"):
        raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side!r}")
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D, got shape {tuple(input_ids.shape)}")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
        attention_mask = attention_mask.masked_fill(input_ids == pad_token_id, 0)
    contents = []
    for row_ids, row_mask in zip(input_ids, attention_mask):
        kept = row_ids[row_mask.bool()]
        if kept.numel() == 0:
            kept = row_ids.new_full((1,), int(pad_token_id))
        contents.append(kept)
    max_len = max(row.numel() for row in contents)
    if max_length is not None:
        max_len = max(max_len, int(max_length))
    padded_rows = []
    mask_rows = []
    for kept in contents:
        n_pad = max_len - kept.numel()
        pad = kept.new_full((n_pad,), int(pad_token_id))
        zeros = torch.zeros(n_pad, dtype=attention_mask.dtype, device=kept.device)
        ones = torch.ones(kept.numel(), dtype=attention_mask.dtype, device=kept.device)
        if padding_side == "left":
            padded_rows.append(torch.cat([pad, kept], dim=0))
            mask_rows.append(torch.cat([zeros, ones], dim=0))
        else:
            padded_rows.append(torch.cat([kept, pad], dim=0))
            mask_rows.append(torch.cat([ones, zeros], dim=0))
    return torch.stack(padded_rows, dim=0), torch.stack(mask_rows, dim=0)


def truncate_after_stop(
    completion_ids: torch.Tensor,
    stop_token_ids: Iterable[int],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the first EOS/pad; replace tokens after it with pad.

    Returns (cleaned_ids, keep_mask) where keep_mask is 1 through the first
    stop token inclusive, and 0 afterwards. Rows with no stop stay 1.
    """
    if completion_ids.ndim == 1:
        completion_ids = completion_ids.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    out = completion_ids.clone()
    stop_ids = [int(x) for x in stop_token_ids]
    if out.numel() == 0 or not stop_ids:
        keep = torch.ones_like(out, dtype=torch.long)
        return (out.squeeze(0), keep.squeeze(0)) if squeeze else (out, keep)
    stop = torch.zeros_like(out, dtype=torch.bool)
    for sid in stop_ids:
        stop |= out == sid
    has_stop = stop.any(dim=-1)
    first = stop.to(dtype=torch.long).argmax(dim=-1)
    positions = torch.arange(out.shape[-1], device=out.device).unsqueeze(0)
    after = has_stop.unsqueeze(-1) & (positions > first.unsqueeze(-1))
    out = out.masked_fill(after, int(pad_token_id))
    keep = (~after).to(dtype=torch.long)
    if squeeze:
        return out.squeeze(0), keep.squeeze(0)
    return out, keep


def trim_token_list_after_stop(token_ids: list[int], stop_token_ids: Iterable[int]) -> list[int]:
    """Drop tokens after the first stop id, keeping that stop token."""
    stops = {int(x) for x in stop_token_ids}
    if not stops:
        return list(token_ids)
    for idx, token in enumerate(token_ids):
        if int(token) in stops:
            return token_ids[: idx + 1]
    return list(token_ids)


def build_distillation_inputs(inputs, generated_ids, generated_mask, pad_token_id):
    """Align the same completion with the last real token of both prompts."""
    width = inputs["student_prompt_length"]
    completion = generated_ids[:, width:]
    mask = generated_mask[:, width:]
    if completion.shape[1] == 0 or not mask.any(dim=1).all():
        raise ValueError("Empty on-policy completion cannot be scored")
    for role in ("student", "teacher"):
        ids = inputs[f"{role}_prompts"]
        attention = inputs[f"{role}_prompt_attention_mask"]
        # The logits at prompt_width - 1 predict the first completion token.
        # Right padding here would score that token from a padding position.
        if ids.size(0) > 1:
            ids, attention = repad_sequences(ids, attention, pad_token_id, "left", ids.shape[1])
        inputs[f"{role}_input_ids"] = torch.cat([ids, completion], dim=1)
        inputs[f"{role}_attention_mask"] = torch.cat([attention, mask], dim=1)
    labels = torch.full_like(inputs["student_input_ids"], -100)
    labels[:, width:] = completion.masked_fill(~mask.bool(), -100)
    inputs["labels"] = labels
