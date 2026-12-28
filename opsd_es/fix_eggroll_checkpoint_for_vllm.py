#!/usr/bin/env python3
"""Remove EggRoll master_weight buffers from HF safetensors checkpoints for vLLM."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from tempfile import TemporaryDirectory
from pathlib import Path


def _signature(folder):
    """Catch replaced checkpoints without hashing several GB per run."""
    return {f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in folder.iterdir()
            if f.is_file() and f.suffix in {".json", ".safetensors", ".jinja", ".txt"}}


def strip_master_weights(checkpoint_dir: Path, *, inplace: bool = False) -> Path:
    """Build inference weights off to the side. Never truncate a memory-mapped shard."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = checkpoint_dir.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if (source / ".vllm_stripped").is_file():
        return source
    target = source if inplace else source.with_name(source.name + "_vllm")
    signature = _signature(source)
    if not inplace and (target.exists() or target.is_symlink()):
        marker = target / ".vllm_stripped"
        if marker.is_file() and not target.is_symlink():
            info = json.loads(marker.read_text())
            if info.get("source") == signature and info.get("output") == _signature(target):
                return target
        raise FileExistsError(f"Unverified or stale conversion at {target}. Preserve it and use a fresh directory.")

    index_name = "model.safetensors.index.json"
    index_file = source / index_name
    index = json.loads(index_file.read_text()) if index_file.exists() else None
    shards = sorted(source.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No safetensors shards in {source}")
    removed, size = 0, 0
    weight_map = {}
    with TemporaryDirectory(prefix=".prepare-vllm-", dir=source.parent) as tmp:
        pending = Path(tmp)
        if not inplace:
            for f in source.iterdir():
                if f.is_file() and f.suffix in {".json", ".txt", ".jinja", ".model"} and f.name != index_name:
                    shutil.copy2(f, pending / f.name)
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as f:
                keys = f.keys()
                keep = {key: f.get_tensor(key) for key in keys if not key.endswith(".master_weight")}
                removed += len(keys) - len(keep)
                for key, tensor in keep.items():
                    if key in weight_map:
                        raise ValueError(f"Duplicate tensor {key} in {source}")
                    weight_map[key] = shard.name
                    size += tensor.numel() * tensor.element_size()
                # Always write to a new file, including for --inplace and symlinked shards.
                save_file(keep, pending / shard.name, metadata=f.metadata() or {"format": "pt"})
                del keep
        if not weight_map:
            raise ValueError(f"Checkpoint contains no inference tensors in {source}")
        if index is not None:
            expected = {k: v for k, v in index["weight_map"].items() if not k.endswith(".master_weight")}
            if weight_map != expected:
                raise ValueError(f"Checkpoint index does not match the saved tensors at {source}")
            index["weight_map"] = weight_map
            index.setdefault("metadata", {})["total_size"] = size
            (pending / index_name).write_text(json.dumps(index, indent=2) + "\n")
        if _signature(source) != signature:
            raise RuntimeError(f"Source changed during conversion at {source}")
        marker = pending / ".vllm_stripped"
        marker.write_text(json.dumps({"source": signature, "output": _signature(pending), "removed": removed}))
        if inplace:
            for shard in shards:
                (pending / shard.name).replace(source / shard.name)
            if index is not None:
                (pending / index_name).replace(index_file)
            marker.replace(source / marker.name)
        else:
            pending.rename(target)
    print(f"Stripped {removed} master weights in {target}", file=sys.stderr)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="modify checkpoint in place (default: write sibling *_vllm dir)",
    )
    args = parser.parse_args()
    out = strip_master_weights(args.checkpoint_dir, inplace=args.inplace)
    print(out)


if __name__ == "__main__":
    main()
