"""Store rendered sequences on disk so that rendering and method runs can happen on different machines.

A sequence is the dictionary returned by `render_and_verify_sequence` (images, depth, masks, poses, meshes and
ground truth). Every array is stored unchanged in one compressed .npz file; scalars and the metadata of each
item go into a JSON string. The world-normal images are not stored: neither the methods nor the metrics read them.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

SKIPPED_SEQ_KEYS = ("normal_world",)


def save_sequences(path: str | Path, items: list[dict]) -> None:
    """`items`: list of dicts with a 'seq' entry plus JSON-serialisable metadata ('assets' entries are dropped)."""
    arrays: dict[str, np.ndarray] = {}
    meta = []
    for i, item in enumerate(items):
        entry = {k: v for k, v in item.items() if k not in ("seq", "assets")}
        scalars = {}
        for key, val in item["seq"].items():
            if key in SKIPPED_SEQ_KEYS:
                continue
            if isinstance(val, np.ndarray):
                arrays[f"s{i:03d}__{key}"] = val
            else:
                scalars[key] = val
        entry["_seq_scalars"] = scalars
        meta.append(entry)
    arrays["__meta__"] = np.array(json.dumps(meta))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_sequences(path: str | Path) -> list[dict]:
    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"]))
        items = []
        for i, entry in enumerate(meta):
            seq = dict(entry.pop("_seq_scalars"))
            prefix = f"s{i:03d}__"
            for name in data.files:
                if name.startswith(prefix):
                    seq[name[len(prefix):]] = data[name]
            entry["seq"] = seq
            items.append(entry)
    return items
