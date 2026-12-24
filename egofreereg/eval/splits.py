"""Entity-disjoint benchmark split definitions, leakage checks, and config hashing."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_FILE = ROOT / "configs" / "benchmark_splits_v3.json"


def load_split_manifest(path: str | Path = DEFAULT_SPLIT_FILE) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_v2_entities(scene_id: str) -> dict[str, str]:
    """Extract (bg_scene, rig_asset, def_entity) from a v2 `scene_id`."""
    parts = scene_id.split("__")
    bg = parts[0]
    if len(parts) == 3:
        rig, dfm = parts[1], parts[2]
    elif len(parts) == 2:
        tail = parts[1]
        if tail in ("ego_only", "rigid_only", "deform_only"):
            # Counterfactual twins share the foreground assets of their parent ScanNet room.
            parent_map = {
                "scene0707_00": ("003_cracker_box", "armchair"),
                "scene0708_00": ("004_sugar_box", "avocado"),
                "scene0709_00": ("006_mustard_bottle", "fox"),
            }
            rig, dfm = parent_map.get(bg, ("unknown", "unknown"))
        else:
            rig, dfm = "surgical_grasper_3d", tail
    else:
        rig, dfm = "unknown", "unknown"
    # Normalize patient identity so `4dct_P113` and `4dct_P113_deep` stay in the same group.
    patient = dfm[:-5] if dfm.endswith("_deep") else dfm
    return {"bg_scene": bg, "rig_asset": rig, "def_entity": dfm, "def_patient": patient}


def assign_v2_split(scene_id: str, manifest: dict[str, Any] | None = None) -> str:
    """Return 'dev' or 'test_holdout' for a v2 sequence `scene_id`."""
    mf = load_split_manifest() if manifest is None else manifest
    for split_name, spec in mf["v2_entity_splits"].items():
        if scene_id in spec["scene_ids"]:
            return split_name
    raise KeyError(f"scene_id not found in v2 split manifest: {scene_id}")


def verify_v2_splits_disjoint(records: list[dict[str, Any]] | None = None,
                              manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify dev and test_holdout share zero rooms, colons, YCB objects, deformable meshes, or CT patients."""
    mf = load_split_manifest() if manifest is None else manifest
    splits = mf["v2_entity_splits"]
    dev_ids = set(splits["dev"]["scene_ids"])
    test_ids = set(splits["test_holdout"]["scene_ids"])
    id_overlap = sorted(dev_ids & test_ids)

    def _collect(sids: set[str]):
        bgs, rigs, defs, pats = set(), set(), set(), set()
        for sid in sids:
            ent = parse_v2_entities(sid)
            bgs.add(ent["bg_scene"])
            rigs.add(ent["rig_asset"])
            defs.add(ent["def_entity"])
            pats.add(ent["def_patient"])
        return bgs, rigs, defs, pats

    d_bg, d_rig, d_def, d_pat = _collect(dev_ids)
    t_bg, t_rig, t_def, t_pat = _collect(test_ids)

    # Procedural surgical tool is intentionally documented as shared across Track-B/C.
    rig_shared = sorted(d_rig & t_rig)
    unexpected_rig_shared = [x for x in rig_shared if x != "surgical_grasper_3d"]

    report: dict[str, Any] = {
        "scene_id_overlap": id_overlap,
        "bg_scene_overlap": sorted(d_bg & t_bg),
        "rig_asset_overlap_unexpected": unexpected_rig_shared,
        "rig_asset_shared_documented": rig_shared,
        "def_entity_overlap": sorted(d_def & t_def),
        "def_patient_overlap": sorted(d_pat & t_pat),
        "ok": not (id_overlap or (d_bg & t_bg) or unexpected_rig_shared or (d_def & t_def) or (d_pat & t_pat)),
    }
    if records is not None:
        counts = {"dev": 0, "test_holdout": 0}
        unassigned = []
        for r in records:
            sid = r["scene_id"]
            if sid in dev_ids:
                counts["dev"] += 1
            elif sid in test_ids:
                counts["test_holdout"] += 1
            else:
                unassigned.append(sid)
        report["sequence_counts"] = counts
        report["unassigned"] = sorted(set(unassigned))
        report["ok"] = report["ok"] and not unassigned
        for sname, spec in splits.items():
            if "expected_count" in spec and counts[sname] != spec["expected_count"]:
                report["ok"] = False
                report.setdefault("count_mismatch", {})[sname] = {
                    "got": counts[sname],
                    "expected": spec["expected_count"],
                }
    return report


def filter_by_split(items: list[dict[str, Any]], split: str,
                    manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Filter sequence dicts or log records by 'all', 'dev', or 'test_holdout'."""
    if split == "all":
        return list(items)
    if split not in ("dev", "test_holdout"):
        raise ValueError(f"Unknown split: {split}")
    mf = load_split_manifest() if manifest is None else manifest
    return [it for it in items if assign_v2_split(it["scene_id"], mf) == split]


def config_hash(cfg: Any) -> str:
    """Short SHA-256 hash of a MethodConfig dataclass (or dict) for reproducible logging."""
    payload = asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else dict(cfg)
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def save_lockfile(out_dir: str | Path, payload: dict[str, Any]) -> Path:
    """Write evaluation lockfile (split, config_hash, code_mtime, noise specs) to new directory"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "split_lock.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p
