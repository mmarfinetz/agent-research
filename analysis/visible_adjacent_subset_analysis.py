from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.coupling import compute_coupling


SUBSETS = {
    "alive": None,
    "visible": "visible_ij == 1",
    "adjacent": "distance_ij == 1",
}


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _iter_manifest_entries(manifest_path: Path, split: str) -> Iterable[Mapping[str, object]]:
    manifest = pd.read_csv(manifest_path)
    required = {"condition", "seed", "path"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"{manifest_path} is missing required columns: {sorted(required)}")
    for _, row in manifest.iterrows():
        yield {
            "split": split,
            "condition": str(row["condition"]),
            "seed": int(row["seed"]),
            "path": _resolve(str(row["path"])),
        }


def _iter_heldout_entries(root: Path, conditions: Iterable[str]) -> Iterable[Mapping[str, object]]:
    for condition in conditions:
        condition_dir = root / condition
        if not condition_dir.exists():
            continue
        for seed_dir in sorted(condition_dir.glob("seed_*")):
            if not seed_dir.is_dir():
                continue
            seed = int(seed_dir.name.split("_", 1)[1])
            yield {
                "split": "heldout",
                "condition": condition,
                "seed": seed,
                "path": seed_dir,
            }


def _subset_frame(df: pd.DataFrame, subset_name: str) -> pd.DataFrame:
    frame = df[(df["alive_i"] == 1) & (df["alive_j"] == 1)]
    query = SUBSETS[subset_name]
    if query is not None:
        frame = frame.query(query)
    return frame


def _score_entry(entry: Mapping[str, object]) -> List[Dict[str, object]]:
    path = Path(entry["path"])
    pairwise_path = path / "pairwise_rollouts.csv"
    if not pairwise_path.exists():
        return []
    df = pd.read_csv(pairwise_path)
    if "evaluation_mode" in df.columns and (df["evaluation_mode"] == "policy_distribution").any():
        df = df[df["evaluation_mode"] == "policy_distribution"]
    rows: List[Dict[str, object]] = []
    for subset_name in SUBSETS:
        subset = _subset_frame(df, subset_name)
        rows.append(
            {
                "split": str(entry["split"]),
                "condition": str(entry["condition"]),
                "seed": int(entry["seed"]),
                "subset": subset_name,
                "C_policy": compute_coupling(
                    subset,
                    action_source="policy_probs",
                    filter_alive_i=False,
                    filter_alive_j=False,
                ),
                "rows": int(len(subset)),
                "ordered_pairs_with_rows": int(
                    subset[["agent_i", "agent_j"]].drop_duplicates().shape[0]
                )
                if not subset.empty
                else 0,
            }
        )
    return rows


def _condition_means(per_seed: pd.DataFrame) -> pd.DataFrame:
    return (
        per_seed.groupby(["split", "condition", "subset"], as_index=False)
        .agg(
            C_policy=("C_policy", "mean"),
            rows=("rows", "sum"),
            seed_count=("seed", "nunique"),
        )
        .sort_values(["split", "subset", "condition"])
        .reset_index(drop=True)
    )


def _shared_margins(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (split, subset), group in per_seed.groupby(["split", "subset"], sort=False):
        pivot = group.pivot_table(index="seed", columns="condition", values="C_policy", aggfunc="first")
        if {"independent", "shared_regen"}.issubset(pivot.columns):
            margins = pivot["shared_regen"] - pivot["independent"]
            rows.append(
                {
                    "split": str(split),
                    "subset": str(subset),
                    "comparison": "shared_regen_minus_independent",
                    "mean_margin": float(margins.mean()),
                    "positive_seeds": int((margins > 0).sum()),
                    "seed_count": int(margins.notna().sum()),
                }
            )
        if {"independent", "shared_regen_cc"}.issubset(pivot.columns):
            margins = pivot["shared_regen_cc"] - pivot["independent"]
            rows.append(
                {
                    "split": str(split),
                    "subset": str(subset),
                    "comparison": "shared_regen_cc_minus_independent",
                    "mean_margin": float(margins.mean()),
                    "positive_seeds": int((margins > 0).sum()),
                    "seed_count": int(margins.notna().sum()),
                }
            )
    return pd.DataFrame(rows).sort_values(["split", "subset", "comparison"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visible/adjacent subset coupling diagnostic.")
    parser.add_argument(
        "--development-manifest",
        default="runs/v0_87_train_seed01234_perseed_ceiling_bootstrap/bootstrap/manifest.csv",
    )
    parser.add_argument("--heldout-manifest", default="runs/v0_89_extended_heldout_seed5_14/manifest.csv")
    parser.add_argument("--heldout-root", default="runs/v0_89_extended_heldout_seed5_14/eval100")
    parser.add_argument("--output-dir", default="runs/v0_91_visible_adjacent_subset")
    parser.add_argument(
        "--heldout-conditions",
        default="independent,shared_regen,shared_regen_cc,hardcoded",
        help="Comma-separated held-out condition directories to scan.",
    )
    args = parser.parse_args()

    development_manifest = _resolve(args.development_manifest)
    heldout_manifest = _resolve(args.heldout_manifest)
    heldout_root = _resolve(args.heldout_root)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    heldout_conditions = [item.strip() for item in str(args.heldout_conditions).split(",") if item.strip()]
    heldout_entries = (
        list(_iter_manifest_entries(heldout_manifest, split="heldout"))
        if heldout_manifest.exists()
        else list(_iter_heldout_entries(heldout_root, heldout_conditions))
    )
    entries = [
        *_iter_manifest_entries(development_manifest, split="development"),
        *heldout_entries,
    ]
    rows: List[Dict[str, object]] = []
    for entry in entries:
        rows.extend(_score_entry(entry))

    per_seed = pd.DataFrame(rows).sort_values(["split", "condition", "seed", "subset"]).reset_index(drop=True)
    means = _condition_means(per_seed)
    margins = _shared_margins(per_seed)

    per_seed.to_csv(output_dir / "per_seed_subset_coupling.csv", index=False)
    means.to_csv(output_dir / "condition_subset_means.csv", index=False)
    margins.to_csv(output_dir / "subset_margins.csv", index=False)
    summary = {
        "development_manifest": str(development_manifest),
        "heldout_manifest": str(heldout_manifest) if heldout_manifest.exists() else None,
        "heldout_root": str(heldout_root),
        "entries": len(entries),
        "subsets": list(SUBSETS),
        "margins": margins.to_dict(orient="records"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
