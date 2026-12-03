"""The best method with 4PL heads vs its exact 2PL, on the expanded data (no training).

Run from PSN-IRT with the project Python (CPU is enough), during or after the run:
    python reports/expanded_ema_4pl_20261129/summarize.py
Reads only audited fits (VERIFICATION.json present, audit_scores.csv hash matching).
Writes per_seed.csv, paired_summary.csv, ensembles.csv and bounds.csv next to this file.
Equal subject/benchmark-pair Brier; negative differences mean the 4PL head is better.
Original items = original-cohort rows of the item holdout. Original-five / added-three /
all-eight LOBO = mean of the per-benchmark held-out scores, only when a seed has all of them.
Ensembles average the three seeds' probabilities before scoring.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / folder))
from expanded_data import ADDED, ORIGINAL
from full_data_training import sha
from verify_expanded_models import brier, check_receipt

RUN = ROOT / "results/expanded/expanded_ema_4pl_mps_20261129_v1"
PARENT = ROOT / "results/expanded/expanded_main_mps_20261114_v1"
GROUPS = (("original5", ORIGINAL), ("added3", ADDED), ("expanded8", ORIGINAL + ADDED))
METRICS = ["original_items", "original5_lobo", "added3_lobo", "expanded8_lobo"]


def audited(root, method, seed, fold):
    directory = root / method / ("seed" + str(seed)) / fold
    if not (directory / "VERIFICATION.json").exists():
        return None, None
    receipt = check_receipt(directory)
    assert sha(directory / "audit_scores.csv") == receipt["artifact_sha256"]["audit_scores.csv"]
    return directory, receipt


def scores(root, method, seed, fold):
    """Held-out equal-pair Brier for one audited fit: {cohort: value}, or None if not audited."""
    directory, _ = audited(root, method, seed, fold)
    if directory is None:
        return None
    table = pd.read_csv(directory / "audit_scores.csv")
    table = table[(table.predictor == method) & (table.partition == "heldout")]
    return dict(zip(table.cohort, table.equal_pair_Brier))


def macros(root, method, seed):
    item = scores(root, method, seed, "item_holdout")
    row = dict(original_items=item.get("original") if item else np.nan)
    for label, benchmarks in GROUPS:
        values = [scores(root, method, seed, "benchmark__" + b) for b in benchmarks]
        row[label + "_lobo"] = np.mean([v["all"] for v in values]) if all(values) else np.nan
    return row


def ensemble(root, method, seeds, fold, cohort=None):
    parts = []
    for seed in seeds:
        directory, _ = audited(root, method, seed, fold)
        if directory is None:
            return np.nan
        parts.append(pd.read_parquet(directory / "heldout_predictions.parquet").sort_values("row_id").reset_index(drop=True))
    base = parts[0]
    for other in parts[1:]:
        assert np.array_equal(other.row_id, base.row_id) and np.array_equal(other.response, base.response)
    mask = np.ones(len(base), bool) if cohort is None else (base.cohort == cohort).to_numpy()
    p = np.mean([q.probability.to_numpy() for q in parts], axis=0)
    return brier(base[mask], p[mask])["equal_pair_Brier"]


def main():
    manifest = json.loads((RUN / "manifest.json").read_text())
    seeds, folds, base = manifest["seeds"], manifest["folds"], manifest["baseline_method"]
    rows, bounds = [], []
    for spec in manifest["models"]:
        new = spec["name"]
        for seed in seeds:
            a, b = macros(RUN, new, seed), macros(PARENT, base, seed)
            rows.append(dict(method=new, seed=seed, **a, **{k + "_2pl": b[k] for k in METRICS},
                             **{k + "_diff": a[k] - b[k] for k in METRICS}))
            for fold in folds:
                _, receipt = audited(RUN, new, seed, fold)
                if receipt:
                    bounds.append(dict(method=new, seed=seed, fold=fold, max_prediction_error=receipt["max_prediction_error"],
                                       item_d_below_c=receipt["item_d_below_c"],
                                       heldout_item_d_below_c=receipt["heldout_item_d_below_c"]))
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(HERE / "per_seed.csv", index=False)
    pd.DataFrame(bounds).to_csv(HERE / "bounds.csv", index=False)
    summary = []
    for new, group in per_seed.groupby("method", sort=False):
        row = dict(method=new)
        for m in METRICS:
            d = group[m + "_diff"].dropna()
            row.update({m: group[m].mean(), m + "_2pl": group[m + "_2pl"].mean(), m + "_diff": d.mean(),
                        m + "_diff_sd": d.std(), m + "_better_seeds": f"{int((d < 0).sum())}/{len(d)}"})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(HERE / "paired_summary.csv", index=False)
    ens = []
    for method, root in [(s["name"], RUN) for s in manifest["models"]] + [(base, PARENT)]:
        row = dict(method=method, original_items=ensemble(root, method, seeds, "item_holdout", "original"))
        for label, benchmarks in GROUPS:
            row[label + "_lobo"] = np.mean([ensemble(root, method, seeds, "benchmark__" + b) for b in benchmarks])
        for b in ORIGINAL + ADDED:
            row[b] = ensemble(root, method, seeds, "benchmark__" + b)
        ens.append(row)
    ens = pd.DataFrame(ens)
    ens.to_csv(HERE / "ensembles.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(summary.round(4).to_string()); print()
    print(ens.round(4).to_string()); print()
    if bounds:
        print(pd.DataFrame(bounds).groupby("method")[["max_prediction_error", "item_d_below_c", "heldout_item_d_below_c"]].max())


if __name__ == "__main__":
    main()
