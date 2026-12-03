"""Summary tables for expanded-data runs (no training; CPU is enough).

Reads any run made by run_expanded_models.py (or a runner with the same layout) and writes,
for every method in it:
  summary.csv        mean and SD over seeds, and the probability-averaged seed ensemble, of
                     original/added item test and original-five/added-three/all-eight LOBO
  per_benchmark.csv  ensemble score for each held-out benchmark, with constant 0.5 and the
                     training success rate as references
Only audited fits are read (VERIFICATION.json present and the audit_scores.csv hash matching).
Equal subject/benchmark-pair Brier; lower is better.
Usage: python summarize_best_method.py RUN_DIR [RUN_DIR ...] --out reports/best_method
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from expanded_data import ADDED, ORIGINAL
from full_data_training import sha
from verify_expanded_models import brier, check_receipt

GROUPS = (("original5", ORIGINAL), ("added3", ADDED), ("all8", ORIGINAL + ADDED))


def fit(run, method, seed, fold):
    directory = run / method / ("seed" + str(seed)) / fold
    if not (directory / "VERIFICATION.json").exists():
        return None
    receipt = check_receipt(directory)
    assert sha(directory / "audit_scores.csv") == receipt["artifact_sha256"]["audit_scores.csv"]
    return directory


def heldout_scores(directory, method):
    table = pd.read_csv(directory / "audit_scores.csv")
    return table[(table.predictor == method) & (table.partition == "heldout")].set_index("cohort").equal_pair_Brier


def seed_row(run, method, seed):
    row = dict(method=method, seed=seed)
    item = fit(run, method, seed, "item_holdout")
    scores = heldout_scores(item, method) if item else {}
    row["original_items"], row["added_items"] = scores.get("original", np.nan), scores.get("added", np.nan)
    for label, benchmarks in GROUPS:
        values = [fit(run, method, seed, "benchmark__" + b) for b in benchmarks]
        row[label + "_lobo"] = (np.mean([heldout_scores(d, method)["all"] for d in values])
                                if all(values) else np.nan)
    return row


def ensemble(run, method, seeds, fold, cohort=None):
    """Score of the seeds' averaged probabilities, plus the two references, for one fold."""
    parts = []
    for seed in seeds:
        directory = fit(run, method, seed, fold)
        if directory is None:
            return None
        parts.append(pd.read_parquet(directory / "heldout_predictions.parquet").sort_values("row_id").reset_index(drop=True))
    base = parts[0]
    for other in parts[1:]:
        assert np.array_equal(other.row_id, base.row_id) and np.array_equal(other.response, base.response)
    mask = np.ones(len(base), bool) if cohort is None else (base.cohort == cohort).to_numpy()
    p = np.mean([q.probability.to_numpy() for q in parts], axis=0)
    table = pd.read_csv(fit(run, method, seeds[0], fold) / "audit_scores.csv")
    reference = table[(table.partition == "heldout") & (table.cohort == (cohort or "all"))].set_index("predictor").equal_pair_Brier
    return dict(model=brier(base[mask], p[mask])["equal_pair_Brier"],
                training_success_rate=reference["training global mean"], constant_half=reference["constant 0.5"])


def main(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    summary, benchmarks = [], []
    for run in runs:
        manifest = json.loads((run / "manifest.json").read_text())
        seeds = manifest["seeds"]
        for spec in manifest["models"]:
            method = spec["name"]
            per_seed = pd.DataFrame([seed_row(run, method, seed) for seed in seeds])
            row = dict(method=method, run=run.name, seeds=int(per_seed.all8_lobo.notna().sum()))
            for column in per_seed.columns.drop(["method", "seed"]):
                row[column + "_mean"], row[column + "_sd"] = per_seed[column].mean(), per_seed[column].std()
            items = {c: ensemble(run, method, seeds, "item_holdout", c) for c in ("original", "added")}
            row["original_items_ensemble"] = items["original"]["model"] if items["original"] else np.nan
            row["added_items_ensemble"] = items["added"]["model"] if items["added"] else np.nan
            folds = {b: ensemble(run, method, seeds, "benchmark__" + b) for b in ORIGINAL + ADDED}
            for label, group in GROUPS:
                row[label + "_lobo_ensemble"] = (np.mean([folds[b]["model"] for b in group])
                                                 if all(folds[b] for b in group) else np.nan)
            summary.append(row)
            for b, value in folds.items():
                if value:
                    benchmarks.append(dict(method=method, benchmark=b, cohort="original" if b in ORIGINAL else "added",
                                           ensemble=value["model"], training_success_rate=value["training_success_rate"],
                                           constant_half=value["constant_half"]))
    summary, benchmarks = pd.DataFrame(summary), pd.DataFrame(benchmarks)
    summary.to_csv(out / "summary.csv", index=False)
    benchmarks.to_csv(out / "per_benchmark.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    columns = ["method", "seeds", "original_items_ensemble", "original5_lobo_ensemble", "all8_lobo_ensemble"]
    print(summary[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/best_method"))
    args = parser.parse_args()
    main(args.runs, args.out)
