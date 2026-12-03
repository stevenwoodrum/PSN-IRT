"""Per-fit expanded-data audit, independent membership and score recomputation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import expanded_data as data
import expanded_models as models
from full_data_training import sha
from models.proposed_irt import ALL_SUBJECT_FIELDS
from runtime import clear_cache
from verify_expanded_data import check_membership


def brier(frame, probabilities):
    errors = (np.asarray(probabilities, dtype=float) - frame.response.to_numpy(dtype=float)) ** 2
    pairs = frame[["benchmark_id", "subject_id"]].assign(error=errors)
    return dict(row_Brier=float(errors.mean()),
                equal_pair_Brier=float(pairs.groupby(["benchmark_id", "subject_id"]).error.mean().mean()))


def bound_counts(directory, spec, vectors, frame, device):
    """Check actual saved asymptotes, including original Semantic IRT's independent d."""
    parameter_path = directory / "item_parameters.csv"
    if parameter_path.exists():
        parameters = pd.read_csv(parameter_path, keep_default_na=False)
        if "c" not in parameters:
            return dict(item_d_below_c=0, heldout_item_d_below_c=0)
        c, d = parameters.c.to_numpy(), parameters.d.to_numpy()
        item_ids = parameters.item_id.to_numpy()
    elif spec["family"] == "legacy":
        checkpoint = torch.load(directory / "best_model.pt", map_location=device, weights_only=True)
        model = models.Semantic_IRT(len(checkpoint["student_indices"]), item_embed_dim=384,
                                    hidden_dim=64, model_type="4pl").to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        item_ids = frame.item_id.unique()
        values = []
        with torch.inference_mode():
            for begin in range(0, len(item_ids), 4096):
                x = torch.as_tensor(np.stack([vectors[i] for i in item_ids[begin:begin + 4096]]), device=device)
                values.append(model.item_param_head(model.item_embed_proj(x)).cpu().numpy())
        raw = np.concatenate(values)
        c, d = .3 / (1 + np.exp(-raw[:, 2])), 1 / (1 + np.exp(-raw[:, 3]))
        del model
    else:
        return dict(item_d_below_c=0, heldout_item_d_below_c=0)
    assert np.isfinite(c).all() and np.isfinite(d).all()
    assert ((c >= 0) & (c <= .3 + 1e-7) & (d >= 0) & (d <= 1)).all()
    violations = set(item_ids[d < c])
    if spec["family"] == "feature" or spec.get("recipe", {}).get("head") == "4pl_ordered":
        assert not violations
    heldout = set(frame.loc[frame.partition == "heldout", "item_id"])
    clear_cache(device)
    return dict(item_d_below_c=len(violations), heldout_item_d_below_c=len(violations & heldout))


def verify_fit(directory, frame, vectors, parts, spec, fold, seed, device="mps"):
    directory = Path(directory)
    check_membership(frame, parts, fold)
    path = directory / "predictions.csv.gz"
    strings = {f: str for f in ALL_SUBJECT_FIELDS + ("item_id", "subject_id", "response_id", "item_group", "item_features", "cohort")}
    saved = pd.read_csv(path, keep_default_na=False, dtype=strings)
    expected = pd.concat([part.assign(partition=role) for role, part in parts.items() if role != "purged"])
    assert len(saved) == len(expected) and saved.row_id.is_unique
    expected = expected.set_index("row_id").loc[saved.row_id]
    for field in ("benchmark_id", "subject_id", "item_id", "response_id", "item_group", "response",
                  "cohort", "partition", "item_features") + ALL_SUBJECT_FIELDS:
        assert np.array_equal(saved[field].to_numpy(), expected[field].to_numpy()), (directory, field)
    assert np.isfinite(saved.probability).all() and saved.probability.between(0, 1).all()
    train = parts["train"]
    settings = json.loads((directory / "settings.json").read_text())
    assert settings["seed"] == seed
    recorded_device = settings["training_device"]
    assert torch.device(recorded_device).type == torch.device(device).type
    assert settings["training_tensor_devices"] == [recorded_device]
    if torch.device(device).type != "cpu":
        assert settings["accelerator_allocated_bytes_before_training"] > 0
    if "known_subject" in saved:
        assert np.array_equal(saved.known_subject, saved.normalized_name.isin(set(train.normalized_name)))
    assert np.allclose(saved["constant_0.5"], .5, rtol=0, atol=0)
    assert np.allclose(saved.training_global_mean, train.response.mean(), rtol=0, atol=1e-15)
    probabilities, epoch = models.reproduce(directory, frame.loc[saved.row_id], train, vectors, spec, device)
    error = float(np.max(abs(probabilities - saved.probability.to_numpy())))
    assert error < 1e-6, (directory, error)
    history = pd.read_csv(directory / "training_history.csv")
    column = "validation_monitored" if "validation_monitored" in history else "validation_equal_pair_Brier"
    assert history[column].notna().all()
    assert int(history.loc[history[column].idxmin(), "epoch"]) == epoch
    if "best_epoch" in settings:
        assert settings["best_epoch"] == epoch
    recomputed_validation = brier(saved[saved.partition == "validation"], saved.loc[saved.partition == "validation", "probability"])
    selected_validation = history.loc[history.epoch == epoch, "validation_equal_pair_Brier"].item()
    assert abs(recomputed_validation["equal_pair_Brier"] - selected_validation) < 1e-7
    rows = []
    for partition, group in saved.groupby("partition", sort=False):
        for cohort in ("all", "original", "added"):
            subset = group if cohort == "all" else group[group.cohort == cohort]
            if subset.empty:
                continue
            for predictor, values in ((spec["name"], subset.probability), ("constant 0.5", np.full(len(subset), .5)),
                                      ("training global mean", np.full(len(subset), train.response.mean()))):
                rows.append(dict(method=spec["name"], seed=seed, fold=fold, partition=partition, cohort=cohort,
                                 predictor=predictor, rows=len(subset), items=subset.item_id.nunique(),
                                 pairs=len(subset[["benchmark_id", "subject_id"]].drop_duplicates()),
                                 **brier(subset, values)))
        for benchmark, subset in group.groupby("benchmark_id"):
            rows.append(dict(method=spec["name"], seed=seed, fold=fold, partition=partition,
                             cohort="benchmark:" + benchmark, predictor=spec["name"], rows=len(subset),
                             items=subset.item_id.nunique(), pairs=subset.subject_id.nunique(), **brier(subset, subset.probability)))
    ordering = bound_counts(directory, spec, vectors, saved, device)
    # Guard native per-fit artifacts too, so later resumption cannot skip a changed fit.
    saved.loc[saved.partition == "heldout", ["row_id", "benchmark_id", "subject_id", "response", "cohort", "probability"]].to_parquet(
        directory / "heldout_predictions.parquet", index=False)
    artifacts = {p.name: sha(p) for p in directory.iterdir() if p.is_file() and p.name not in
                 ("VERIFICATION.json", "audit_scores.csv", "complete.json")}
    pd.DataFrame(rows).to_csv(directory / "audit_scores.csv", index=False)
    artifacts["audit_scores.csv"] = sha(directory / "audit_scores.csv")
    receipt = dict(status="passed", verified_utc=datetime.now(timezone.utc).isoformat(),
                   verifier_sha256=sha(__file__), method=spec["name"], family=spec["family"],
                   seed=seed, fold=fold, rows=len(saved), exact_membership=True, raw_features_match_prepared=True,
                   train_only_encoders=True, checkpoint_epoch=epoch, max_prediction_error=error,
                   audit_device=device, training_device=recorded_device, artifact_sha256=artifacts, **ordering)
    (directory / "VERIFICATION.json").write_text(json.dumps(receipt, indent=2))
    print(f"AUDIT PASS {spec['name']}/{fold}/seed{seed}: prediction error {error:.3g}", flush=True)
    return receipt


def check_receipt(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "VERIFICATION.json").read_text())
    assert receipt["status"] == "passed"
    for name, digest in receipt["artifact_sha256"].items():
        assert sha(directory / name) == digest, directory / name
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    manifest = json.loads((args.run_directory / "manifest.json").read_text())
    frame, vectors, _ = data.load(manifest["prepared"])
    for spec in manifest["models"]:
        for seed in manifest["seeds"]:
            for fold in manifest["folds"]:
                directory = args.run_directory / spec["name"] / ("seed" + str(seed)) / fold
                if (directory / "settings.json").exists():
                    verify_fit(directory, frame, vectors, data.split(frame, fold, manifest["prepared"]),
                               spec, fold, seed, args.device)
