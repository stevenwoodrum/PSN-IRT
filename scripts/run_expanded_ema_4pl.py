"""The best method's recipe with 4PL heads, on the expanded data.

Takes `2pl_lobo_bc30_sfeat_id5_sqrtw_ema` (the best method) and changes only the output head:
ordered 4PL (c <= d guaranteed) and legacy 4PL (Steven's decoding). Each fit is paired with
the exact 2PL fit of the same seed and fold from the 405-fit expanded study. Same rows, nine
folds, seeds, validation and settings. Every fit is audited by
verify_expanded_models.verify_fit (including 4PL bounds) before the next one starts. MPS only.
Usage (standalone launcher call): psn-python run_expanded_ema_4pl.py [--resume]
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/psn-irt-matplotlib")

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import shutil
import traceback

import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import expanded_data as data
import expanded_models as models
from full_data_training import sha
from run_expanded_models import guard, save_json, sources
from run_feature_transfer import ROOT
from runtime import clear_cache, select_device
from verify_expanded_models import check_receipt, verify_fit

PARENT = ROOT / "results/expanded/expanded_main_mps_20261114_v1"
REPORT = ROOT / "reports/expanded_ema_4pl_20261129"
BASE = "2pl_lobo_bc30_sfeat_id5_sqrtw_ema"
HEADS = ("4pl_ordered", "4pl")


def specifications():
    """The best method's spec with each 4PL head; only name and head differ from the parent."""
    base = next(s for s in models.specifications() if s["name"] == BASE)
    assert base["recipe"]["head"] == "2pl" and base["recipe"]["ema_decay"] == .997
    specs = []
    for head in HEADS:
        spec = deepcopy(base)
        spec["name"] = spec["recipe"]["name"] = head + BASE[3:]  # same naming as the study's 4PL transfers
        spec["recipe"]["head"] = head
        changed = {k for k in spec["recipe"] if spec["recipe"][k] != base["recipe"][k]}
        assert changed == {"name", "head"}, changed
        specs.append(spec)
    return specs


def run(run_name, resume=False):
    torch.set_num_threads(2)
    device = select_device("mps")
    assert torch.device(device).type == "mps", "Expanded substantive training requires MPS."
    complete = json.loads((PARENT / "complete.json").read_text())
    assert complete["status"] == "passed" and complete["audited_fits"] == 405
    assert complete["manifest_sha256"] == sha(PARENT / "manifest.json")
    parent = json.loads((PARENT / "manifest.json").read_text())
    assert Path(run_name).name == run_name
    root = ROOT / "results/expanded" / run_name
    frame, vectors, _ = data.load()
    specs = specifications()
    if resume:
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["models"] == json.loads(json.dumps(specs))
        guard(root, manifest)
    else:
        root.mkdir(parents=True, exist_ok=False)
        hashes = {}
        for path in sorted(set(sources() + [REPORT / "summarize.py"])):
            relative = path.relative_to(ROOT) if path.is_relative_to(ROOT) else Path("external_a1") / path.name
            destination = Path("source") / relative
            (root / destination).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, root / destination)
            hashes[str(path)] = dict(sha256=sha(path), snapshot=str(destination))
        manifest = dict(started_utc=datetime.now(timezone.utc).isoformat(), models=specs, baseline_method=BASE,
                        seeds=parent["seeds"], folds=parent["folds"], settings=parent["settings"],
                        source_sha256=hashes, prepared=parent["prepared"], prepared_sha256=parent["prepared_sha256"],
                        data_verification_sha256=parent["data_verification_sha256"], parent_run=str(PARENT),
                        change="Only the output head (ordered or legacy 4PL) of the best method's recipe.",
                        unchanged="All rows, splits, validation, inputs, loss weighting, regularizers and EMA.",
                        packages={name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas")},
                        limitation="Exploratory reused outer populations; not hosted confirmation.")
        save_json(root / "manifest.json", manifest)
    count, planned = 0, len(specs) * len(manifest["seeds"]) * len(manifest["folds"])
    try:
        for seed in manifest["seeds"]:
            for fold in manifest["folds"]:
                parts = data.split(frame, fold)
                check_receipt(PARENT / BASE / ("seed" + str(seed)) / fold)
                for spec in specs:
                    guard(root, manifest)
                    directory = root / spec["name"] / ("seed" + str(seed)) / fold
                    if (directory / "VERIFICATION.json").exists():
                        check_receipt(directory)
                    else:
                        if directory.exists() and not (directory / "settings.json").exists():
                            raise RuntimeError(f"Incomplete fit preserved: {directory}")
                        if not directory.exists():
                            print(f"START {count+1}/{planned}: {spec['name']}/seed{seed}/{fold}", flush=True)
                            models.run(parts, vectors, directory, {**manifest["settings"], "seed": seed}, spec, fold, device)
                        guard(root, manifest)
                        verify_fit(directory, frame, vectors, parts, spec, fold, seed, device)
                    count += 1
                    save_json(root / "progress.json", dict(status="running", audited_fits=count, planned_fits=planned,
                              latest_method=spec["name"], latest_seed=seed, latest_fold=fold,
                              updated_utc=datetime.now(timezone.utc).isoformat()))
                    clear_cache(device)
        guard(root, manifest)
        save_json(root / "complete.json", dict(status="passed", audited_fits=count,
                  manifest_sha256=sha(root / "manifest.json"), completed_utc=datetime.now(timezone.utc).isoformat()))
        save_json(root / "progress.json", dict(status="complete", audited_fits=count, planned_fits=planned))
        print(f"COMPLETE: {count} audited MPS fits: {root}", flush=True)
    except BaseException:
        save_json(root / "failure.json", dict(error=traceback.format_exc(), method=spec["name"] if "spec" in locals() else None,
                  seed=seed if "seed" in locals() else None, fold=fold if "fold" in locals() else None,
                  failed_utc=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="expanded_ema_4pl_mps_20261129_v1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.run_name, args.resume)
