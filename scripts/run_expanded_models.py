"""Resume-safe, source-frozen full-cohort expanded experiments; audits every fit."""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/psn-irt-matplotlib")

import argparse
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
from proposed_training import DEFAULT_SETTINGS
from run_feature_transfer import ROOT
from runtime import clear_cache, select_device
from verify_expanded_models import check_receipt, verify_fit


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def sources():
    local = [p for folder in ("src", "scripts") for p in (ROOT / folder).glob("*.py") if p.is_file()]
    local += list((ROOT / "src/models").glob("*.py"))
    external = list(models.A1_SOURCE.glob("*.py"))
    external += [models.A1_SOURCE.parents[2] / "prompt_embedding_cache.py"]
    return sorted(set(local + external))


def guard(root, manifest):
    for original, record in manifest["source_sha256"].items():
        assert sha(original) == record["sha256"], f"Source changed during run: {original}"
        assert sha(root / record["snapshot"]) == record["sha256"]
    prepared = Path(manifest["prepared"])
    assert sha(prepared / "prepared.json") == manifest["prepared_sha256"]
    assert sha(prepared / "DATA_VERIFICATION.json") == manifest["data_verification_sha256"]


def run(run_name, seeds=(5814, 5815, 5816), selected=None, folds=None, resume=False, device="mps"):
    torch.set_num_threads(2)
    device = select_device(device)
    assert torch.device(device).type == "mps", "Expanded substantive training requires MPS."
    probe = torch.arange(4., device=device, requires_grad=True)
    probe.square().sum().backward()
    torch.mps.synchronize()
    assert probe.grad.cpu().tolist() == [0., 2., 4., 6.]
    assert Path(run_name).name == run_name
    root = ROOT / "results/expanded" / run_name
    frame, vectors, prepared = data.load()
    verification = data.PREPARED / "DATA_VERIFICATION.json"
    receipt = json.loads(verification.read_text())
    assert receipt["status"] == "passed" and receipt["prepared_sha256"] == sha(data.PREPARED / "prepared.json")
    specs = models.specifications()
    planned = json.loads((ROOT / "reports/data_expansion_20261114/model_scope.json").read_text())
    assert json.loads(json.dumps(specs)) == planned["models"], "Recipe scope drift."
    if selected:
        assert set(selected) <= {s["name"] for s in specs}
        specs = [s for s in specs if s["name"] in selected]
    folds = list(folds or prepared["splits"])
    assert set(folds) <= set(prepared["splits"])
    settings = dict(DEFAULT_SETTINGS)
    if resume:
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["seeds"] == list(seeds) and manifest["folds"] == folds
        assert manifest["models"] == json.loads(json.dumps(specs))
        guard(root, manifest)
    else:
        root.mkdir(parents=True, exist_ok=False)
        hashes = {}
        for path in sources():
            relative = path.relative_to(ROOT) if path.is_relative_to(ROOT) else Path("external_a1") / path.name
            snapshot = Path("source") / relative
            (root / snapshot).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, root / snapshot)
            hashes[str(path)] = dict(sha256=sha(path), snapshot=str(snapshot))
        manifest = dict(started_utc=datetime.now(timezone.utc).isoformat(), prepared=str(data.PREPARED),
                        prepared_sha256=sha(data.PREPARED / "prepared.json"),
                        data_verification_sha256=sha(verification), source_sha256=hashes,
                        scope_source_sha256=sha(ROOT / "reports/data_expansion_20261114/model_scope.json"),
                        models=specs, seeds=list(seeds), folds=folds, settings=settings, device=device,
                        packages={p: importlib.metadata.version(p) for p in ("torch", "keras", "numpy", "pandas")},
                        selection="Every method/fold checkpoint chosen by expanded internal validation; no outer selection during training.",
                        comparison="Original item test and original-five LOBO are matched old populations; all-eight LOBO has a different denominator.",
                        limitation="Reused evaluation sets; expanded training and validation both change. Not hosted confirmation.")
        save_json(root / "manifest.json", manifest)
    planned_fits = len(specs) * len(seeds) * len(folds)
    try:
        completed = 0
        for seed in seeds:
            for fold in folds:
                parts = data.split(frame, fold)
                for spec in specs:
                    directory = root / spec["name"] / ("seed" + str(seed)) / fold
                    guard(root, manifest)
                    if (directory / "VERIFICATION.json").exists():
                        check_receipt(directory)
                    else:
                        if directory.exists() and not (directory / "settings.json").exists():
                            raise RuntimeError(f"Incomplete native fit preserved at {directory}; inspect before moving it aside and resuming.")
                        if not directory.exists():
                            print(f"START {completed+1}/{planned_fits}: {spec['name']} seed={seed} fold={fold}", flush=True)
                            models.run(parts, vectors, directory, {**settings, "seed": seed}, spec, fold, device)
                        guard(root, manifest)
                        verify_fit(directory, frame, vectors, parts, spec, fold, seed, device)
                    completed += 1
                    save_json(root / "progress.json", dict(status="running", audited_fits=completed,
                              planned_fits=planned_fits, latest_method=spec["name"], latest_seed=seed,
                              latest_fold=fold, updated_utc=datetime.now(timezone.utc).isoformat()))
                    clear_cache(device)
        guard(root, manifest)
        save_json(root / "complete.json", dict(status="passed", audited_fits=completed,
                  completed_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=sha(root / "manifest.json")))
        save_json(root / "progress.json", dict(status="complete", audited_fits=completed,
                  planned_fits=planned_fits, updated_utc=datetime.now(timezone.utc).isoformat()))
        print(f"COMPLETE: {completed} audited MPS fits: {root}", flush=True)
    except BaseException:
        save_json(root / "failure.json", dict(failed_utc=datetime.now(timezone.utc).isoformat(),
                  error=traceback.format_exc(), method=spec["name"] if "spec" in locals() else None,
                  seed=seed if "seed" in locals() else None, fold=fold if "fold" in locals() else None))
        raise
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[5814, 5815, 5816])
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--folds", nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.run_name, args.seeds, args.methods, args.folds, args.resume)
