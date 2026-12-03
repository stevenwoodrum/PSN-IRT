"""Adapters that reuse the existing model families on the expanded, fixed splits."""

import os
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dataclasses import asdict, replace
from functools import lru_cache
import gzip
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

import feature_transfer as feature
import holdout_training as legacy
from models.Semantic_IRT import Semantic_IRT
from models.feature_irt import MetadataEncoder
from models.proposed_irt import CategoricalEncoder, item_feature_tokens
import proposed_training as proposed
from run_feature_transfer import ROOT
from runtime import allocated_bytes, clear_cache

A1_SOURCE = ROOT.parent / "my-approach1/experiments/approach1_matharena_binaryonly_20261020/source"


def specifications():
    recipes = {r.name: r for r in proposed.RECIPES + proposed.EXTRA_RECIPES}
    names = ["2pl_lobo_bc30_sfeat_id5_sqrtw_ascale", "2pl_lobo_bc30_sfeat_id5_sqrtw",
             "2pl_lobo_bc30", "2pl_lobo_bc30_sdate", "2pl_lobo_bc30_sfeat_id5_sqrtw_ema",
             "2pl_full", "4pl_full", "4pl_ordered_full"]
    chosen = [recipes[name] for name in names]
    base = recipes[names[0]]
    chosen += [replace(base, name=head + base.name[3:], head=head) for head in ("4pl_ordered", "4pl")]
    return ([dict(name=r.name, family="proposed", recipe=asdict(r)) for r in chosen]
            + [dict(name="semantic_irt_original", family="legacy"),
               dict(name="ordered_metadata", family="feature", recipe=asdict(feature.Recipe("ordered_metadata")))]
            + [dict(name=name, family="a1", method=method) for name, method in
               (("a1_logistic_bce", "M02"), ("a1_fnn_bce", "M03"), ("a1_fnn_brier", "M19"))])


@lru_cache(maxsize=1)
def a1_module():
    sys.path.insert(0, str(A1_SOURCE))
    spec = importlib.util.spec_from_file_location("expanded_frozen_a1_suite", A1_SOURCE / "suite.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def a1_inputs(frame, vectors, encoder):
    return np.ascontiguousarray(np.column_stack([encoder.transform(frame),
                                                 np.stack([vectors[i] for i in frame.item_id])]), dtype=np.float32)


def a1_probabilities(model, x, device):
    module = a1_module()
    module.DEVICE = device
    logits = module.logits_for(model, x).astype(np.float64)
    return np.exp(-np.logaddexp(0, -logits))


def run_a1(parts, vectors, directory, settings, spec, fold, device):
    module = a1_module()
    import keras
    module.DEVICE = device
    torch.set_num_threads(2)
    method = next(m for m in module.METHODS if m.id == spec["method"])
    seed = settings["seed"]
    directory.mkdir(parents=True, exist_ok=False)
    encoder = MetadataEncoder.fit(parts["train"])
    x = {role: a1_inputs(frame, vectors, encoder) for role, frame in parts.items() if role != "purged" and len(frame)}
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    if torch.device(device).type == "mps":
        torch.mps.manual_seed(seed)
    started = time.monotonic()
    history = []
    with keras.device(device):
        model = module.make_model(method, x["train"], seed)
        devices = sorted({str(v.value.device) for v in model.trainable_variables})
        assert all(torch.device(d).type == torch.device(device).type for d in devices)
        probe = keras.ops.convert_to_tensor(x["train"][:2])
        assert probe.device.type == torch.device(device).type
        assert model(probe, training=False).device.type == torch.device(device).type
        allocated = allocated_bytes(device)
        def epoch_end(epoch, logs):
            row = dict(epoch=epoch + 1, learning_rate=float(keras.ops.convert_to_numpy(model.optimizer.learning_rate)))
            for role in ("train", "validation"):
                prefix = "training" if role == "train" else "validation"
                values = legacy.score(parts[role], a1_probabilities(model, x[role], device))
                row.update({prefix + "_" + k: v for k, v in values.items()})
            history.append(row)
            logs["validation_pair_brier"] = row["validation_equal_pair_Brier"]
            pd.DataFrame(history).to_csv(directory / "training_history.csv", index=False)
            if epoch == 0 or (epoch + 1) % 10 == 0:
                print(f"{spec['name']}/{fold}: epoch {epoch+1}; validation pair={row['validation_equal_pair_Brier']:.5f}", flush=True)
        stopper = keras.callbacks.EarlyStopping(monitor="validation_pair_brier", mode="min",
                                                patience=module.PATIENCE, restore_best_weights=True)
        model.fit(x["train"], parts["train"].response.to_numpy(dtype=np.float32).reshape(-1, 1),
                  epochs=module.MAX_EPOCHS, batch_size=module.BATCH_SIZE, shuffle=True, verbose=0,
                  callbacks=[keras.callbacks.LambdaCallback(on_epoch_end=epoch_end), stopper])
        best_epoch = int(min(history, key=lambda r: r["validation_equal_pair_Brier"])["epoch"])
        (directory / "model.json").write_text(model.to_json())
        model.save_weights(directory / "best_model.weights.h5")
        tables = []
        mean = float(parts["train"].response.mean())
        for role, values in x.items():
            table = parts[role].drop(columns="content").copy()
            table["partition"] = role
            table["probability"] = a1_probabilities(model, values, device)
            table["constant_0.5"], table["training_global_mean"] = .5, mean
            tables.append(table)
        pd.concat(tables).to_csv(directory / "predictions.csv.gz", index=False)
    (directory / "settings.json").write_text(json.dumps(dict(
        seed=seed, best_epoch=best_epoch, epochs_run=len(history), method=asdict(method),
        epochs=module.MAX_EPOCHS, patience=module.PATIENCE, batch_size=module.BATCH_SIZE,
        learning_rate=module.LEARNING_RATE, categories=encoder.categories,
        training_device=devices[0], training_tensor_devices=devices,
        accelerator_allocated_bytes_before_training=allocated,
        selection="expanded internal validation equal-pair Brier; no held-out rows scored per epoch",
        original_a1_make_model_reused=True, seconds=time.monotonic() - started), indent=2))
    del model, x
    keras.backend.clear_session()
    clear_cache(device)


def compress_native(directory):
    for name in ("predictions.csv", "split.csv"):
        path = directory / name
        if path.exists():
            target = path.with_suffix(".csv.gz")
            assert not target.exists()
            with path.open("rb") as source, gzip.open(target, "wb") as out:
                shutil.copyfileobj(source, out)
            path.unlink()


def run(parts, vectors, directory, settings, spec, fold, device):
    directory = Path(directory)
    if spec["family"] == "proposed":
        proposed.run_fold(parts, vectors, directory, settings, proposed.Recipe(**spec["recipe"]),
                          fold, device=device, score_outer=True, compress=True)
    elif spec["family"] == "feature":
        feature.run_fold(parts, vectors, directory, settings, feature.Recipe(**spec["recipe"]),
                         fold, device=device, score_outer=True)
    elif spec["family"] == "legacy":
        legacy.run_fold(parts, vectors, directory, settings, fold, device=device)
    else:
        assert spec["family"] == "a1"
        run_a1(parts, vectors, directory, settings, spec, fold, device)
    compress_native(directory)


def reproduce(directory, frame, train, vectors, spec, device):
    """Load the saved checkpoint and verify encoders against actual training rows."""
    directory = Path(directory)
    if spec["family"] == "proposed":
        model, subject, tokens, recipe, checkpoint = proposed.load_checkpoint(directory / "best_model.pt", device)
        assert json.loads(json.dumps(asdict(recipe))) == json.loads(json.dumps(spec["recipe"]))
        expected = CategoricalEncoder.fit(train, recipe.fields, recipe.subject_structured)
        assert subject.categories == expected.categories and subject.name_vocabulary == expected.name_vocabulary
        assert (subject.date is None) == (expected.date is None)
        if subject.date is not None:
            assert np.allclose([subject.date["mean"], subject.date["std"]],
                               [expected.date["mean"], expected.date["std"]], rtol=1e-12, atol=0)
        if recipe.item_features:
            assert tokens.vocabulary == sorted({t for value in train.drop_duplicates("item_id").item_features
                                                for t in item_feature_tokens(value)})
        p = proposed.predict(model, proposed.make_data(frame, vectors, subject, tokens, recipe, device))
        best = checkpoint["best_epoch"]
    elif spec["family"] == "feature":
        model, encoder, recipe, checkpoint = feature.load_checkpoint(directory / "best_model.pt", device)
        assert json.loads(json.dumps(asdict(recipe))) == json.loads(json.dumps(spec["recipe"]))
        assert encoder.categories == MetadataEncoder.fit(train, recipe.fields).categories
        p = feature.predict(model, feature.make_tensors(frame, vectors, encoder, recipe, device))
        best = checkpoint["best_epoch"]
    elif spec["family"] == "legacy":
        checkpoint = torch.load(directory / "best_model.pt", map_location=device, weights_only=True)
        students = checkpoint["student_indices"]
        assert students == {name: i for i, name in enumerate(dict.fromkeys(train.normalized_name))}
        model = Semantic_IRT(len(students), item_embed_dim=384, hidden_dim=64, model_type="4pl").to(device)
        model.load_state_dict(checkpoint["state_dict"])
        p = legacy.predict_tensors(model, legacy.tensors(frame, vectors, students, device))
        best = checkpoint["best_epoch"]
    else:
        import keras
        a1_module().DEVICE = device
        settings = json.loads((directory / "settings.json").read_text())
        encoder = MetadataEncoder(settings["categories"])
        assert encoder.categories == MetadataEncoder.fit(train).categories
        with keras.device(device):
            # Reload architecture/weights for inference. The frozen M19 construction uses
            # a local custom loss, which is not needed to reproduce its probabilities.
            config = json.loads((directory / "model.json").read_text())
            config.pop("compile_config", None)
            model = keras.models.model_from_json(json.dumps(config))
            model.load_weights(directory / "best_model.weights.h5")
            p = a1_probabilities(model, a1_inputs(frame, vectors, encoder), device)
        best = settings["best_epoch"]
    del model
    clear_cache(device)
    return p, best
