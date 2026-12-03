"""Training/evaluation for the proposal's scalar-ability 2PL (Approach 2).

Run via run_proposed_irt.py. Legacy models, feature-transfer experiments,
caches, splits, the submission adapter and Approach 1 artifacts are unchanged.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from feature_transfer import load_features
from holdout_training import score
from models.proposed_irt import (A1_SUBJECT_FIELDS, ALL_SUBJECT_FIELDS, MODEL_VERSIONS,
                                 CategoricalEncoder, ProposedIRT, TokenEncoder)
from models.text_chunking import TEXT_ENCODING
from runtime import allocated_bytes, clear_cache, seed_device


# Fields that describe how a benchmark ran the model rather than the model itself. On held-out
# benchmarks they can match another benchmark's setup (e.g. the OpenHands harness) and import its level.
SETUP_FIELDS = ("access_date", "harness", "harness_version", "subject_features_extra")
# Whole-value fields that identify one model. Their one-hot is zeros for any unseen model, while
# the structured name tokens and numeric date (Recipe.subject_structured) still carry signal.
IDENTITY_FIELDS = ("normalized_name", "subject_features_extra")
# Subject input groups that describe the model itself rather than one benchmark's setup.
RELATIVE_GROUPS = ("provider", "reasoning_effort", "release_date#numeric", "name#tokens")


@dataclass(frozen=True)
class Recipe:
    name: str
    fields: tuple = A1_SUBJECT_FIELDS
    item_features: bool = False
    text: bool = True
    hidden: int = 64
    dropout: float = 0.
    objective: str = "bce"
    head: str = "2pl"
    # Unseen-benchmark robustness (training only; defaults reproduce earlier runs exactly).
    field_dropout: float = 0.         # P(drop) per subject field per row: one-hot set to zeros = "unknown value"
    setup_dropout: float = 0.         # extra P(drop) for the evaluation-setup fields (SETUP_FIELDS)
    record_dropout: float = 0.        # P(whole subject record zeroed) per row: a fully unseen subject
    token_dropout: float = 0.         # P(drop) per item_features token per row: zeros = "unknown token"
    # "row"; "pair": each (benchmark, subject) pair equal; "sqrt_pair": pair total ~ sqrt(pair size),
    # between row and pair; "benchmark": each benchmark equal
    loss_weighting: str = "row"
    label_smoothing: float = 0.       # targets y(1 - e) + e/2
    # Where the benchmark base rate may live. benchmark_id is a training-only grouping key here,
    # never a feature. "subject": each training benchmark's response-weighted mean ability is
    # pushed to 0, so subject fields learn relative strength and items carry the level.
    # "item": the same for item difficulty b, so the level moves to the subject side.
    center: str = ""
    center_weight: float = 0.
    a_penalty: float = 0.             # weight on mean (log a)^2: pulls discriminations toward 1
    center_scale_weight: float = 0.   # with center="item": also push each benchmark's mean log a to 0
    learning_rate: float = 0.         # 0: use the run settings
    # Structured subject features added after the one-hot fields (the one-hot fields stay):
    # "date" = numeric release date + has-date flag; "name_tokens" = word/number tokens of
    # normalized_name and of the values in subject_features_extra. Train-only statistics.
    subject_structured: tuple = ()
    identity_dropout: float = 0.      # extra P(drop) for the whole-value identity fields
    identity_fields: tuple = IDENTITY_FIELDS
    # Second subject tower on the features that describe the model itself (RELATIVE_GROUPS). Its
    # response-weighted mean per training benchmark is pushed to 0 with this weight, so it can only
    # learn ability relative to the other subjects of a benchmark; level stays in the main tower.
    relative_center_weight: float = 0.
    # "" = checkpoint on validation equal-pair Brier. "unseen_subject" = average of that and the
    # same score with the identity fields blanked, i.e. as if every validation subject were new.
    validation_view: str = ""
    # > 0: keep an exponential moving average of the weights (this decay per step, with a warm-up)
    # and score, checkpoint and export the averaged weights instead of the last step's.
    ema_decay: float = 0.


# One change at a time from the A1-field 2PL control.
RECIPES = [
    Recipe("2pl_a1_fields"),
    Recipe("2pl_all_subject_fields", ALL_SUBJECT_FIELDS),
    Recipe("2pl_item_features", item_features=True),
    Recipe("2pl_full", ALL_SUBJECT_FIELDS, item_features=True),
]

# Same inputs/settings as 2pl_full; only the output formula changes. Not run by
# default: select with run_proposed_irt.py --recipes 4pl_full 4pl_ordered_full.
EXTRA_RECIPES = [
    Recipe("4pl_full", ALL_SUBJECT_FIELDS, item_features=True, head="4pl"),
    Recipe("4pl_ordered_full", ALL_SUBJECT_FIELDS, item_features=True, head="4pl_ordered"),
    # Capacity: 4x wider subject/item networks (hidden 64 -> 256), e.g. for 768-d embeddings.
    Recipe("2pl_full_h256", ALL_SUBJECT_FIELDS, item_features=True, hidden=256),
    Recipe("4pl_ordered_full_h256", ALL_SUBJECT_FIELDS, item_features=True, head="4pl_ordered", hidden=256),
]

# November 10 LOBO screen: each changes one training choice of 2pl_full / 4pl_ordered_full.
_FULL = dict(fields=ALL_SUBJECT_FIELDS, item_features=True)
LOBO_RECIPES = [
    # Teach the network what an unseen subject value / unknown item token means.
    Recipe("2pl_full_fdrop", **_FULL, field_dropout=.2, token_dropout=.2),
    Recipe("2pl_full_fdrop5", **_FULL, field_dropout=.5, token_dropout=.5),
    Recipe("2pl_full_tokdrop5", **_FULL, token_dropout=.5),
    # Match the equal-pair metric in the loss.
    Recipe("2pl_full_pairw", **_FULL, loss_weighting="pair"),
    # Losses that punish confident errors differently / pull targets off 0 and 1.
    Recipe("2pl_full_brier", **_FULL, objective="brier"),
    Recipe("2pl_full_ls", **_FULL, label_smoothing=.1),
    Recipe("2pl_full_pairw_fdrop", **_FULL, field_dropout=.2, token_dropout=.2, loss_weighting="pair"),
    Recipe("4pl_ordered_full_fdrop", **_FULL, head="4pl_ordered", field_dropout=.2, token_dropout=.2),
    Recipe("4pl_ordered_full_pairw", **_FULL, head="4pl_ordered", loss_weighting="pair"),
    # Round 2: keep benchmark base rates out of one side of the model, damp discrimination, slower LR.
    Recipe("2pl_full_scenter", **_FULL, center="subject", center_weight=1.),
    Recipe("2pl_full_bcenter", **_FULL, center="item", center_weight=1.),
    Recipe("2pl_full_apen", **_FULL, a_penalty=.05),
    Recipe("2pl_full_lr1e4", **_FULL, learning_rate=1e-4),
    Recipe("4pl_ordered_full_scenter", **_FULL, head="4pl_ordered", center="subject", center_weight=1.),
    # Round 1 showed token dropout alone hurts; isolate subject-field dropout.
    Recipe("2pl_full_fielddrop", **_FULL, field_dropout=.2),
    Recipe("2pl_full_fielddrop1", **_FULL, field_dropout=.1),
    # Round 3: combine the two round-2 gains (item centering + subject-field dropout) and tune strengths.
    Recipe("2pl_full_fd_bc", **_FULL, field_dropout=.2, center="item", center_weight=1.),
    Recipe("2pl_full_fd_bc10", **_FULL, field_dropout=.2, center="item", center_weight=10.),
    Recipe("2pl_full_bcenter01", **_FULL, center="item", center_weight=.1),
    Recipe("2pl_full_fd_bc_pairw", **_FULL, field_dropout=.2, center="item", center_weight=1., loss_weighting="pair"),
    Recipe("2pl_full_fielddrop3", **_FULL, field_dropout=.3),
    Recipe("4pl_ordered_full_fd_bc", **_FULL, head="4pl_ordered", field_dropout=.2, center="item", center_weight=1.),
]
# Round 4: build on the round-3 winner (field dropout .2 + item centering + equal-pair weighting).
_BEST = dict(**_FULL, field_dropout=.2, center="item", center_weight=1., loss_weighting="pair")
LOBO_RECIPES += [
    # Setup fields (harness etc.) imported another benchmark's level for SWE-rebench.
    Recipe("2pl_lobo_setup5", **_BEST, setup_dropout=.5),
    Recipe("2pl_lobo_setup8", **_BEST, setup_dropout=.8),
    Recipe("2pl_lobo_nosetup", **{**_BEST, "fields": tuple(f for f in ALL_SUBJECT_FIELDS if f not in SETUP_FIELDS)}),
    Recipe("2pl_lobo_bc10", **{**_BEST, "center_weight": 10.}),
    Recipe("2pl_lobo_fd3", **{**_BEST, "field_dropout": .3}),
    # Pair weighting hurt MathArena; equal benchmark totals are a milder rebalancing.
    Recipe("2pl_lobo_benchw", **{**_BEST, "loss_weighting": "benchmark"}),
]
# Round 5: round 4's stronger centering (weight 10) improved both items and LOBO; push it further
# and retune field dropout around it.
_BC10 = {**_BEST, "center_weight": 10.}
LOBO_RECIPES += [
    Recipe("2pl_lobo_bc30", **{**_BC10, "center_weight": 30.}),
    Recipe("2pl_lobo_bc100", **{**_BC10, "center_weight": 100.}),
    Recipe("2pl_lobo_bc10_fd3", **{**_BC10, "field_dropout": .3}),
    Recipe("2pl_lobo_bc10_fd1", **{**_BC10, "field_dropout": .1}),
    Recipe("4pl_ordered_lobo_bc10", **{**_BC10, "head": "4pl_ordered"}),
]
# Round 6: on the round-5 best (centering weight 30), keep held-out discriminations typical,
# show the network fully unseen subjects, and try more capacity.
_BC30 = {**_BC10, "center_weight": 30.}
LOBO_RECIPES += [
    Recipe("2pl_lobo_bc30_ascale", **_BC30, center_scale_weight=10.),
    Recipe("2pl_lobo_bc30_rdrop", **_BC30, record_dropout=.1),
    Recipe("2pl_lobo_bc30_h128", **{**_BC30, "hidden": 128}),
    Recipe("2pl_lobo_bc30_ascale_rdrop", **_BC30, center_scale_weight=10., record_dropout=.1),
]
# Round 7: hidden 128 gave the best LOBO and log-a centering the best items; combine, and widen.
LOBO_RECIPES += [
    Recipe("2pl_lobo_bc30_h128_ascale", **{**_BC30, "hidden": 128}, center_scale_weight=10.),
    Recipe("2pl_lobo_bc30_h128_ascale1", **{**_BC30, "hidden": 128}, center_scale_weight=1.),
    Recipe("2pl_lobo_bc30_h256", **{**_BC30, "hidden": 256}),
    Recipe("2pl_lobo_bc30_h256_ascale", **{**_BC30, "hidden": 256}, center_scale_weight=10.),
]
# Round 8: centering-weight sweep around the round-6 LOBO winner (2pl_lobo_bc30_h128).
LOBO_RECIPES += [
    Recipe("2pl_lobo_bc20_h128", **{**_BC30, "hidden": 128, "center_weight": 20.}),
    Recipe("2pl_lobo_bc50_h128", **{**_BC30, "hidden": 128, "center_weight": 50.}),
]
# Round 9 (Nov 13): structured subject features on the recommended recipe (2pl_lobo_bc30). The
# one-hot fields stay; an unseen release date or model name no longer encodes as all zeros.
LOBO_RECIPES += [
    Recipe("2pl_lobo_bc30_sdate", **_BC30, subject_structured=("date",)),
    Recipe("2pl_lobo_bc30_sname", **_BC30, subject_structured=("name_tokens",)),
    Recipe("2pl_lobo_bc30_sfeat", **_BC30, subject_structured=("date", "name_tokens")),
    # Drop the whole-name one-hots half the time so ability must also be read from tokens and date.
    Recipe("2pl_lobo_bc30_sfeat_id5", **_BC30, subject_structured=("date", "name_tokens"), identity_dropout=.5),
]
# Round 10 (Nov 13): around the round-9 pick (2pl_lobo_bc30_sfeat_id5).
_SFEAT = dict(**_BC30, subject_structured=("date", "name_tokens"))
_ID5 = dict(**_SFEAT, identity_dropout=.5)
LOBO_RECIPES += [
    Recipe("2pl_lobo_bc30_sfeat_id3", **_SFEAT, identity_dropout=.3),
    Recipe("2pl_lobo_bc30_sfeat_id8", **_SFEAT, identity_dropout=.8),
    # The date carried most of round 9's LOBO gain: date alone with identity dropout.
    Recipe("2pl_lobo_bc30_sdate_id5", **_BC30, subject_structured=("date",), identity_dropout=.5),
    # The release_date one-hot is nearly a model ID too (39 dates for 45 MathArena names).
    Recipe("2pl_lobo_bc30_sfeat_id5d", **_ID5, identity_fields=IDENTITY_FIELDS + ("release_date",)),
    # Pick the checkpoint that also works when every validation subject looks new.
    Recipe("2pl_lobo_bc30_sfeat_id5_vu", **_ID5, validation_view="unseen_subject"),
    # Model-describing features go to a second tower that can only learn within-benchmark ability.
    Recipe("2pl_lobo_bc30_sfeat_id5_rel", **_ID5, relative_center_weight=30.),
    # Softer than pair weighting: keeps some weight on SWE-rebench's single large pair.
    Recipe("2pl_lobo_bc30_sfeat_id5_sqrtw", **{**_ID5, "loss_weighting": "sqrt_pair"}),
]
# Round 11 (Nov 14): round 10's softer weighting (sqrt_pair) was the only variant worth confirming.
# Decompose it, and try two single-model variance reducers (a seed ensemble is worth ~0.005).
_SQ = {**_ID5, "loss_weighting": "sqrt_pair"}
LOBO_RECIPES += [
    Recipe("2pl_lobo_bc30_sqrtw", **{**_BC30, "loss_weighting": "sqrt_pair"}),                 # weighting alone
    Recipe("2pl_lobo_bc30_sdate_sqrtw", **{**_BC30, "loss_weighting": "sqrt_pair"}, subject_structured=("date",)),
    Recipe("2pl_lobo_bc30_sfeat_sqrtw", **{**_SFEAT, "loss_weighting": "sqrt_pair"}),           # no identity dropout
    Recipe("2pl_lobo_bc30_sfeat_id5_roww", **{**_ID5, "loss_weighting": "row"}),                # the other end
    Recipe("2pl_lobo_bc30_sfeat_id5_sqrtw_ascale", **_SQ, center_scale_weight=10.),
    Recipe("2pl_lobo_bc30_sfeat_id5_sqrtw_vu", **_SQ, validation_view="unseen_subject"),
    Recipe("2pl_lobo_bc30_sfeat_id5_sqrtw_do1", **_SQ, dropout=.1),
    Recipe("2pl_lobo_bc30_sfeat_id5_sqrtw_ema", **_SQ, ema_decay=.997),
]
EXTRA_RECIPES = EXTRA_RECIPES + LOBO_RECIPES

DEFAULT_SETTINGS = dict(seed=5814, epochs=100, batch_size=512,
                        learning_rate=3e-4, weight_decay=1e-5, patience=10)
EXTRA_FIELDS = tuple(f for f in ALL_SUBJECT_FIELDS if f not in A1_SUBJECT_FIELDS)


def load_proposed_features(study, raw_root, encoder_root, baseline_manifest):
    """Verified A1 cohort plus the remaining predict() subject fields and item_features.

    load_full_data already checks every raw subjects/items parquet against the
    hashes recorded by Approach 1. subject_id and item_id are join keys only.
    """
    frame, vectors, audit = load_features(study, raw_root, encoder_root, baseline_manifest)
    for field in EXTRA_FIELDS:
        frame[field] = ""
    frame["item_features"] = ""
    feature_keys, identity = {}, []
    for benchmark in sorted(frame.benchmark_id.unique()):
        mask = (frame.benchmark_id == benchmark).to_numpy()
        part = frame.loc[mask]
        subjects = pd.read_parquet(Path(raw_root) / benchmark / "subjects.parquet")
        assert subjects.subject_id.is_unique
        subjects = subjects.set_index("subject_id")
        for field in ALL_SUBJECT_FIELDS:
            values = subjects.loc[part.subject_id, field].fillna("").astype(str).to_numpy()
            if field in A1_SUBJECT_FIELDS:
                assert np.array_equal(values, part[field].to_numpy()), (benchmark, field)
            else:
                frame.loc[mask, field] = values
        items = pd.read_parquet(Path(raw_root) / benchmark / "items.parquet", columns=["item_id", "item_features"])
        assert items.item_id.is_unique
        features = items.set_index("item_id").item_features.fillna("").astype(str)
        frame.loc[mask, "item_features"] = features.loc[part.item_id].to_numpy()
        keys = frame.loc[mask].drop_duplicates("item_id").item_features.str.split(";").explode()
        keys = keys[keys != ""].str.split("=").str[0].value_counts()
        feature_keys[benchmark] = {k: int(v) for k, v in keys.items()}
        part = frame.loc[mask]
        identity.append(dict(benchmark=benchmark, subjects=part.subject_id.nunique(),
                             names=part.normalized_name.nunique(),
                             a1_tuples=len(part[list(A1_SUBJECT_FIELDS)].drop_duplicates()),
                             all_field_tuples=len(part[list(ALL_SUBJECT_FIELDS)].drop_duplicates())))
    by_item = frame.groupby("item_id").item_features.nunique()
    assert (by_item == 1).all(), "An item ID has conflicting item_features."
    audit["subject_fields_all"] = list(ALL_SUBJECT_FIELDS)
    audit["item_feature_keys_by_benchmark"] = feature_keys
    audit["identity_by_benchmark"] = identity
    return frame, vectors, audit


def load_alt_item_vectors(path, dims, frame):
    """Item vectors from an encode_alt_embeddings.py cache, cut to `dims` and re-normalized.

    Keys are SHA-256 hashes of the exact prompt text, so each item gets the vector
    of its own text. Matryoshka truncation keeps the first `dims` coordinates.
    """
    import hashlib
    with np.load(path, allow_pickle=False) as cache:
        hashes, vectors, meta = cache["prompt_sha256"], cache["vectors"], json.loads(str(cache["meta"]))
    if not 0 < dims <= vectors.shape[1]:
        raise ValueError(f"dims must be in 1..{vectors.shape[1]}")
    cut = vectors[:, :dims].astype(np.float32)
    norms = np.linalg.norm(cut, axis=1, keepdims=True)
    if not (norms > 1e-8).all():
        raise ValueError("A truncated vector is all zeros; it cannot be re-normalized.")
    cut /= norms
    lookup = dict(zip(hashes.tolist(), cut))
    items = frame.drop_duplicates("item_id")
    out = {item: lookup[hashlib.sha256(str(text).encode("utf-8")).hexdigest()]
           for item, text in zip(items.item_id, items.content)}
    return out, meta


def fit_encoders(train, recipe):
    subject = CategoricalEncoder.fit(train, recipe.fields, recipe.subject_structured)
    tokens = (TokenEncoder.fit(train.drop_duplicates("item_id").item_features)
              if recipe.item_features else None)
    return subject, tokens


def make_data(frame, vectors, subject_encoder, token_encoder, recipe, device):
    """Index-based tensors: unique subject records and unique items, gathered per batch."""
    fields = list(recipe.fields)
    keys = pd.MultiIndex.from_frame(frame[fields])
    s_codes, s_unique = pd.factorize(keys)
    subjects = subject_encoder.transform(pd.DataFrame(list(s_unique), columns=fields))
    i_codes, i_unique = pd.factorize(frame.item_id)
    item_rows = frame.drop_duplicates("item_id").set_index("item_id").loc[i_unique]
    parts = []
    if recipe.text:
        parts.append(np.stack([vectors[item] for item in i_unique]).astype(np.float32))
    if recipe.item_features:
        parts.append(token_encoder.transform(item_rows.item_features.tolist()))
    if not parts:
        parts.append(np.ones((len(i_unique), 1), dtype=np.float32))
    items = np.hstack(parts)
    as_t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
    return dict(subjects=as_t(subjects), s_idx=as_t(s_codes, torch.long),
                items=as_t(items), i_idx=as_t(i_codes, torch.long),
                labels=as_t(frame.response.to_numpy(dtype=np.float32)))


def batch_inputs(data, index):
    return data["subjects"][data["s_idx"][index]], data["items"][data["i_idx"][index]]


def batch_logits(model, data, index):
    return model.logits(*batch_inputs(data, index))


def input_masks(subject_encoder, token_encoder, recipe, item_dim, device):
    """Column maps for training-time field/token dropout (None when the recipe uses neither)."""
    if not (recipe.field_dropout or recipe.token_dropout or recipe.setup_dropout or recipe.record_dropout
            or recipe.identity_dropout):
        return None
    if recipe.token_dropout and token_encoder is None:
        raise ValueError("token_dropout needs item_features.")
    # One dropout group per one-hot field, then one per structured feature (date, name tokens).
    fields = subject_encoder.group_of_column
    tokens = token_encoder.dimensions if token_encoder else 0
    # Per-group drop probability: field_dropout for every group, combined independently with
    # setup_dropout on the setup fields and identity_dropout on the identity fields.
    rates = [1 - (1 - recipe.field_dropout) * (1 - (recipe.setup_dropout if f in SETUP_FIELDS else 0.))
             * (1 - (recipe.identity_dropout if f in recipe.identity_fields else 0.))
             for f in subject_encoder.groups]
    return dict(field_of_column=torch.as_tensor(fields, dtype=torch.long, device=device),
                fields=len(subject_encoder.groups), token_start=item_dim - tokens, tokens=tokens,
                field_rates=torch.as_tensor(rates, dtype=torch.float32, device=device))


def training_inputs(data, index, recipe, masks):
    """Batch inputs with random fields/tokens set to the zeros an unseen value gets at inference."""
    subjects, items = batch_inputs(data, index)
    if masks is None:
        return subjects, items
    n, device = len(index), subjects.device
    if recipe.field_dropout or recipe.setup_dropout or recipe.identity_dropout:
        keep = (torch.rand(n, masks["fields"], device=device) >= masks["field_rates"]).to(subjects.dtype)
        subjects = subjects * keep[:, masks["field_of_column"]]
    if recipe.record_dropout:
        keep = (torch.rand(n, device=device) >= recipe.record_dropout).to(subjects.dtype)
        subjects = subjects * keep[:, None]
    if recipe.token_dropout and masks["tokens"]:
        keep = (torch.rand(n, masks["tokens"], device=device) >= recipe.token_dropout).to(items.dtype)
        start = masks["token_start"]
        items = torch.cat([items[:, :start], items[:, start:] * keep], dim=1)
    return subjects, items


def centering_weights(frame, codes, n_unique):
    """(benchmarks x unique entities) matrix of within-benchmark response shares; rows sum to 1."""
    bench, _ = pd.factorize(frame.benchmark_id)
    matrix = np.zeros((bench.max() + 1, n_unique), dtype=np.float32)
    np.add.at(matrix, (bench, codes), 1.)
    return matrix / matrix.sum(1, keepdims=True)


def regularizer(model, data, recipe):
    """Centering and discrimination penalties on all unique training subjects/items."""
    loss = 0.
    if recipe.center == "subject":
        loss = loss + recipe.center_weight * ((data["center_subjects"] @ model.ability(data["subjects"])) ** 2).sum()
    if recipe.relative_center_weight:
        loss = loss + recipe.relative_center_weight * (
            (data["center_subjects"] @ model.relative_ability(data["subjects"])) ** 2).sum()
    params = (model.item_parameters(data["items"])
              if recipe.center == "item" or recipe.a_penalty else None)
    if recipe.center == "item":
        loss = loss + recipe.center_weight * ((data["center_items"] @ params[0]) ** 2).sum()
        if recipe.center_scale_weight:
            loss = loss + recipe.center_scale_weight * ((data["center_items"] @ torch.log(params[1])) ** 2).sum()
    if recipe.a_penalty:
        loss = loss + recipe.a_penalty * (torch.log(params[1]) ** 2).mean()
    return loss


def benchmark_weights(frame):
    """Row weights giving every training benchmark the same total weight; mean 1."""
    sizes = frame.groupby("benchmark_id").response.transform("size").to_numpy(dtype=float)
    return len(frame) / (frame.benchmark_id.nunique() * sizes)


def pair_weights(frame):
    """Row weights giving every (benchmark, subject) pair the same total weight; mean 1."""
    sizes = frame.groupby(["benchmark_id", "subject_id"]).response.transform("size").to_numpy(dtype=float)
    pairs = frame.groupby(["benchmark_id", "subject_id"]).ngroups
    return len(frame) / (pairs * sizes)


def sqrt_pair_weights(frame):
    """Row weights giving each (benchmark, subject) pair a total weight ~ sqrt(its size); mean 1."""
    sizes = frame.groupby(["benchmark_id", "subject_id"]).response.transform("size").to_numpy(dtype=float)
    weights = 1 / np.sqrt(sizes)
    return weights / weights.mean()


def predict(model, data):
    model.eval()
    n = len(data["labels"])
    with torch.inference_mode():
        out = [model(*batch_inputs(data, torch.arange(i, min(i+4096, n), device=data["labels"].device))).cpu().numpy()
               for i in range(0, n, 4096)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def within_pair_auc(frame, p):
    """Mean AUC over (benchmark, subject) pairs that contain both outcomes."""
    table = pd.DataFrame(dict(b=frame.benchmark_id.to_numpy(), s=frame.subject_id.to_numpy(),
                              y=frame.response.to_numpy(), p=np.asarray(p)))
    values = [roc_auc_score(g.y, g.p) for _, g in table.groupby(["b", "s"]) if g.y.nunique() == 2]
    return (float(np.mean(values)) if values else np.nan), len(values)


def ece(frame, p, bins=10):
    """Count-weighted |mean prediction - success| over ten fixed bins (row level)."""
    p = np.asarray(p, dtype=float)
    y = frame.response.to_numpy(dtype=float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(p)) if len(p) else np.nan


def metrics(frame, p):
    auc, pairs = within_pair_auc(frame, p)
    return {**score(frame, p), "within_pair_AUC": auc, "auc_pairs": pairs, "row_ECE": ece(frame, p)}


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("model_version") not in MODEL_VERSIONS.values():
        raise ValueError("This loader accepts only proposed 2PL/4PL scalar-ability checkpoints.")
    # Checkpoints saved before the 4PL option have no "head" key and are 2PL.
    saved = dict(checkpoint["recipe"])
    # The MMDocRAG graded-data options were removed (Nov 9, user decision). Checkpoints saved
    # while they existed record them at their defaults; drop those. Real MMDocRAG
    # checkpoints need their run's source/ snapshot.
    for key, default in (("graded_extra", ""), ("graded_weight_share", 0.), ("graded_head", False)):
        if saved.pop(key, default) != default:
            raise ValueError("MMDocRAG graded-data checkpoints are no longer supported; use the run's source/ snapshot.")
    recipe = Recipe(**{**saved, "fields": tuple(saved["fields"]),
                       "subject_structured": tuple(saved.get("subject_structured", ())),
                       "identity_fields": tuple(saved.get("identity_fields", IDENTITY_FIELDS))})
    if MODEL_VERSIONS[recipe.head] != checkpoint["model_version"]:
        raise ValueError("Checkpoint version does not match its recipe head.")
    # Checkpoints saved before the structured subject features have no "subject_structured" key.
    subject = CategoricalEncoder(checkpoint["subject_categories"], **checkpoint.get("subject_structured", {}))
    tokens = TokenEncoder(checkpoint["item_vocabulary"]) if recipe.item_features else None
    model = ProposedIRT(subject.dimensions, checkpoint["item_dim"], recipe.hidden, recipe.dropout, recipe.head,
                        relative_tower=bool(recipe.relative_center_weight)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), subject, tokens, recipe, checkpoint


def export_parameters(model, subject_encoder, token_encoder, recipe, frame, vectors, directory, device):
    """Ability per full subject record and (b, a[, c, d]) per item; these reconstruct predictions."""
    model.eval()
    subjects = frame[list(ALL_SUBJECT_FIELDS)].drop_duplicates().copy()
    with torch.inference_mode():
        x = torch.as_tensor(subject_encoder.transform(subjects), device=device)
        subjects["ability"] = model.ability(x).cpu().numpy()
    subjects.to_csv(directory / "subject_abilities.csv", index=False)
    items = frame.drop_duplicates("item_id")
    data = make_data(items, vectors, subject_encoder, token_encoder, recipe, device)
    with torch.inference_mode():
        params = model.item_parameters(data["items"][data["i_idx"]])
    table = pd.DataFrame(dict(item_id=items.item_id.to_numpy()))
    for field, values in zip(("b", "a", "c", "d"), params):
        table[field] = values.cpu().numpy()
    assert (table.a > 0).all()
    if recipe.head != "2pl":
        assert ((table.c >= 0) & (table.c <= .3) & (table.d >= 0) & (table.d <= 1)).all()
        if recipe.head == "4pl_ordered":
            assert (table.d >= table.c).all()
    table.to_csv(directory / "item_parameters.csv", index=False)


def prediction_file(directory):
    """predictions.csv, or predictions.csv.gz from a run made with compressed outputs."""
    directory = Path(directory)
    plain, packed = directory / "predictions.csv", directory / "predictions.csv.gz"
    if plain.exists() == packed.exists():
        raise FileNotFoundError(f"Expected exactly one of {plain.name} / {packed.name} in {directory}")
    return plain if plain.exists() else packed


def evaluate_fold(model, subject_encoder, token_encoder, recipe, split, vectors, directory, name, best_epoch, device,
                  compress=False):
    training = split["train"]
    mean = float(training.response.mean())
    known_names = set(training.normalized_name)
    seen_records = set(training[list(ALL_SUBJECT_FIELDS)].itertuples(index=False, name=None))
    predictions, comparisons, coverage = [], [], []
    for partition, frame in split.items():
        if partition == "purged" or frame.empty:
            continue
        p = predict(model, make_data(frame, vectors, subject_encoder, token_encoder, recipe, device))
        table = frame.drop(columns="content").copy()
        table["partition"] = partition
        table["known_subject"] = frame.normalized_name.isin(known_names)
        table["known_subject_record"] = [t in seen_records for t in frame[list(ALL_SUBJECT_FIELDS)].itertuples(index=False, name=None)]
        table["probability"] = p
        table["constant_0.5"], table["training_global_mean"] = .5, mean
        predictions.append(table)
        for label, values in ((recipe.name, p), ("constant 0.5", np.full(len(frame), .5)),
                              ("training global mean", np.full(len(frame), mean))):
            comparisons.append(dict(recipe=recipe.name, experiment=name, partition=partition,
                                    predictor=label, rows=len(frame), best_epoch=best_epoch,
                                    known_subject_rows=int(table.known_subject.sum()),
                                    unseen_subject_rows=int((~table.known_subject).sum()),
                                    unseen_subject_record_rows=int((~table.known_subject_record).sum()),
                                    **metrics(frame, values)))
        groups = [("all", np.ones(len(table), dtype=bool)),
                  ("known_name", table.known_subject.to_numpy()), ("unseen_name", ~table.known_subject.to_numpy()),
                  ("known_record", table.known_subject_record.to_numpy()), ("unseen_record", ~table.known_subject_record.to_numpy())]
        for benchmark in sorted(frame.benchmark_id.unique()):
            groups.append(("benchmark:" + benchmark, (frame.benchmark_id == benchmark).to_numpy()))
        for group, mask in groups:
            if mask.any():
                sub = frame.iloc[np.flatnonzero(mask)]
                coverage.append(dict(recipe=recipe.name, experiment=name, partition=partition, group=group,
                                     rows=int(mask.sum()), pairs=int(sub.groupby(["benchmark_id", "subject_id"]).ngroups),
                                     actual_success=float(sub.response.mean()), mean_prediction=float(p[mask].mean()),
                                     **metrics(sub, p[mask])))
    suffix = ".csv.gz" if compress else ".csv"  # gzip only shrinks the files; contents are identical
    for stale in (directory / "predictions.csv", directory / "predictions.csv.gz"):
        stale.unlink(missing_ok=True)  # outer re-scoring replaces this fold's own earlier file
    pd.concat(predictions).to_csv(directory / ("predictions" + suffix), index=False)
    pd.DataFrame(comparisons).to_csv(directory / "comparison.csv", index=False)
    pd.DataFrame(coverage).to_csv(directory / "coverage.csv", index=False)
    pd.concat([f.drop(columns="content").assign(partition=role) for role, f in split.items()]).to_csv(directory / ("split" + suffix), index=False)
    rows = pd.concat([f for role, f in split.items() if role != "purged"])
    export_parameters(model, subject_encoder, token_encoder, recipe, rows, vectors, directory, device)
    return pd.DataFrame(comparisons)


def run_fold(split, vectors, directory, settings, recipe, name, device="cpu", score_outer=False, compress=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    seed = settings["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    seed_device(seed, device)
    train, validation = split["train"], split["validation"]
    subject_encoder, token_encoder = fit_encoders(train, recipe)
    data = make_data(train, vectors, subject_encoder, token_encoder, recipe, device)
    if recipe.loss_weighting not in ("row", "pair", "sqrt_pair", "benchmark") or recipe.objective not in ("bce", "brier"):
        raise ValueError("Unknown loss weighting or objective.")
    if recipe.validation_view not in ("", "unseen_subject") or recipe.relative_center_weight < 0:
        raise ValueError("Unknown validation view or negative relative-tower weight.")
    if (recipe.identity_dropout or recipe.validation_view) and set(recipe.identity_fields) - set(recipe.fields):
        raise ValueError("identity_fields must be among the recipe fields.")
    if recipe.center not in ("", "subject", "item") or (recipe.center and recipe.center_weight <= 0):
        raise ValueError("center must be '', 'subject' or 'item' with a positive weight.")
    if recipe.center_scale_weight and recipe.center != "item":
        raise ValueError("center_scale_weight needs center='item'.")
    if recipe.center or recipe.relative_center_weight:
        keys = pd.MultiIndex.from_frame(train[list(recipe.fields)])
        s_codes, s_unique = pd.factorize(keys)
        i_codes, i_unique = pd.factorize(train.item_id)
        # make_data factorizes the same rows the same way, so columns match data's unique tables.
        assert len(s_unique) == len(data["subjects"]) and len(i_unique) == len(data["items"])
        as_t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        data["center_subjects"] = as_t(centering_weights(train, s_codes, len(s_unique)))
        data["center_items"] = as_t(centering_weights(train, i_codes, len(i_unique)))
    if recipe.loss_weighting != "row":
        weights = {"pair": pair_weights, "sqrt_pair": sqrt_pair_weights, "benchmark": benchmark_weights}[recipe.loss_weighting](train)
        data["weights"] = torch.as_tensor(weights, dtype=torch.float32, device=device)
    val = make_data(validation, vectors, subject_encoder, token_encoder, recipe, device)
    item_dim = data["items"].shape[1]
    masks = input_masks(subject_encoder, token_encoder, recipe, item_dim, device)
    model = ProposedIRT(subject_encoder.dimensions, item_dim, recipe.hidden, recipe.dropout, recipe.head,
                        relative_tower=bool(recipe.relative_center_weight)).to(device)
    group_columns = lambda names: np.flatnonzero(np.isin(subject_encoder.group_of_column,
                                                         [i for i, g in enumerate(subject_encoder.groups) if g in names]))
    if recipe.relative_center_weight:
        model.set_relative_columns(group_columns(RELATIVE_GROUPS))
    val_unseen = None
    if recipe.validation_view:
        # The same validation rows with the identity fields blanked: what an unseen subject looks like.
        keep = torch.ones(subject_encoder.dimensions, device=device)
        keep[torch.as_tensor(group_columns(recipe.identity_fields), dtype=torch.long, device=device)] = 0
        val_unseen = {**val, "subjects": val["subjects"] * keep}
    devices = sorted({str(p.device) for p in model.parameters()} | {str(t.device) for t in (*data.values(), *val.values())})
    if any(torch.device(d).type != torch.device(device).type for d in devices):
        raise RuntimeError("Parameters/tensors are not on the requested device.")
    allocated = allocated_bytes(device)
    print(f"{recipe.name}/{name}: device={devices}, subject_dim={subject_encoder.dimensions}, item_dim={item_dim}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate or settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=3, factor=.5)
    best, stale, state, best_epoch, history = float("inf"), 0, None, 0, []
    if not 0 <= recipe.ema_decay < 1:
        raise ValueError("ema_decay must be in [0, 1).")
    ema, steps = ({k: v.detach().clone() for k, v in model.state_dict().items()} if recipe.ema_decay else None), 0
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        for index in torch.randperm(len(train), device=device).split(settings["batch_size"]):
            optimizer.zero_grad()
            weight = data["weights"][index] if "weights" in data else None  # pair weights
            inputs = training_inputs(data, index, recipe, masks)
            target = data["labels"][index]
            if recipe.label_smoothing:
                target = target * (1 - recipe.label_smoothing) + recipe.label_smoothing / 2
            if recipe.head == "2pl" and recipe.objective == "bce":
                z = model.logits(*inputs)
                loss = F.binary_cross_entropy_with_logits(z, target, weight=weight)
            else:  # A 4PL output is a bounded probability, not a plain logit.
                p = model(*inputs)
                if recipe.objective == "brier":
                    error = (p - target) ** 2
                    loss = (error * weight).mean() if weight is not None else error.mean()
                else:
                    loss = F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), target, weight=weight)
            if recipe.center or recipe.a_penalty or recipe.relative_center_weight:
                loss = loss + regularizer(model, data, recipe)
            loss.backward()
            optimizer.step()
            if ema is not None:
                steps += 1
                decay = min(recipe.ema_decay, (1 + steps) / (10 + steps))  # warm-up: forget the initial weights
                with torch.no_grad():
                    for key, value in model.state_dict().items():
                        if value.dtype.is_floating_point:
                            ema[key].mul_(decay).add_(value, alpha=1 - decay)
                        else:
                            ema[key].copy_(value)
        if ema is not None:  # score and checkpoint the averaged weights; training continues from the live ones
            live = deepcopy(model.state_dict())
            model.load_state_dict(ema)
        tr, va = score(train, predict(model, data)), score(validation, predict(model, val))
        monitored = va["equal_pair_Brier"]
        if val_unseen is not None:
            monitored = (monitored + score(validation, predict(model, val_unseen))["equal_pair_Brier"]) / 2
        if not np.isfinite(monitored):
            raise RuntimeError("Nonfinite validation metric.")
        history.append(dict(epoch=epoch, learning_rate=optimizer.param_groups[0]["lr"],
                            **{"training_" + k: v for k, v in tr.items()},
                            **{"validation_" + k: v for k, v in va.items()}, validation_monitored=monitored))
        scheduler.step(monitored)
        if monitored < best:
            best, stale, state, best_epoch = monitored, 0, deepcopy(model.state_dict()), epoch
        else:
            stale += 1
        if ema is not None:
            model.load_state_dict(live)
        if epoch == 1 or epoch % 10 == 0 or stale >= settings["patience"]:
            print(f"{recipe.name}/{name}: epoch {epoch}, train row={tr['row_Brier']:.4f}, val pair={monitored:.4f}", flush=True)
        if stale >= settings["patience"]:
            break
    model.load_state_dict(state)
    torch.save(dict(model_version=MODEL_VERSIONS[recipe.head], recipe=asdict(recipe),
                    subject_categories=subject_encoder.categories,
                    subject_structured=subject_encoder.structured_state(),
                    item_vocabulary=token_encoder.vocabulary if token_encoder else [],
                    item_dim=item_dim, state_dict=state, text_encoding=TEXT_ENCODING,
                    best_epoch=best_epoch, seed=seed), directory / "best_model.pt")
    pd.DataFrame(history).to_csv(directory / "training_history.csv", index=False)
    # Outer rows stay unscored for item trials until the runner locks selection.
    visible = split if score_outer else {k: v for k, v in split.items() if k != "heldout"}
    result = evaluate_fold(model, subject_encoder, token_encoder, recipe, visible, vectors, directory, name, best_epoch, device,
                           compress)
    (directory / "settings.json").write_text(json.dumps(dict(
        **settings, recipe=asdict(recipe), model_version=MODEL_VERSIONS[recipe.head],
        subject_dimensions=subject_encoder.dimensions, item_dim=item_dim,
        subject_structured=dict(features=list(recipe.subject_structured), date=subject_encoder.date,
                                name_vocabulary_size=len(subject_encoder.name_vocabulary or [])),
        item_vocabulary_size=token_encoder.dimensions if token_encoder else 0,
        training_device=str(next(model.parameters()).device), training_tensor_devices=devices,
        accelerator_allocated_bytes_before_training=allocated, best_epoch=best_epoch, epochs_run=len(history),
        checkpoint_selection=("internal validation equal subject-ID/benchmark-pair Brier" + (
            "; averaged with the same score when identity fields are blanked" if recipe.validation_view else "")),
        weight_averaging=dict(ema_decay=recipe.ema_decay, warm_up="min(decay, (1 + step) / (10 + step))"),
        relative_tower=dict(center_weight=recipe.relative_center_weight,
                            groups=list(RELATIVE_GROUPS) if recipe.relative_center_weight else []),
        objective=(("Brier on probabilities" if recipe.objective == "brier" else
                    "BCE with logits" if recipe.head == "2pl" else "BCE on clamped 4PL probabilities")
                   + f" ({recipe.loss_weighting}-weighted, label smoothing {recipe.label_smoothing})"),
        penalties=dict(center=recipe.center or None, center_weight=recipe.center_weight, a_penalty=recipe.a_penalty,
                       center_scale_weight=recipe.center_scale_weight,
                       grouping="benchmark_id as a training-only grouping key; never an input"),
        effective_learning_rate=recipe.learning_rate or settings["learning_rate"],
        input_dropout=dict(field=recipe.field_dropout, setup=recipe.setup_dropout, setup_fields=list(SETUP_FIELDS),
                           record=recipe.record_dropout,
                           identity=recipe.identity_dropout, identity_fields=list(recipe.identity_fields),
                           token=recipe.token_dropout,
                           meaning="training only; dropped values are the zeros an unseen value gets"),
        outer_scored=score_outer, seconds=time.monotonic()-started,
        metadata_policy="Train-only categories/vocabulary; missing -> empty string; unknown -> zeros; no IDs or outcomes as features.",
    ), indent=2))
    del model, data, val
    clear_cache(device)
    return result
