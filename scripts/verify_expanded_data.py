"""Independent raw-table, membership and embedding audit of the prepared expansion."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import expanded_data as data
from full_data_training import sha
from models.proposed_irt import ALL_SUBJECT_FIELDS
from models.text_chunking import embed_text, make_text_encoder
from proposed_training import load_proposed_features
from run_feature_transfer import BASELINE_MANIFEST, ENCODER, RAW, ROOT, STUDY
from runtime import clear_cache, select_device


def source_content(slug, text):
    if slug != "tau2_bench":
        return text
    source = json.loads(text)
    task = {key: source["task"][key] for key in ("user_scenario", "ticket")
            if source["task"].get(key) is not None}
    assert task
    return json.dumps({"task": task, "environment_info": source["environment_info"]}, ensure_ascii=False)


def allowlisted(value, allowed):
    return ";".join(token for token in str(value or "").split(";") if token.partition("=")[0] in allowed)


def issue(text):
    found = re.search(r"([\w.-]+)__([\w.-]+)-(\d+)(?:$|[^\d])", str(text))
    return (found[1].lower(), found[2].lower(), int(found[3])) if found else None


def check_membership(frame, parts, fold):
    ids = np.concatenate([part.row_id.to_numpy() for part in parts.values()])
    assert len(ids) == len(frame) and len(np.unique(ids)) == len(frame)
    assert set(ids) == set(frame.row_id)
    for left, right in (("train", "validation"), ("train", "heldout"), ("validation", "heldout")):
        assert set(parts[left].item_group).isdisjoint(parts[right].item_group)
        assert set(parts[left].item_id).isdisjoint(parts[right].item_id)
    if fold.startswith("benchmark__"):
        held = fold.removeprefix("benchmark__")
        assert set(parts["heldout"].benchmark_id) == {held}
        assert held not in set(parts["train"].benchmark_id) | set(parts["validation"].benchmark_id)


def verify(output=data.PREPARED, device="mps", embedding_samples=3):
    output = Path(output)
    device = select_device(device)
    frame, vectors, manifest = data.load(output)
    assert sha(output / "source/expanded_data.py") == manifest["preparation_sha256"]
    scout_path = ROOT / "reports/data_expansion_20261114/source_scout.json"
    assert sha(scout_path) == manifest["source_scout_sha256"]
    scout = json.loads(scout_path.read_text())
    for record in scout["source_files"]:
        assert sha(data.SOURCES / record["path"]) == record["sha256"]
    old, old_vectors, old_audit = load_proposed_features(STUDY, RAW, ENCODER, BASELINE_MANIFEST)
    assert old_audit == manifest["original_audit"]
    # Parquet round-tripping changes pandas' object/string dtype, not its values.
    pd.testing.assert_frame_equal(frame[frame.cohort == "original"][list(old)].reset_index(drop=True), old,
                                  check_dtype=False)
    for item, vector in old_vectors.items():
        assert np.array_equal(vectors[item], vector), item
    assert len(frame) == manifest["rows"] and np.array_equal(frame.row_id, np.arange(len(frame)))
    assert frame.response.isin([0, 1]).all() and not frame.duplicated(["benchmark_id", "response_id"]).any()
    overlap = pd.read_parquet(output / "item_overlap_audit.parquet")
    near = pd.read_csv(output / "near_duplicate_exclusions.csv")
    old_items = pd.concat([pd.read_parquet(RAW / slug / "items.parquet").assign(benchmark_id=slug)
                           for slug in data.ORIGINAL], ignore_index=True)
    old_items = old_items[old_items.item_id.isin(old.item_id)]
    normalize = lambda text: " ".join(text.split())
    old_texts = set(old_items.content.map(normalize))
    old_issues = {issue(row.raw_item_id) for row in old_items.itertuples() if "swe" in row.benchmark_id} - {None}
    checks, sampled_texts = [], []
    for slug in data.ADDED:
        source = data.SOURCES / slug / "formatted_tables"
        responses = pd.read_parquet(source / "responses.parquet")
        subjects = pd.read_parquet(source / "subjects.parquet").fillna("").set_index("subject_id")
        items = pd.read_parquet(source / "items.parquet").fillna("").set_index("item_id")
        assert subjects.index.is_unique and items.index.is_unique and responses.response_id.is_unique
        expected = responses[responses.response.notna()].copy()
        assert expected.response.isin([0, 1]).all()
        if slug == "liveaopsbench":
            expected = expected.sort_values("response_id").drop_duplicates(["subject_id", "item_id", "response"])
        exact = items.content.map(normalize).isin(old_texts)
        same_issue = items.raw_item_id.map(issue).isin(old_issues) if "swe" in slug else pd.Series(False, index=items.index)
        near_ids = set(near.item_id) if len(near) else set()
        blocked = {slug + ":" + str(i) for i in items.index[exact | same_issue]} | near_ids
        observed_blocked = set(overlap.loc[overlap.item_id.str.startswith(slug + ":") & overlap.excluded, "item_id"])
        assert observed_blocked == {i for i in blocked if i.startswith(slug + ":")}
        expected = expected[~(slug + ":" + expected.item_id.astype(str)).isin(blocked)]
        saved = frame[frame.benchmark_id == slug]
        ids = slug + ":" + expected.response_id.astype(str)
        assert set(saved.response_id) == set(ids)
        indexed = saved.set_index("response_id").loc[ids]
        for key in ("subject_id", "item_id"):
            assert np.array_equal(indexed[key], slug + ":" + expected[key].astype(str))
        assert np.array_equal(indexed.response, expected.response)
        for field in ALL_SUBJECT_FIELDS:
            values = subjects.loc[expected.subject_id, field].astype(str).to_numpy()
            if field == "subject_features_extra":
                values = np.array([allowlisted(v, data.SAFE_EXTRA) for v in values])
            assert np.array_equal(indexed[field], values), (slug, field)
        for row in saved.drop_duplicates("item_id").itertuples():
            raw_id = row.item_id[len(slug) + 1:]
            raw = items.loc[raw_id]
            assert row.content == source_content(slug, raw.content), row.item_id
            assert row.item_features == allowlisted(raw.item_features, data.SAFE_ITEM)
        unique = saved.drop_duplicates("content").sort_values("item_id")
        selected = np.linspace(0, len(unique) - 1, min(embedding_samples, len(unique)), dtype=int)
        sampled_texts += unique.iloc[selected].content.tolist()
        checks.append(dict(benchmark=slug, retained_rows=len(saved), source_rows=len(responses)))
    for fold in manifest["splits"]:
        parts = data.split(frame, fold, output)
        check_membership(frame, parts, fold)
        original_fold = "item" if fold == "item_holdout" else fold if fold.removeprefix("benchmark__") in data.ORIGINAL else "final"
        membership = pd.read_parquet(STUDY / "splits" / original_fold / "membership.parquet")
        for role in ("train", "validation", "heldout", "purged"):
            expected_role = "test" if role == "heldout" else role
            assert set(parts[role].loc[parts[role].cohort == "original", "row_id"]) == set(
                membership.loc[membership.partition == expected_role, "row_id"]), (fold, role)
    assert all(np.isfinite(v).all() and np.isclose(np.linalg.norm(v), 1, atol=1e-5) for v in vectors.values())
    assert embedding_samples > 0, "An independent embedding sample is required."
    encoder = make_text_encoder(ENCODER, 2048, device=device, chunk_size=512)
    fresh = embed_text(encoder, sampled_texts, batch_size=16)
    by_text = dict(zip(json.loads((output / "prompts.json").read_text()), np.load(output / "prompt_vectors.npy")))
    error = float(max(np.max(abs(v - by_text[t])) for t, v in zip(sampled_texts, fresh)))
    assert error < 1e-6, error
    del encoder
    clear_cache(device)
    receipt = dict(status="passed", verified_utc=datetime.now(timezone.utc).isoformat(),
                   verifier_sha256=sha(__file__), prepared_sha256=sha(output / "prepared.json"),
                   original_raw_and_vectors_verified=True, auxiliary_raw_feature_rejoin=True,
                   all_fold_memberships_verified=True, retained_sources=checks,
                   fresh_embedding_samples=len(sampled_texts), max_embedding_error=error, device=device,
                   limitation="No proof of all semantic duplicates. Near-text exclusions are checked against the saved ledger; no full nearest-neighbor rescan.")
    path = output / "DATA_VERIFICATION.json"
    if path.exists():
        path = output / ("DATA_VERIFICATION_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    path.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=data.PREPARED)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    verify(args.prepared, args.device)
