"""Versioned expansion of the frozen cohort; original rows, vectors and splits stay intact."""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from full_data_training import recorded_split, sha
from models.proposed_irt import ALL_SUBJECT_FIELDS
from models.text_chunking import TEXT_ENCODING, embed_text, make_text_encoder
from proposed_training import load_proposed_features
from run_feature_transfer import BASELINE_MANIFEST, ENCODER, RAW, ROOT, STUDY
from runtime import clear_cache, select_device

REVISION = "2129b56400c08cff167262d5b653ffc6665a0f56"
SOURCES = ROOT / "tmp/data_expansion_20261114" / REVISION
PREPARED = ROOT / ".local-data/expanded_20261114_v1"
ADDED = ("liveaopsbench", "tau2_bench", "swebench_live")
ORIGINAL = ("matharena", "multi_swebench", "real_webagents", "researchcodebench", "swe_rebench")
SAFE_EXTRA = {"source_model_label", "source_model_name", "model_config", "recorded_agent_model",
              "recorded_user_model", "implementation", "max_tokens", "temperature", "top_p",
              "agent_model", "user_model", "reasoning_effort", "user_reasoning_effort"}
SAFE_ITEM = {"domain", "repo", "track", "lang", "language", "competition", "category"}


def normalized(text):
    return re.sub(r"\s+", " ", text).strip()


def filtered_features(value, allowed):
    return ";".join(part for part in str(value or "").split(";") if part.split("=", 1)[0] in allowed)


def task_content(slug, content):
    if slug != "tau2_bench":
        return content
    data = json.loads(content)
    task = data["task"]
    # Author purpose/notes and hidden initial state are not model inputs. Put the user task
    # before the public policy so it survives the unchanged 2,048-token encoding limit.
    visible = {k: task[k] for k in ("user_scenario", "ticket") if task.get(k) is not None}
    assert visible
    return json.dumps(dict(task=visible, environment_info=data["environment_info"]), ensure_ascii=False, sort_keys=False)


def issue_key(raw_id):
    match = re.search(r"([\w.-]+)__([\w.-]+)-(\d+)(?:$|[^\d])", raw_id)
    return f"{match[1].lower()}/{match[2].lower()}#{int(match[3])}" if match else ""


def assign_groups(items):
    """Group prompt variants and repository-issue versions without looking at outcomes."""
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for row in items.itertuples():
        item = "item:" + row.item_id
        prompt = "prompt:" + hashlib.sha256(normalized(row.content).encode()).hexdigest()
        parent[find(item)] = find(prompt)
        if row.issue_key:
            parent[find(item)] = find("issue:" + row.issue_key)
    return {item: find("item:" + item) for item in items.item_id}


def split_groups(frame, seed, test=False):
    groups = sorted(frame.item_group.unique())
    if test:
        pool, held = train_test_split(groups, test_size=.2, random_state=seed)
        train, dev = train_test_split(sorted(pool), test_size=.2, random_state=seed + 1)
    else:
        train, dev = train_test_split(groups, test_size=.2, random_state=seed)
        held = []
    return {role: frame[frame.item_group.isin(values)].copy() for role, values in
            (("train", train), ("validation", dev), ("heldout", held))}


def prepare(output=PREPARED, device="mps"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    device = select_device(device)
    base, _, audit = load_proposed_features(STUDY, RAW, ENCODER, BASELINE_MANIFEST)
    original_columns = list(base)
    base["cohort"] = "original"
    scout_file = ROOT / "reports/data_expansion_20261114/source_scout.json"
    scout = json.loads(scout_file.read_text())
    for source in scout["source_files"]:
        assert sha(SOURCES / source["path"]) == source["sha256"]
    base_items = []
    for slug in ORIGINAL:
        items = pd.read_parquet(RAW / slug / "items.parquet", columns=["item_id", "raw_item_id", "content"])
        items = items[items.item_id.isin(base.item_id)].copy()
        items["issue_key"] = items.raw_item_id.fillna("").map(issue_key) if "swe" in slug else ""
        base_items.append(items)
    base_items = pd.concat(base_items, ignore_index=True)
    old_prompts = set(base_items.content.map(normalized))
    old_issues = set(base_items.issue_key) - {""}
    added, item_parts, counts = [], [], []
    for slug in ADDED:
        folder = SOURCES / slug / "formatted_tables"
        subjects, items, responses = (pd.read_parquet(folder / (name + ".parquet"))
                                      for name in ("subjects", "items", "responses"))
        assert subjects.subject_id.is_unique and items.item_id.is_unique and responses.response_id.is_unique
        eligible = responses[responses.response.notna()].copy()
        assert eligible.response.isin([0, 1]).all()
        before = len(eligible)
        if slug == "liveaopsbench":
            # Source documents repeated exports, not independent reruns; do not overweight them.
            eligible = eligible.sort_values("response_id").drop_duplicates(["subject_id", "item_id", "response"])
        counts.append(dict(benchmark=slug, source_rows=len(responses), ungraded=int(responses.response.isna().sum()),
                           removed_repeated_exports=before - len(eligible), binary_rows_before_overlap=len(eligible)))
        items["issue_key"] = items.raw_item_id.fillna("").map(issue_key) if "swe" in slug else ""
        items["content"] = [task_content(slug, text) for text in items.content]
        items["item_features"] = items.item_features.fillna("").map(lambda v: filtered_features(v, SAFE_ITEM))
        for field in ALL_SUBJECT_FIELDS:
            subjects[field] = subjects[field].fillna("").astype(str)
        subjects["subject_features_extra"] = subjects.subject_features_extra.map(lambda v: filtered_features(v, SAFE_EXTRA))
        joined = eligible.merge(subjects[["subject_id", *ALL_SUBJECT_FIELDS]], on="subject_id", validate="many_to_one")
        joined = joined.merge(items[["item_id", "content", "item_features"]], on="item_id", validate="many_to_one")
        assert len(joined) == len(eligible)
        joined["benchmark_id"] = slug
        for key in ("subject_id", "item_id", "response_id"):
            joined[key] = slug + ":" + joined[key].astype(str)
        items["item_id"] = slug + ":" + items.item_id
        item_parts.append(items[["item_id", "content", "issue_key"]])
        added.append(joined)
    aux = pd.concat(added, ignore_index=True)
    items = pd.concat(item_parts, ignore_index=True).drop_duplicates("item_id")
    exact = items.content.map(normalized).isin(old_prompts)
    issue = items.issue_key.isin(old_issues)
    blocked = set(items.loc[exact | issue, "item_id"])
    # A conservative near-duplicate check for math and coding text. Long agent-policy JSON
    # templates are grouped by literal visible task below, not approximate policy similarity.
    candidates = items[~items.item_id.isin(blocked) & ~items.item_id.str.startswith("tau2_bench:")]
    texts = base_items.content.map(normalized).drop_duplicates().tolist()
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(4, 5), min_df=2, max_features=100_000,
                                 dtype=np.float32, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts + candidates.content.map(normalized).tolist())
    index = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute", n_jobs=2).fit(matrix[:len(texts)])
    distance, position = index.kneighbors(matrix[len(texts):])
    near = candidates.assign(similarity=1 - distance[:, 0], matched_old_prompt=position[:, 0])
    near = near[near.similarity >= .985]
    blocked.update(near.item_id)
    near.to_csv(output / "near_duplicate_exclusions.csv", index=False)
    items.assign(exact_overlap=exact, issue_overlap=issue, excluded=items.item_id.isin(blocked)).drop(columns="content").to_parquet(
        output / "item_overlap_audit.parquet", index=False)
    aux = aux[~aux.item_id.isin(blocked)].copy()
    items = items[items.item_id.isin(aux.item_id)].copy()
    # tau2 public policy changes must not split repeated versions of the same user task.
    tau = items.item_id.str.startswith("tau2_bench:")
    items.loc[tau, "content"] = items.loc[tau, "content"].map(lambda text: json.dumps(json.loads(text)["task"], sort_keys=True))
    groups = assign_groups(items)
    aux["item_group"] = aux.item_id.map(groups)
    aux["row_id"] = np.arange(len(base), len(base) + len(aux))
    aux["cohort"] = "added"
    frame = pd.concat([base, aux[original_columns + ["cohort"]]], ignore_index=True)
    assert np.array_equal(frame.row_id, np.arange(len(frame))) and not frame.duplicated(["benchmark_id", "response_id"]).any()
    pd.testing.assert_frame_equal(frame.iloc[:len(base)][original_columns], base[original_columns])
    assert set(base.item_group).isdisjoint(aux.item_group)
    frame.to_parquet(output / "observations.parquet", index=False)
    retained = aux.groupby("benchmark_id").size()
    for row in counts:
        row["retained_rows"] = int(retained[row["benchmark"]])
        row["overlap_rows_removed"] = row["binary_rows_before_overlap"] - row["retained_rows"]
    folds = {}
    for fold in ["item_holdout"] + ["benchmark__" + b for b in ORIGINAL + ADDED]:
        if fold == "item_holdout":
            old = recorded_split(base, STUDY, "item")
            new = split_groups(aux, 5814, test=True)
        elif fold.removeprefix("benchmark__") in ORIGINAL:
            old = recorded_split(base, STUDY, fold)
            new = split_groups(aux, 5814)
        else:
            held = fold.removeprefix("benchmark__")
            old = recorded_split(base, STUDY, "final")
            outside = aux[aux.benchmark_id != held]
            heldout = aux[aux.benchmark_id == held]
            shared = set(heldout.item_group)
            new = split_groups(outside[~outside.item_group.isin(shared)], 5814)
            new["heldout"] = heldout
            new["purged"] = outside[outside.item_group.isin(shared)]
        roles = {}
        for role in ("train", "validation", "heldout", "purged"):
            roles[role] = pd.concat([old.get(role, base.iloc[:0]), new.get(role, aux.iloc[:0])]).row_id.to_numpy(dtype=int)
        assert len(np.concatenate(list(roles.values()))) == len(frame)
        assert len(np.unique(np.concatenate(list(roles.values())))) == len(frame)
        for left, right in (("train", "validation"), ("train", "heldout"), ("validation", "heldout")):
            assert set(frame.iloc[roles[left]].item_group).isdisjoint(frame.iloc[roles[right]].item_group)
        folder = output / "splits" / fold
        folder.mkdir(parents=True)
        np.savez(folder / "indices.npz", **roles)
        folds[fold] = dict(indices_sha256=sha(folder / "indices.npz"), rows={r: len(ids) for r, ids in roles.items()})
    prompts = frame.content.drop_duplicates().tolist()
    old_prompts_list = json.loads((STUDY / "prompts.json").read_text())
    old_vectors = np.load(STUDY / "prompt_vectors.npy", allow_pickle=False)
    lookup = dict(zip(old_prompts_list, old_vectors))
    missing = [text for text in prompts if text not in lookup]
    encoder = make_text_encoder(ENCODER, 2048, device=device, chunk_size=512)
    for start in range(0, len(missing), 256):
        batch = missing[start:start + 256]
        encoded = embed_text(encoder, batch, batch_size=32)
        lookup.update(zip(batch, encoded))
        print(f"Expanded prompts encoded: {min(start + 256, len(missing))}/{len(missing)} on {device}", flush=True)
    matrix = np.stack([lookup[text] for text in prompts])
    assert matrix.shape == (len(prompts), 384) and np.isfinite(matrix).all()
    assert all(np.array_equal(lookup[t], v) for t, v in zip(old_prompts_list, old_vectors))
    np.save(output / "prompt_vectors.npy", matrix)
    (output / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False))
    del encoder
    clear_cache(device)
    source_dir = output / "source"
    source_dir.mkdir()
    shutil.copy2(Path(__file__), source_dir / Path(__file__).name)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), revision=REVISION,
                    original_rows=len(base), added_rows=len(aux), rows=len(frame), datasets=counts,
                    original_audit=audit, source_scout_sha256=sha(scout_file), splits=folds,
                    preparation_sha256=sha(Path(__file__)), encoding=TEXT_ENCODING, encoding_device=device,
                    reused_vectors_bitwise_equal=True, new_prompts=len(missing), total_prompts=len(prompts),
                    filtering="Native binary labels only; remove documented LiveAoPS duplicate exports and all original-item overlaps (prompt/issue/near text).",
                    tau2_input="User scenario/ticket first, public policy/tools after; exclude task-author purpose/notes, hidden initial state, simulator guidelines.",
                    metadata="Original metadata unchanged. Added subject-extra/item features restricted to documented model/task attributes; provenance IDs/hashes excluded.",
                    limitation="Approximate text check is conservative, not proof of absence of all semantic overlap. Reused original outer tests remain exploratory.",
                    artifact_sha256={name: sha(output / name) for name in
                                     ("observations.parquet", "prompts.json", "prompt_vectors.npy", "item_overlap_audit.parquet", "near_duplicate_exclusions.csv")})
    (output / "prepared.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("original_rows", "added_rows", "rows", "datasets", "new_prompts")}, indent=2), flush=True)
    return output


def load(output=PREPARED):
    output = Path(output)
    manifest = json.loads((output / "prepared.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        assert sha(output / name) == digest, name
    frame = pd.read_parquet(output / "observations.parquet")
    prompts = json.loads((output / "prompts.json").read_text())
    matrix = np.load(output / "prompt_vectors.npy", allow_pickle=False)
    lookup = dict(zip(prompts, matrix))
    vectors = {r.item_id: lookup[r.content] for r in frame[["item_id", "content"]].drop_duplicates().itertuples()}
    return frame, vectors, manifest


def split(frame, fold, output=PREPARED):
    output = Path(output)
    manifest = json.loads((output / "prepared.json").read_text())
    path = output / "splits" / fold / "indices.npz"
    assert sha(path) == manifest["splits"][fold]["indices_sha256"]
    with np.load(path, allow_pickle=False) as indices:
        return {role: frame.iloc[indices[role]].copy() for role in indices.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    prepare(args.output, args.device)
