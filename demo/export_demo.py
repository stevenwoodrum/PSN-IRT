"""Export item-level predictions for the 4PL CAVIA demo page.

Replays every eligible LOBO pair with the ProbityX protocol (split seed 0, order seed 100), using
the frozen 4PL CAVIA checkpoints in results/expanded/cavia_4pl_recreate_v1 and the frozen 2PL EMA
held-out predictions. For each pair it records predictions after every label count 0..31.
Nothing is retrained. Writes demo/demo_data.json and demo/all_pairs.csv.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".local-data/probityx-2e9679d"))

import expanded_data  # noqa: E402
from cavia_4pl import FEATURES, RULES, SEEDS, BUDGETS, predict_all  # noqa: E402
from models.cavia_irt import CaviaIRT  # noqa: E402
from models.proposed_irt import CategoricalEncoder, TokenEncoder  # noqa: E402
from proposed_training import make_data  # noqa: E402
from paiec.eval import protocol  # noqa: E402
from paiec.eval.metrics import alc  # noqa: E402

CAVIA_RUN = ROOT / "results/expanded/cavia_4pl_recreate_v1"
EMA_RUN = ROOT / "results/expanded/expanded_main_mps_20261114_v1/2pl_lobo_bc30_sfeat_id5_sqrtw_ema"
OUT = Path(__file__).resolve().parent
SPLIT_SEED, ORDER_SEED = 0, 100
LOBO = [fold for fold in RULES if fold.startswith("benchmark__")]
PAIR = ["benchmark_id", "subject_id"]


def load_cavia(fold):
    fits = []
    for seed in SEEDS:
        ck = torch.load(CAVIA_RUN / f"{fold}_seed{seed}.pt", map_location="cpu", weights_only=True)
        subjects = CategoricalEncoder(ck["subject_categories"], **ck["subject_structured"])
        tokens = TokenEncoder(ck["item_vocabulary"])
        model = CaviaIRT(subjects.dimensions, **ck["model_config"])
        model.load_state_dict(ck["state_dict"])
        fits.append((model.eval(), subjects, tokens))
    return fits


def ema_probabilities(fold):
    """Three-seed mean of the frozen 2PL EMA held-out probabilities, by row_id."""
    parts = [pd.read_parquet(EMA_RUN / f"seed{seed}" / fold / "heldout_predictions.parquet",
                             columns=["row_id", "probability"]).set_index("row_id").probability
             for seed in SEEDS]
    return pd.concat(parts, axis=1).mean(axis=1)


def brier_on(eval_ids, responses, probs):
    p = np.concatenate([np.full(len(responses[i]), probs[i]) for i in eval_ids])
    y = np.concatenate([np.asarray(responses[i], float) for i in eval_ids])
    return float(np.mean((p - y) ** 2))


def replay_fold(fold, frame, vectors):
    heldout = expanded_data.split(frame, fold)["heldout"].sort_values("row_id").reset_index(drop=True)
    ema = ema_probabilities(fold)
    packs = []
    for model, subjects, tokens in load_cavia(fold):
        data = make_data(heldout, vectors, subjects, tokens, FEATURES, "cpu")
        packs.append((data, model.subject_net(data["subjects"]), model.item_parameters(data["items"])))

    pairs = []
    for (benchmark, subject), positions in heldout.groupby(PAIR, sort=True).indices.items():
        rows = heldout.iloc[positions]
        groups = rows.groupby("item_id", sort=True).indices
        if len(groups) < protocol.MIN_ITEMS:
            continue
        items = list(groups)
        index = {item: i for i, item in enumerate(items)}
        first = [positions[g[0]] for g in groups.values()]
        responses = {item: rows.iloc[g].response.astype(int).tolist() for item, g in groups.items()}
        members = []
        for data, abilities, parameters in packs:
            codes = data["i_idx"][first]
            members.append((abilities[data["s_idx"][first[0]]], *(v[codes] for v in parameters)))
        p2 = {item: float(ema.loc[heldout.row_id.iloc[positions[g[0]]]]) for item, g in groups.items()}

        # Run the protocol once to get the exact acquisition trajectory and revealed labels.
        seen = []
        cache = {}

        def predict(inputs, labeled):
            evidence = tuple((index[ex[1]["item_content"]], label) for ex, label in labeled)
            if len(evidence) > len(seen):
                seen[:] = evidence
            if evidence not in cache:
                ids = [i for i, _ in evidence]
                labels = [label for _, label in evidence]
                probs = [predict_all(*m, ids, labels, RULES[fold]) for m in members]
                cache[evidence] = [sum(v) / len(v) for v in zip(*probs)]
            return cache[evidence][index[inputs[1]["item_content"]]]

        pair = protocol.Pair({"normalized_name": subject}, benchmark,
                             {i: {"item_content": i, "benchmark_id": benchmark} for i in items}, responses)
        result = protocol.run_pair(pair, predict, split_seed=SPLIT_SEED, order_seed=ORDER_SEED)
        _, eval_ids = protocol.split_pool(items, SPLIT_SEED)
        assert [items[i] for i, _ in seen] == result.acquired

        # Predictions after every label count 0..31 (the protocol only scores six of them).
        p4_by_k = []
        for k in range(len(seen) + 1):
            evidence = tuple(seen[:k])
            ids = [i for i, _ in evidence]
            labels = [label for _, label in evidence]
            probs = [predict_all(*m, ids, labels, RULES[fold]) for m in members]
            p4_by_k.append([sum(v) / len(v) for v in zip(*probs)])
        brier4 = [brier_on(eval_ids, responses, {it: pk[index[it]] for it in eval_ids}) for pk in p4_by_k]
        brier2 = brier_on(eval_ids, responses, p2)
        for n in BUDGETS:  # the per-k replay must reproduce the protocol's own scores
            assert abs(brier4[min(n, len(seen))] - result.brier[n]) < 1e-9

        meta = rows.iloc[0]
        content = rows.drop_duplicates("item_id").set_index("item_id").content
        pairs.append(dict(
            fold=fold, benchmark=benchmark, subject_id=subject,
            model=meta.normalized_name, provider=meta.provider, harness=meta.harness,
            reasoning_effort=meta.reasoning_effort, release_date=meta.release_date,
            n_items=len(items), n_eval=len(eval_ids),
            alc4=result.alc, alc2=alc({n: brier2 for n in BUDGETS}),
            brier4=brier4, brier2=brier2,
            acquired=[dict(id=items[i], label=int(y), text=str(content[items[i]])[:400]) for i, y in seen],
            eval=[dict(id=it, text=str(content[it])[:400], outcomes=responses[it], p2=p2[it],
                       p4=[pk[index[it]] for pk in p4_by_k]) for it in eval_ids],
        ))
    return pairs


def main():
    torch.set_num_threads(2)
    frame, vectors, _ = expanded_data.load()
    pairs = []
    with torch.inference_mode():
        for fold in LOBO:
            fold_pairs = replay_fold(fold, frame, vectors)
            print(f"{fold}: {len(fold_pairs)} pairs", flush=True)
            pairs += fold_pairs

    table = pd.DataFrame([{k: v for k, v in p.items() if k not in ("acquired", "eval", "brier4")} for p in pairs])
    table["gain"] = table.alc2 - table.alc4
    table.to_csv(OUT / "all_pairs.csv", index=False)

    # Cross-check with the recorded replay (seed 0).
    recorded = pd.read_csv(CAVIA_RUN / "replay.csv").query("replay_seed == 0 and fold != 'item_holdout'")
    check = table.merge(recorded[["benchmark", "subject", "alc"]],
                        left_on=["benchmark", "subject_id"], right_on=["benchmark", "subject"])
    print(f"max |ALC - recorded| = {(check.alc4 - check.alc).abs().max():.2e} over {len(check)} pairs")
    print(f"mean ALC seed 0: 2PL {table.alc2.mean():.4f}, 4PL CAVIA {table.alc4.mean():.4f}")
    print(table.groupby("benchmark")[["alc2", "alc4", "gain"]].agg(["mean", "median", "count"]).round(4))

    (OUT / "demo_data_all.json").write_text(json.dumps(pairs, default=float))


if __name__ == "__main__":
    main()
