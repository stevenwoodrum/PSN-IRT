"""Recreate the ordered-4PL CAVIA result in CAVIA_4PL.md: train, adapt at test time, score.

Epochs and adaptation settings were selected beforehand and are frozen here.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import expanded_data
from models.cavia_irt import CaviaIRT
from models.proposed_irt import ALL_SUBJECT_FIELDS
from proposed_training import Recipe, fit_encoders, make_data
from runtime import seed_device, select_device


ROOT = Path(__file__).resolve().parents[1]
FEATURES = Recipe("cavia", fields=ALL_SUBJECT_FIELDS, item_features=True,
                  subject_structured=("date", "name_tokens"))
PAIR = ["benchmark_id", "subject_id"]
BUDGETS = (0, 1, 3, 7, 15, 31)
WEIGHTS = (.1, .2, .2, .2, .2, .1)
SEEDS = (5814, 5815, 5816)
REPLAY_SEEDS = range(5)
QUERY_ITEMS, TASKS_PER_BATCH, STEPS_PER_EPOCH, INNER_LR = 16, 16, 64, .5
ADAPT_STEPS, EPS = 10, 1e-6
ITEM = "item_holdout"

# Training epochs per fold, one per seed.
EPOCHS = {
    "benchmark__liveaopsbench": (3, 1, 1),
    "benchmark__matharena": (2, 1, 1),
    "benchmark__multi_swebench": (2, 2, 2),
    "benchmark__real_webagents": (1, 2, 2),
    "benchmark__researchcodebench": (1, 2, 2),
    "benchmark__swe_rebench": (1, 2, 2),
    "benchmark__swebench_live": (2, 2, 2),
    "benchmark__tau2_bench": (2, 1, 3),
    ITEM: (2, 2, 2),
}

# (ability step, floor/ceiling step, slope step, slope penalty). A zero step leaves that part frozen.
# The ability and floor/ceiling penalties are 0.5 everywhere. Every penalty is divided by k labels.
RULES = {
    "benchmark__liveaopsbench": (2., 1., .5, 2.),
    "benchmark__matharena": (2., 1., .5, 2.),
    "benchmark__multi_swebench": (2., 1., 0., 0.),
    "benchmark__real_webagents": (2., 1., .5, 1.),
    "benchmark__researchcodebench": (2., 1., .5, 1.),
    "benchmark__swe_rebench": (1., 1., .5, 1.),
    "benchmark__swebench_live": (2., 1., .5, 1.),
    "benchmark__tau2_bench": (2., 1., .5, 1.),
    ITEM: (2., 0., 0., 0.),
}


def episode_tasks(frame):
    """Subject-benchmark pairs with enough distinct prompt groups for one training episode."""
    tasks = []
    for rows in frame.groupby(PAIR, sort=True).indices.values():
        groups = frame.iloc[rows].groupby("item_group", sort=True).indices.values()
        if len(groups) >= BUDGETS[-1] + QUERY_ITEMS:
            tasks.append([rows[positions] for positions in groups])
    return tasks


def train(frame, vectors, seed, epochs, device):
    """Meta-train with one inner ability update per episode, for a fixed number of epochs."""
    tasks = episode_tasks(frame)
    torch.manual_seed(seed)
    seed_device(seed, device)
    rng = np.random.default_rng(seed)
    subjects, tokens = fit_encoders(frame, FEATURES)
    data = make_data(frame, vectors, subjects, tokens, FEATURES, device)
    config = dict(item_dim=data["items"].shape[-1], hidden_dim=64, ability_dim=8, head="4pl_ordered")
    model = CaviaIRT(subjects.dimensions, **config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    model.train()
    for _ in range(epochs * STEPS_PER_EPOCH):
        support = int(rng.choice(BUDGETS, p=WEIGHTS))
        rows = np.asarray([
            [rng.choice(task[i]) for i in rng.choice(len(task), support + QUERY_ITEMS, replace=False)]
            for task in (tasks[i] for i in rng.integers(len(tasks), size=TASKS_PER_BATCH))
        ])
        rows = torch.as_tensor(rows, device=device)
        labels = data["labels"][rows]
        logits = model.episode_logits(data["subjects"][data["s_idx"][rows[:, 0]]],
                                      data["items"][data["i_idx"][rows]], labels, support, INNER_LR, 1)
        loss = F.binary_cross_entropy_with_logits(logits, labels[:, support:])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval(), subjects, tokens, config


def shift_bounds(floor, ceiling, floor_shift, ceiling_shift):
    """Move floor and ceiling in logit space while keeping 0 < floor < ceiling < 1."""
    floor = floor.clamp(EPS, 1 - EPS)
    fraction = ((ceiling - floor) / (1 - floor)).clamp(EPS, 1 - EPS)
    new_floor = (torch.logit(floor) + floor_shift).sigmoid()
    new_fraction = (torch.logit(fraction) + ceiling_shift).sigmoid()
    return new_floor, new_fraction


def adapt(ability, a, b, c, d, labels, rule):
    """Fit the per-pair adjustments to the revealed labels; network weights stay fixed."""
    ability_lr, bounds_lr, slope_lr, slope_penalty = rule
    k = len(labels)
    shrink_ability = 1 + ability_lr * .5 / k
    shrink_bounds = 1 + bounds_lr * .5 / k
    shrink_slope = 1 + slope_lr * slope_penalty / k
    delta = torch.zeros_like(ability)
    floor_shift, ceiling_shift, log_slope = (ability.new_zeros(()) for _ in range(3))
    for _ in range(ADAPT_STEPS):
        slope = log_slope.clamp(-6, 6).exp()
        z = (a * (ability + delta)).sum(-1) - b
        if slope_lr:
            z = slope * z
        success = z.sigmoid()
        if bounds_lr:
            floor, fraction = shift_bounds(c, d, floor_shift, ceiling_shift)
            span = (1 - floor) * fraction
        else:
            floor, span = c, d - c
        p = floor + span * success
        safe = p.clamp(EPS, 1 - EPS)
        # Gradient of binary cross-entropy with respect to the probability.
        grad_p = torch.where(p == safe, (safe - labels) / (safe * (1 - safe)), 0.)
        grad_z = grad_p * (span * success * (1 - success))
        scaled = grad_z * slope if slope_lr else grad_z
        next_delta = (delta - ability_lr * (a * scaled.unsqueeze(-1)).mean(0)) / shrink_ability
        if bounds_lr:
            floor_grad = (grad_p * floor * (1 - p)).mean()
            ceiling_grad = (grad_p * span * (1 - fraction) * success).mean()
            floor_shift = (floor_shift - bounds_lr * floor_grad) / shrink_bounds
            ceiling_shift = (ceiling_shift - bounds_lr * ceiling_grad) / shrink_bounds
        if slope_lr:
            log_slope = ((log_slope - slope_lr * (grad_z * z).mean()) / shrink_slope).clamp(-6, 6)
        delta = next_delta
    return delta, floor_shift, ceiling_shift, log_slope


def predict_all(ability, a, b, c, d, indices, labels, rule):
    """Probabilities for every item of a pair after adapting on the revealed ones."""
    if not indices:
        return CaviaIRT.logits(ability, a, b, c, d).sigmoid().tolist()
    delta, floor_shift, ceiling_shift, log_slope = adapt(
        ability, a[indices], b[indices], c[indices], d[indices], ability.new_tensor(labels), rule)
    z = (a * (ability + delta)).sum(-1) - b
    if rule[2]:
        z = log_slope.clamp(-6, 6).exp() * z
    if rule[1]:
        c, fraction = shift_bounds(c, d, floor_shift, ceiling_shift)
        d = c + (1 - c) * fraction
    return torch.logit(c + (d - c) * z.sigmoid(), eps=EPS).sigmoid().tolist()


def score(frame, vectors, fits, rule, protocol):
    """Replay test-time adaptation on held-out pairs, averaging probabilities over the seeds."""
    frame = frame.sort_values("row_id").reset_index(drop=True)
    packs = []
    for model, subjects, tokens in fits:
        data = make_data(frame, vectors, subjects, tokens, FEATURES, "cpu")
        packs.append((data, model.subject_net(data["subjects"]), model.item_parameters(data["items"])))

    records = []
    for (benchmark, subject), positions in frame.groupby(PAIR, sort=True).indices.items():
        rows = frame.iloc[positions]
        responses = rows.groupby("item_id", sort=True).indices
        if len(responses) < protocol.MIN_ITEMS:
            continue
        items = list(responses)
        index = {item: i for i, item in enumerate(items)}
        first = [positions[group[0]] for group in responses.values()]
        pair = protocol.Pair(
            {"normalized_name": subject}, benchmark,
            {item: {"item_content": item, "benchmark_id": benchmark} for item in items},
            {item: rows.iloc[group].response.astype(int).tolist() for item, group in responses.items()},
        )
        members = []
        for data, abilities, parameters in packs:
            codes = data["i_idx"][first]
            members.append((abilities[data["s_idx"][first[0]]], *(value[codes] for value in parameters)))
        cache = {}

        def predict(inputs, labeled):
            evidence = tuple((index[example[1]["item_content"]], label) for example, label in labeled)
            if evidence not in cache:
                seen = [i for i, _ in evidence]
                labels = [label for _, label in evidence]
                probabilities = [predict_all(*member, seen, labels, rule) for member in members]
                cache[evidence] = [sum(values) / len(values) for values in zip(*probabilities)]
            return cache[evidence][index[inputs[1]["item_content"]]]

        for replay_seed in REPLAY_SEEDS:
            result = protocol.run_pair(pair, predict, split_seed=replay_seed, order_seed=100 + replay_seed)
            records.append(dict(
                benchmark=benchmark, subject=subject, replay_seed=replay_seed,
                cohort=rows.cohort.iloc[0], alc=result.alc,
                **{f"brier_{n}": result.brier[n] for n in BUDGETS},
            ))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="cavia_4pl")
    parser.add_argument("--probityx", type=Path, default=ROOT / ".local-data/probityx-2e9679d",
                        help="ProbityX checkout at commit 2e9679d (provides paiec/eval).")
    parser.add_argument("--item-device", default="auto", help="Device for the item-holdout networks.")
    parser.add_argument("--folds", nargs="+", choices=list(EPOCHS), default=list(EPOCHS))
    args = parser.parse_args()
    if not (args.probityx / "paiec/eval/protocol.py").is_file():
        parser.error(f"No ProbityX simulator under {args.probityx}.")
    sys.path.insert(0, str(args.probityx.resolve()))
    from paiec.eval import protocol

    frame, vectors, _ = expanded_data.load()
    output = ROOT / "results/expanded" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for fold in args.folds:
        parts = expanded_data.split(frame, fold)
        device = select_device(args.item_device if fold == ITEM else "cpu")
        fits = []
        for seed, epochs in zip(SEEDS, EPOCHS[fold]):
            torch.set_num_threads(1 if fold == ITEM else 2)
            model, subjects, tokens, config = train(parts["train"], vectors, seed, epochs, device)
            model.cpu()
            torch.save(dict(
                state_dict=model.state_dict(), model_config=config, subject_categories=subjects.categories,
                subject_structured=subjects.structured_state(), item_vocabulary=tokens.vocabulary,
                fold=fold, seed=seed, epochs=epochs,
            ), output / f"{fold}_seed{seed}.pt")
            fits.append((model, subjects, tokens))
        torch.set_num_threads(1)
        with torch.inference_mode():
            records = score(parts["heldout"], vectors, fits, RULES[fold], protocol)
        results.append(records.assign(fold=fold))
        print(f"{fold}: ALC {records.alc.mean():.5f} on {len(records)} pair-draws", flush=True)

    results = pd.concat(results, ignore_index=True)
    results.to_csv(output / "replay.csv", index=False)
    populations = {
        "lobo": results[results.fold != ITEM],
        "original_item_holdout": results[(results.fold == ITEM) & (results.cohort == "original")],
    }
    columns = ["alc", *(f"brier_{n}" for n in BUDGETS)]
    summary = {name: dict(rows[columns].mean(), pair_draws=len(rows))
               for name, rows in populations.items() if len(rows)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
