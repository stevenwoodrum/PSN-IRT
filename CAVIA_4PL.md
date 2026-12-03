# Ordered 4PL with CAVIA test-time adaptation

## Result

Brier ALC over label budgets 0, 1, 3, 7, 15 and 31. Lower is better. LOBO is leave-one-benchmark-out
(307 subject-benchmark pairs); item holdout is unseen prompts on known benchmarks (64 pairs).
Both use five label draws.

Scores come from a local test-time adaptation (TTA) simulation, not the official evaluator: we use
the open-source [ProbityX simulator](https://github.com/omuili/probityx-aims-2026/blob/2e9679d7ebc4b918e18de0e9d3933264287fb4ca/paiec/eval/protocol.py),
which for each subject-benchmark pair with at least 80 items reveals labels on random items from one
half, at each budget above, and scores predictions on the other half; pairs count equally.

| Method | LOBO | Item holdout |
|---|---:|---:|
| **Ordered 4PL CAVIA (this document)** | **0.21413** | **0.12482** |
| 2PL EMA with `adapt()` | 0.21713 | 0.12584 |
| Beta(2,2) label mean | 0.21174 | 0.17620 |

| Labels | 0 | 1 | 3 | 7 | 15 | 31 |
|---|---:|---:|---:|---:|---:|---:|
| LOBO | 0.2507 | 0.2344 | 0.2171 | 0.2032 | 0.1954 | 0.1903 |
| Item holdout | 0.1238 | 0.1247 | 0.1250 | 0.1256 | 0.1251 | 0.1237 |

The point estimates beat 2PL EMA on both splits, by 0.0030 and 0.0010. Both cluster-bootstrap 95%
intervals include zero, so neither margin is statistically established. Beta(2,2) is still better
on LOBO.

Comparators: "2PL EMA with `adapt()`" is the frozen 2PL EMA ensemble from
[HILLCLIMB_METHOD.md](HILLCLIMB_METHOD.md) plus a logit shift with a Gaussian prior (standard
deviation 1.0) fitted to the revealed labels. "Beta(2,2)" predicts `(2 + correct) / (4 + k)`.

## Model

    P(correct) = c + (d - c) * sigmoid(a · theta - b),    c < d

`theta` is an 8-dimensional subject ability, `a` and `b` are item discrimination and difficulty, and
`c` and `d` are the item's floor and ceiling. Unlike the 2PL EMA comparator, which uses a single
ability number per subject, `theta` and `a` are both vectors of 8 numbers combined by a dot product,
so no one dimension has an assigned meaning (`a` can be negative).

Networks with hidden size 64 predict these values: ability from subject metadata (such as model name,
provider and release date), and the item values from `all-MiniLM-L6-v2` prompt embeddings plus item
features. Data: 329,827 binary responses (`src/expanded_data.py`).

## Training

- CAVIA: each episode updates the ability context once (step size 0.5), then scores 16 query items.
- Learning rate 3e-4, weight decay 1e-5, 16 episodes per batch, 64 batches per epoch.
- Seeds 5814, 5815, 5816. Predicted probabilities are averaged across seeds.
- No weight EMA.
- LOBO: the epoch is chosen on a benchmark held out inside the training pool, separately per fold and seed.
- Item holdout: separate checkpoints, epoch 2 for all seeds, chosen on item validation.

| LOBO fold (held-out benchmark) | Epochs for seeds 5814 / 5815 / 5816 |
|---|---|
| liveaopsbench | 3 / 1 / 1 |
| matharena | 2 / 1 / 1 |
| multi_swebench | 2 / 2 / 2 |
| real_webagents | 1 / 2 / 2 |
| researchcodebench | 1 / 2 / 2 |
| swe_rebench | 1 / 2 / 2 |
| swebench_live | 2 / 2 / 2 |
| tau2_bench | 2 / 1 / 3 |

## Test-time adaptation

Network weights stay fixed. Ten gradient steps on the mean cross-entropy of the `k` revealed labels,
starting from zero, with a proximal L2 penalty of `strength / k`. The adjustments are an ability
shift, one floor shift and one ceiling shift (in logit space, shared across items), and one log
slope scale. Entries below are `step size, strength`.

| Role | Ability | Floor and ceiling | Slope |
|---|---|---|---|
| liveaopsbench, matharena | 2.0, 0.5 | 1.0, 0.5 | 0.5, 2.0 |
| real_webagents, researchcodebench, swebench_live, tau2_bench | 2.0, 0.5 | 1.0, 0.5 | 0.5, 1.0 |
| swe_rebench | 1.0, 0.5 | 1.0, 0.5 | 0.5, 1.0 |
| multi_swebench | 2.0, 0.5 | 1.0, 0.5 | frozen |
| item holdout | 2.0, 0.5 | frozen | frozen |

Each LOBO row was selected on inner folds that exclude the held-out benchmark.

## Why it does well

| Change | Evidence (Brier ALC) |
|---|---|
| Adapt floor, ceiling and slope, not just ability | LOBO 0.22400 to 0.21394, same checkpoints, one global rule |
| Ten adaptation steps instead of one | LOBO 0.2595 to 0.2252, one seed |
| Choose the epoch on an unseen benchmark | LOBO 0.2252 to 0.2219, one seed |
| Adapt ability only on known benchmarks | Item holdout 0.12694 to 0.12482 |

A likely explanation, not tested directly: a new benchmark can shift pass rates in ways ability
cannot express, while on known benchmarks the learned floors and ceilings already fit.

## Recreate

[src/cavia_4pl.py](src/cavia_4pl.py) trains all 27 networks (nine splits, three seeds), adapts them and
scores them. It uses [src/models/cavia_irt.py](src/models/cavia_irt.py) and the existing data code.

1. Build the data as in the "Reproduce" section of [HILLCLIMB_METHOD.md](HILLCLIMB_METHOD.md):
   `scripts/download_expansion_sources.py`, `src/expanded_data.py`, `scripts/verify_expanded_data.py`.
2. Get the scoring simulator (not part of this repository):

        git clone https://github.com/omuili/probityx-aims-2026 .local-data/probityx-2e9679d
        git -C .local-data/probityx-2e9679d checkout 2e9679d7ebc4b918e18de0e9d3933264287fb4ca

3. Run:

        python src/cavia_4pl.py --run-name cavia_4pl

Scores are written to `results/expanded/cavia_4pl/summary.json`. The item-holdout networks train on
a GPU when one is available; the others train on CPU.

On the original machine and prepared data, this script gave weights identical to the original research
checkpoints for all 27 networks, and this model's LOBO and item-holdout scores in the tables above
matched the recorded values to within 1e-15. Steps 1 and 2 were not rerun, and other hardware or
library versions may give slightly different numbers.

The epochs and adaptation settings are frozen in the script. It does not rerun the searches that
chose them, or the two comparators.

### Demo page

[index.html](index.html) replays three held-out pairs label by label, comparing 2PL with this
model. It is built from the checkpoints above without retraining:

        python demo/export_demo.py      # replay all LOBO pairs (writes demo/demo_data_all.json, ~100 MB, not in Git)
        python demo/select_demo.py      # pick the three examples (writes demo/demo_data.json and .js)
        python demo/build_static.py     # inline the data into index.html at the repository root

## Limits

- **Not one rule.** Settings and checkpoints differ between roles. One global full rule scores 0.21394
  LOBO but 0.12673 on item holdout, which loses to 2PL EMA there.
- **Reused test folds.** Many variants were compared on these folds, so the margins are likely optimistic.
- **Item checkpoint ancestry.** Item epochs and training pool overlap data used in earlier LOBO selection.
- **No untouched benchmark** was available for a fresh confirmation.

## What did not help enough

- Meta-training through ten steps (0.2585 LOBO, one seed).
- Weight EMA, context-plus-intercept, and retraining variants (learned step sizes, field dropout,
  benchmark-shift episodes) did not become part of the best model.
- Scalar output offsets and blends with the Beta mean can score lower on LOBO, but they are output
  calibration or hybrids, and the Beta blends are much worse on item holdout.
