# Best hill-climbed method: expanded data, 2PL with structured subject features and weight averaging

This is the best recipe from the November 2026 hill-climb on predicting whether a model (the
*subject*) answers a benchmark task (the *item*) correctly. Two tests matter:

- **Held-out items:** new tasks from benchmarks and subjects seen in training.
- **Held-out benchmarks (LOBO, leave one benchmark out):** a whole benchmark is never seen in
  training. This is the hard case and the one the hill-climb targeted.

Scores are **equal-pair Brier**: average the squared error within each (benchmark, subject)
pair, then average the pairs equally. Lower is better; always predicting 0.5 scores **0.250**.

## The best method

**A 2PL item-response model whose subject ability and item parameters are predicted by two
small neural networks, trained on the expanded data with six changes to the training.**
In code it is the recipe `2pl_lobo_bc30_sfeat_id5_sqrtw_ema` in `src/proposed_training.py`.

**The model.** P(subject answers item correctly) = σ(a · (θ − b)).

- **θ (ability)** comes from a small network over the subject's metadata: name, provider,
  reasoning effort, release date, access date, harness, harness version and extra features.
- **b (difficulty) and a (discrimination)** come from a small network over the item: its
  MiniLM text embedding and its `item_features` tags.
- **No IDs are inputs**, so it can score subjects, items and whole benchmarks it has never seen.

**The training data.** The original 229,143 responses from five benchmarks, plus 100,684 from
three benchmarks added to the shared database later: LiveAoPSBench, tau2-bench and
SWE-bench-Live. That is 329,827 responses from eight benchmarks.

**The six training changes** (each matches a part of the recipe name):

| Name part | Change | Why |
|---|---|---|
| `bc30` | **Item-difficulty centering:** a penalty (weight 30) pushes each training benchmark's average difficulty b to 0 | The model can no longer guess an unseen benchmark's base rate from item text that resembles another benchmark. This was the biggest single gain. |
| `lobo` (recipe family) | **Subject-field dropout:** each subject field is blanked 20% of the time | Teaches the model what an unseen value (all zeros) means |
| `sfeat` | **Structured subject features:** release date as a number, and the model name split into tokens (`grok`, `3`, `mini`) | An unseen model still shares information with known ones of similar date and family |
| `id5` | **Identity dropout:** the whole-name fields are blanked 50% of the time | Forces ability to be read from the date and name tokens too |
| `sqrtw` | **Square-root pair weighting:** each (benchmark, subject) pair's loss weight grows with the square root of its size | Between weighting every response equally and every pair equally |
| `ema` | **Weight averaging:** an exponential moving average of the weights (decay 0.997) is what gets scored and saved | Smoother, less seed-dependent models |

Everything else is the standard setup: binary cross-entropy, AdamW (learning rate 3e-4),
batch 512, up to 100 epochs, and the checkpoint with the best internal-validation score.

**What it is not:** no log-a centering, no 4PL head, no test-time use of revealed labels, and
no post-hoc shrinkage.

## Summary of results

- **Scores** (three-seed probability ensemble, MPS, every fit audited):

  | Test | Score | Constant 0.5 | Training success rate |
  |---|---:|---:|---:|
  | Original held-out items | **0.1445** | 0.250 | 0.242 |
  | LOBO, original five benchmarks | **0.2543** | 0.250 | 0.258 |
  | LOBO, all eight benchmarks | **0.2657** | 0.250 | 0.260 |

- **Best tested recipe on all-eight LOBO,** and within 0.001 of the best on original items.
- **Still worse than predicting 0.5 on unseen benchmarks overall.** It beats 0.5 on four of
  the eight (MathArena, Multi-SWE-bench, WebAgents, LiveAoPSBench) and loses on SWE-rebench,
  SWE-bench-Live, ResearchCodeBench and tau2-bench.
- **Log-a centering is not part of it.** It was the best item recipe on the original data, but
  with the new data it got clearly worse on unseen benchmarks; see "Why not log-a centering".

## Data

| Collection | Responses | Notes |
|---|---:|---|
| Original five: MathArena, Multi-SWE-bench, WebAgents, ResearchCodeBench, SWE-rebench | 229,143 | Unchanged eligibility rules, rows, embeddings and splits |
| LiveAoPSBench | 69,199 | 65 repeated exports removed |
| tau2-bench | 23,210 | 132 ungraded records excluded (missing ≠ failure) |
| SWE-bench-Live | 8,275 | 5,957 ungraded excluded; 381 rows overlapping original items removed |
| **Total** | **329,827** | |

- **Source:** the three added collections appeared in the shared measurement database after
  the release we had pinned. All three are in the competition's permitted benchmark inventory.
  Builder: `src/expanded_data.py`; independent check: `scripts/verify_expanded_data.py`; pinned revision
  and the 18 source-file hashes: `reports/data_expansion_20261114/source_scout.json`.
- **Only binary outcomes are kept;** nothing is rounded. Added rows that overlap any original
  item are removed: exact or whitespace-normalized prompt match, the same repository issue, or
  near-identical text (character TF-IDF cosine ≥ 0.985).
- **tau2-bench prompts** keep the user's task first and drop author notes, hidden initial state
  and simulator guidelines. Answers, grading criteria and traces are never inputs.
- **Text vectors:** frozen MiniLM, up to 2,048 tokens in 512-token chunks, pooled to 384
  dimensions. 6,980 new prompts were encoded; the original vectors are reused bit for bit.
- **Splits:** nine folds. The original item holdout and five benchmark holdouts are preserved
  exactly for every original row; added data gets grouped train/validation/test portions.
  Three new folds each hold out one added benchmark. Original-five and all-eight LOBO are
  reported separately because they average different benchmark sets.

## Model

P(correct) = σ(a·(θ − b)): one ability θ per subject, and a difficulty b and discrimination
a > 0 per item (`src/models/proposed_irt.py`, version `proposed_2pl_scalar_v1`).

- **Subject network** (one-layer MLP, hidden 64) reads all eight subject fields that
  `predict()` receives: name, provider, reasoning effort, release date, access date, harness,
  harness version and extra features. Each is one-hot over training values; an unseen value
  is all zeros. Two structured features are appended:
  - **numeric release date:** scaled with the training mean and SD, clipped to ±3, plus a
    has-date flag;
  - **model-name tokens:** words and numbers from the name and from `subject_features_extra`
    (for example `grok`, `3`, `mini`), so an unseen model shares tokens with known ones.
- **Item network** (hidden 64) reads the MiniLM prompt vector and `item_features` tokens.
- **IDs are never inputs.** Subject, item and benchmark IDs and outcomes are excluded;
  `benchmark_id` is used only to group the centering penalty during training.

## Training recipe

Each ingredient was added in a hill-climb round, kept only if it helped across seeds, and
switched on through a `Recipe` field in `src/proposed_training.py`.

| Ingredient | Setting | What it does | Evidence |
|---|---|---|---|
| Item-difficulty centering | `center="item"`, weight 30 | Pushes each training benchmark's mean b to 0, so a benchmark's base rate must come from the subject side instead of item text that resembles another benchmark | Biggest single gain: LOBO 0.340 → 0.300 alone (original data, 3 seeds) |
| Subject-field dropout | 0.2 per field | Blanks whole fields during training, as an unseen value looks at prediction time | Part of the round 1–8 gain |
| Structured subject features | `subject_structured=("date", "name_tokens")` | Ranks unseen models from release date and name family | Subject rank correlation on unseen benchmarks 0.26 → 0.40 (original data) |
| Identity dropout | 0.5 on the name and extra-feature one-hots | Forces ability to also be read from tokens and date | Small; 0.3–0.8 behave the same |
| Square-root pair weighting | `loss_weighting="sqrt_pair"` | Each (benchmark, subject) pair's loss weight grows with √(its size): between row and equal-pair weighting | LOBO 0.2650 → 0.2628 against equal-pair weighting (six-seed means, original data) |
| Weight averaging (EMA) | decay 0.997 with warm-up | Scores and saves an average of recent weights instead of the last step's | No gain on the original data; best all-eight LOBO on the expanded data |
| Optimizer and checkpointing | AdamW 3e-4, weight decay 1e-5, batch 512, ≤ 100 epochs, patience 10, plateau halving | Keeps the checkpoint with the best internal-validation equal-pair Brier; outer tests are never used for selection | Unchanged from the 2PL baseline |

## Results on the expanded data

Three seeds (5814–5816), all nine folds. "Mean" averages the three models' scores;
"ensemble" averages their probabilities first. Full table: `reports/best_method/summary.csv`;
per benchmark: `reports/best_method/per_benchmark.csv`.

| Recipe | Original items (mean / ensemble) | Original-five LOBO (mean / ensemble) | All-eight LOBO (mean / ensemble) |
|---|---:|---:|---:|
| **`2pl_lobo_bc30_sfeat_id5_sqrtw_ema`** (this method) | **0.1477** / 0.1445 | 0.2574 / 0.2543 | **0.2697** / **0.2657** |
| Same recipe, ordered 4PL head | 0.1586 / 0.1536 | 0.2904 / 0.2792 | 0.3048 / 0.2941 |
| Same recipe, legacy 4PL head | 0.1578 / 0.1528 | 0.2912 / 0.2808 | 0.3044 / 0.2938 |
| `2pl_lobo_bc30_sfeat_id5_sqrtw` (no EMA) | 0.1511 / 0.1442 | 0.2604 / 0.2559 | 0.2751 / 0.2695 |
| `2pl_lobo_bc30_sdate` (date only, equal-pair weighting) | 0.1509 / **0.1438** | **0.2561** / **0.2528** | 0.2799 / 0.2759 |
| `2pl_lobo_bc30` (centering + field dropout only) | 0.1504 / 0.1449 | 0.2633 / 0.2601 | 0.2840 / 0.2795 |
| `2pl_lobo_bc30_sfeat_id5_sqrtw_ascale` (+ log-a centering) | 0.1494 / 0.1462 | 0.2791 / 0.2759 | 0.2948 / 0.2917 |
| `2pl_full` (no hill-climb changes) | 0.1562 / 0.1504 | 0.3424 / 0.3230 | 0.3419 / 0.3238 |
| Ordered 4PL (log-a recipe, 4PL head) | 0.1581 / 0.1525 | 0.2839 / 0.2775 | 0.2916 / 0.2858 |
| Approach 1 logistic (M02) | 0.1970 / 0.1970 | 0.2608 / 0.2606 | 0.2780 / 0.2778 |
| Steven's original Semantic IRT | 0.1946 / 0.1896 | 0.2845 / 0.2732 | 0.3204 / 0.3098 |

Paired by seed against its two nearest alternatives:

- **vs. no EMA:** original-five LOBO better in 3/3 seeds, all-eight in 2/3, items in 2/3.
  The margins are small next to seed spread.
- **vs. date only:** all-eight LOBO better in 3/3 seeds (about −0.010); original-five better
  in only 1/3. Date only remains the best choice if only the five original benchmarks matter.

Per held-out benchmark (ensembles; the lowest score in each row is in bold):

| Held-out benchmark | This method | Date only | Training success rate | Constant 0.5 |
|---|---:|---:|---:|---:|
| MathArena | **0.238** | 0.241 | 0.295 | 0.250 |
| Multi-SWE-bench | **0.243** | 0.269 | 0.263 | 0.250 |
| WebAgents | **0.233** | 0.233 | 0.240 | 0.250 |
| ResearchCodeBench | 0.254 | 0.244 | **0.240** | 0.250 |
| SWE-rebench | 0.305 | 0.277 | 0.252 | **0.250** |
| LiveAoPSBench (added) | 0.225 | **0.221** | 0.247 | 0.250 |
| tau2-bench (added) | 0.292 | 0.362 | 0.287 | **0.250** |
| SWE-bench-Live (added) | 0.338 | 0.360 | 0.258 | **0.250** |

The losses are concentrated where the base rate is far from anything in training. SWE-rebench
has a single subject, so its score measures only the level for one model.

## Why not a 4PL head

The 4PL adds a guessing floor c and a ceiling d: P = c + (d − c)·σ(a(θ − b)). We trained this
exact recipe with each 4PL head, changing nothing else (`scripts/run_expanded_ema_4pl.py`, same seeds,
folds and rows; 54 audited fits). Both heads are worse on every measure in all three seeds:

| Head (three-seed means; paired by seed against the 2PL) | Original items | Original-five LOBO | All-eight LOBO |
|---|---:|---:|---:|
| 2PL (this method) | 0.1477 | 0.2574 | 0.2697 |
| Ordered 4PL (c ≤ d guaranteed) | 0.1586 (+0.011, worse 3/3) | 0.2904 (+0.033, worse 3/3) | 0.3048 (+0.035, worse 3/3) |
| Legacy 4PL | 0.1578 (+0.010, worse 3/3) | 0.2912 (+0.034, worse 3/3) | 0.3044 (+0.035, worse 3/3) |

- **On unseen benchmarks the 4PL loses badly on MathArena** (ensemble 0.280 vs 0.238),
  **Multi-SWE-bench** (0.298 vs 0.243) and **tau2-bench** (0.445 vs 0.292). It is better only on
  LiveAoPSBench (0.212 vs 0.225) and SWE-bench-Live (0.301 vs 0.338).
- **It is also worse than the 4PL heads on the log-a recipe** (all-eight ensemble 0.294 vs
  0.284–0.286), so this recipe's training changes and a 4PL head do not combine well.
- **No asymptote problems:** neither head produced an item with d < c.

## Why not log-a centering

`center_scale_weight=10` also pushes each benchmark's mean log a to 0. On the original data it
was the best item recipe (six-seed ensemble 0.1426 items / 0.2579 LOBO). With the new data:

- **Original-five LOBO got worse:** 0.2593 → 0.2759 (ensemble, same three seeds), while every
  other main recipe stayed flat or improved (date 0.2585 → 0.2528).
- **It is the worst of the hill-climbed 2PL recipes on all-eight LOBO** (0.2917).
- **The item gain disappeared:** 0.1462 versus 0.1445 for this method.
- **Fixing the new data's share of the loss (15% or 30%) repaired part of the loss** but did
  not catch EMA (all-eight ensemble 0.2859; that study's report is kept locally, not committed).

## What did not help

- **On the original data:** centering ability instead of difficulty; token dropout; Brier
  loss; label smoothing; a lower learning rate; a discrimination penalty; dropping setup
  fields; equal weighting per benchmark; whole-record dropout; hidden 128 or 256; a second,
  per-benchmark-centered subject tower; a checkpoint rule that blanks identity fields; the
  4PL head (worse on items in every seed); larger text encoders (Qwen3-0.6B,
  EmbeddingGemma 2); MMDocRAG as extra training data; mixing recipes in one ensemble.
- **On the expanded data:** a single global difficulty penalty, or none, instead of
  per-benchmark centering. Both are worse on original-five and all-eight LOBO in every seed
  (+0.026 to +0.057; that study's report is kept locally, not committed). With no penalty the three added
  benchmarks improve by 0.013, but which benchmark a row belongs to is unknown at prediction
  time, so that cannot be used.
- **Every other model family** on the expanded data: 4PL heads, Approach 1 models, ordered
  metadata and Steven's original Semantic IRT.

## Limitations

- **The outer test sets were reused** for every comparison in the hill-climb, so the ranking is
  exploratory. A nested check (recipes ranked without loading the held-out benchmark) agreed
  with the outer ranking on the original data, but it covered one seed and a limited set of
  recipes, not EMA.
- **Three seeds on the expanded data;** paired differences between the top recipes are similar
  in size to the seed spread.
- **No hosted (Codabench) result.** The submission adapter `src/model.py` does not yet support
  structured subject features, and no all-data submission bundle has been trained.
- **Test-time adaptation** (using revealed labels at prediction time) was deliberately not used;
  it is the only source of an unseen benchmark's base rate.

## Reproduce

Run from the repository root with the project Python on a Mac GPU (MPS). First set up the original
229,143-row cohort as described in `README.md` (Approach 1 study, raw data and MiniLM encoder).
The downloaded tables, prepared data and run outputs are local and gitignored.

```bash
python scripts/download_expansion_sources.py    # the three added benchmarks at the pinned revision, hash-checked
python src/expanded_data.py                     # build .local-data/expanded_20261114_v1
python scripts/verify_expanded_data.py          # independent data check (required before training)
python scripts/run_expanded_models.py --run-name expanded_ema --methods 2pl_lobo_bc30_sfeat_id5_sqrtw_ema
python scripts/summarize_best_method.py results/expanded/expanded_ema --out reports/best_method_rerun
```

Training is three seeds × nine folds = 27 fits, roughly 20 minutes on an Apple-silicon GPU, each fit audited before the next.

`scripts/run_expanded_models.py` audits every fit with `scripts/verify_expanded_models.py` before the next one:
checkpoint probabilities must reproduce within 1e-6 (observed maximum 3e-8), with exact split
membership and train-only encoders. Tests: `python -m unittest discover -s tests -t .`.
