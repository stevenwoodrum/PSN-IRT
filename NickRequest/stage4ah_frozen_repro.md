# Stage 4AH: Standalone Reproducibility Check for Frozen 4AB LOBO + 4AG Item Candidate

- **Status**: `PASSED` (`0` verification failures; `12` provenance gaps flagged precisely below)
- **Frozen receipt audited**: `reports/cavia_hillclimb/codex2_local_frozen_4ab_4ag_v1.json` (reused local public folds; genuine ordered-4PL CAVIA, inner-validation-only selection, frozen recipe unchanged)
- **Role-specific candidate components**:
  - **LOBO (8 folds, 307 pairs × 5 replay seeds = 1,535 pair-seeds)**: Stage 4AB inner-selected ordered-4PL asymptote/slope context rules (`results/expanded/cavia_4pl_stage4ab_fixed_epoch_asymptote_v1`, selected on 56 fixed-one-epoch Stage 4Z inner checkpoints) replayed on 24 non-EMA three-seed checkpoints (`results/expanded/cavia_4pl_stage4h_bench_heldout_no_ema_v1`, seeds `5814, 5815, 5816`).
  - **Original item holdout (64 pairs × 5 replay seeds = 320 pair-seeds)**: Stage 4AG independently trained three-seed item-only checkpoints (`results/expanded/cavia_4pl_stage4ag_item_validation_epoch_v1`, epoch `2` selected on `item_validation` for all 3 seeds) with item-validation-selected `base_delta_l2k0p5` context adaptation.
- **Deliverables**: `stage4ah_frozen_repro.py` (standalone stdlib verifier, receipt regenerator, optional `--live-replay` parity check, and embedded focused `unittest` suite) and this report. Prior reports and run directories were preserved unchanged.
- **Reused public data notice**: All eight LOBO folds and `item_holdout` are reused public folds previously inspected across Stages 1–4.

## 1. Role-Specific Hash & Provenance Verification

All hashes were recomputed directly against on-disk files using `cavia_stage4_confirm._sha256_file`, `cavia_stage4_confirm._sha256_obj`, `cavia_stage4_confirm.prefix_ledger_digest`, and read-only ZIP/pickletools checkpoint inspection from `stage4s_replay_verifier.inspect_checkpoint_metadata`.

- **Receipt-tracked files (`receipt_sha256`)**: `6/6` exact SHA-256 matches (`4AB/{outcome.json, frozen_choices.json, summary.csv}`, `4AG/{outcome.json, frozen_choices.json, summary.csv}`).
- **Outer checkpoints**: `24/24` unique LOBO `.pt` files (`4H_no_ema/frozen_recipe/seed{5814,5815,5816}/<fold>/best_model.pt`) and `3/3` unique independent item `.pt` files (`4AG/frozen_recipe/seed{5814,5815,5816}/item_holdout/best_model.pt`) verified for SHA-256, ZIP CRC integrity, `fold`, `model_config.head == "4pl_ordered"`, and distinctness of 4AG item checkpoints from inherited 4H item checkpoints.
- **Splits**: `9/9` exact SHA-256 matches against on-disk `.local-data/expanded_20261114_v1/splits/<fold>/indices.npz`.
- **Frozen inner-validation rules**: `9/9` exact canonical JSON SHA-256 matches against `4AB/frozen_choices.json` (8 LOBO) and `4AG/frozen_choices.json` (item). Verified inner-only selection on disk:
  - **LOBO**: `8/8` `4AB/<fold>/inner_ranking.csv` top-1 methods match the frozen rule; `56/56` Stage 4Z inner checkpoints match SHA-256 with `best_epoch == 1`, `epoch_selection == "fixed_one"`, and `excluded_inner_benchmark == <bench>`; `8/8` Stage 4Y `inner_prefixes.json` match `inner_prefix_sha256`.
  - **Item holdout**: `4AG/validation_epoch_curves.csv` covers epochs `{1, 2, 3}` on `eval_name == "item_validation"` (`no_ema`) and selects epoch `2` for all three seeds (`5814, 5815, 5816`); recomputing `4AG/validation_ranking.csv` from `4AG/validation_replay.csv` via `cavia_stage4_confirm.aggregate_replay_records` confirms `base_delta_l2k0p5` wins (`0.119536` ALC over `315` validation pair-seeds, prefix SHA-256 `1b33110dbf6a...`).
- **Outer replay-prefix ledgers**: `9/9` exact `prefix_ledger_digest` matches across receipt, `4AB`/`4AG`, `4H_no_ema/manifest.json`, and `4V`, plus byte-identical `canonical_prefixes.json` files across `4AB`/`4AG`, `4H_no_ema/comparators`, and `4V`.
- **Upstream shared artifacts**: `prepared.json` (`162ed931e98a...`), `nested_split_audit.csv` (`46f1021614f7...`), ProbityX simulator (`paiec/eval/protocol.py` `386b7c2a87b6...`, `paiec/eval/metrics.py` `9f1e3249b34f...`), `27/27` 2PL EMA held-out prediction parquets, and both runner scripts (`cavia_stage4ab_fixed_epoch_asymptote.py` `53bfc6cd0952...`, `cavia_stage4af_fixed_epoch_item.py` `3eb5155d736f...`) verified on disk.

| Role / Fold | Frozen Rule (Inner-Selected) | Rule SHA (12) | Split SHA (12) | Prefix SHA (12) | Ckpts (Epochs 5814/15/16) | Prefix Entries | Inner / Val Top ALC |
|---|---|---:|---:|---:|---|---:|---:|
| `benchmark__liveaopsbench` | `full_4pl_la0p5_lt2` | `55f8cc7e6e77` | `d6fb7e424ed4` | `88b8f2784615` | 3/3 (`3/1/1`) | 65 | 0.223824 |
| `benchmark__matharena` | `full_4pl_la0p5_lt2` | `55f8cc7e6e77` | `34a49caf437b` | `349113bf7b62` | 3/3 (`2/1/1`) | 405 | 0.216060 |
| `benchmark__multi_swebench` | `asym_only_la0p5` | `00f1e19dc0ca` | `102b252ea7b8` | `255528d35d51` | 3/3 (`2/2/2`) | 410 | 0.234854 |
| `benchmark__real_webagents` | `full_4pl_la0p5_lt1` | `61761ee8b676` | `4b09f761ac8d` | `7af941a5e0a5` | 3/3 (`1/2/2`) | 130 | 0.216972 |
| `benchmark__researchcodebench` | `full_4pl_la0p5_lt1` | `61761ee8b676` | `08c82c9484e4` | `b8435c879307` | 3/3 (`1/2/2`) | 155 | 0.210177 |
| `benchmark__swe_rebench` | `full_4pl_la0p5_lt1` | `48ec37db609e` | `e45470554c7a` | `460d44405a59` | 3/3 (`1/2/2`) | 5 | 0.214798 |
| `benchmark__swebench_live` | `full_4pl_la0p5_lt1` | `61761ee8b676` | `5db5d48f30ba` | `e23b2875328a` | 3/3 (`2/2/2`) | 220 | 0.213618 |
| `benchmark__tau2_bench` | `full_4pl_la0p5_lt1` | `61761ee8b676` | `d3b062a6c493` | `df451ecefa05` | 3/3 (`2/1/3`) | 145 | 0.214184 |
| `item_holdout` (4AG) | `base_delta_l2k0p5` | `ee65deefbf17` | `555cca15fc6f` | `41d086b62d03` | 3/3 (`2/2/2`) | 395 (320 orig) | 0.119536 |

## 2. Exact 2PL EMA, Beta(2,2), and 4V Control Comparisons

All metrics and paired deltas were recomputed from raw replay CSVs via `cavia_stage4_confirm.aggregate_replay_records` and `stage4o_paired_comparison.{collapse_to_pair_level, summarize_fold_effects, compute_clustered_uncertainty}`, verifying exact `(outer_fold, cohort, benchmark, subject, replay_seed, budget)` alignment, exact `alc == sum(w_b * brier_b)` identity (`atol=1e-12`), and zero difference between `4AB` comparator rows and `4H_no_ema/comparators/<fold>/replay.csv` (`atol=1e-15`). Every receipt metric and CI matches to `< 1e-15`.

### Equal-Pair Brier Curves & ALC

| Population | Method | Pairs | B0 | B1 | B3 | B7 | B15 | B31 | Equal-Pair ALC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LOBO | **4AB Frozen Candidate (3-seed ens)** | 307 | 0.250702 | 0.234416 | 0.217103 | 0.203226 | 0.195388 | 0.190337 | **0.214131** |
| LOBO | `ema_2pl_adapt` (3-seed) | 307 | 0.257213 | 0.239220 | 0.220812 | 0.205485 | 0.196123 | 0.190794 | 0.217129 |
| LOBO | `beta_2_2` | 307 | 0.250000 | 0.232328 | 0.214933 | 0.200752 | 0.191994 | 0.187338 | 0.211735 |
| LOBO | 4V (`selected_asymptote_ctx`) | 307 | 0.250702 | 0.238515 | 0.218087 | 0.203713 | 0.195725 | 0.190811 | 0.215359 |
| Original item | **4AG Frozen Candidate (3-seed ens)** | 64 | 0.123771 | 0.124694 | 0.124977 | 0.125617 | 0.125077 | 0.123718 | **0.124822** |
| Original item | `ema_2pl_adapt` (3-seed) | 64 | 0.123145 | 0.124980 | 0.126172 | 0.127163 | 0.126908 | 0.124779 | 0.125837 |
| Original item | `beta_2_2` | 64 | 0.250000 | 0.210532 | 0.174949 | 0.156186 | 0.144924 | 0.138801 | 0.176198 |
| Original item | 4V rule on 4AG checkpoints | 64 | 0.123771 | 0.126802 | 0.127345 | 0.127623 | 0.126164 | 0.124046 | 0.126368 |

Per-seed candidate ALCs: LOBO `5814=0.216658`, `5815=0.220190`, `5816=0.218708`; original item `5814=0.126764`, `5815=0.126469`, `5816=0.125919`.

### Paired Differences (`Δ = candidate − comparator`; negative favors candidate)

| Population | Comparison | Equal-Pair Δ | Equal-Bench Δ | Primary Cluster 95% t-CI | Primary p | Exact Sign-Flip p | Pair Wins | Fold Wins |
|---|---|---:|---:|---|---:|---:|---:|---:|
| LOBO (`G=8`) | 4AB vs `ema_2pl_adapt` | `-0.002998` | `-0.003204` | `[-0.01908, +0.01308]` (bench, df=7) | 0.6726 | 0.7734 | 156/307 | 5/8 |
| LOBO (`G=8`) | 4AB vs `beta_2_2` | `+0.002395` | `+0.005533` | `[-0.01064, +0.01544]` (bench, df=7) | 0.6771 | 0.6328 | 118/307 | 3/8 |
| LOBO (`G=8`) | 4AB vs 4V | `-0.001229` | `-0.001450` | `[-0.00401, +0.00155]` (bench, df=7) | 0.3305 | 0.3438 | 112/307 | 4/8 |
| Original item (`N=64`) | 4AG vs `ema_2pl_adapt` | `-0.001015` | — | `[-0.00302, +0.00099]` (subj, df=63) | 0.3147 | — | 39/64 | — |
| Original item (`N=64`) | 4AG vs `beta_2_2` | `-0.051376` | — | `[-0.05872, -0.04403]` (subj, df=63) | <0.0001 | — | 61/64 | — |
| Original item (`N=64`) | 4AG vs 4V rule (same ckpts) | `-0.001546` | — | `[-0.00216, -0.00093]` (subj, df=63) | <0.0001 | — | 53/64 | — |

### Per-Benchmark LOBO Breakdown (4AB vs `ema_2pl_adapt` and `beta_2_2`)

| Benchmark | Pairs | 4AB ALC | 2PL EMA ALC | Δ vs EMA | Wins vs EMA | Beta(2,2) ALC | Δ vs Beta | Wins vs Beta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `liveaopsbench` | 13 | 0.20589 | 0.21138 | `-0.00549` | 7/13 | 0.21415 | `-0.00825` | 7/13 |
| `matharena` | 81 | 0.23448 | 0.21923 | `+0.01524` | 15/81 | 0.22520 | `+0.00927` | 18/81 |
| `multi_swebench` | 82 | 0.17249 | 0.18631 | `-0.01382` | 63/82 | 0.18572 | `-0.01323` | 54/82 |
| `real_webagents` | 26 | 0.20382 | 0.19783 | `+0.00599` | 9/26 | 0.20582 | `-0.00201` | 13/26 |
| `researchcodebench` | 31 | 0.23084 | 0.23648 | `-0.00564` | 20/31 | 0.23049 | `+0.00035` | 14/31 |
| `swe_rebench` | 1 | 0.28334 | 0.28496 | `-0.00162` | 1/1 | 0.25887 | `+0.02448` | 0/1 |
| `swebench_live` | 44 | 0.24520 | 0.26793 | `-0.02274` | 29/44 | 0.23073 | `+0.01447` | 9/44 |
| `tau2_bench` | 29 | 0.22058 | 0.21815 | `+0.00244` | 12/29 | 0.20140 | `+0.01918` | 3/29 |

## 3. Missing Provenance Flagged Precisely

While all underlying artifacts verify cleanly on disk, the frozen receipt (`reports/cavia_hillclimb/codex2_local_frozen_4ab_4ag_v1.json`) and Stage 4AB run directory have **12 specific provenance gaps**:

1. **`missing_lobo_checkpoint_source_run` (`gap_in_receipt`)**: `lobo.source_run` names `cavia_4pl_stage4ab_fixed_epoch_asymptote_v1`, which contains zero `.pt` checkpoints; the 24 LOBO checkpoints reside under `results/expanded/cavia_4pl_stage4h_bench_heldout_no_ema_v1/frozen_recipe/seed{5814,5815,5816}/<fold>/best_model.pt` and are not recorded in either the receipt or `4AB/outcome.json`.
2. **`missing_4ab_manifest` (`gap_in_run_dir`)**: `cavia_stage4ab_fixed_epoch_asymptote.py` does not write `results/expanded/cavia_4pl_stage4ab_fixed_epoch_asymptote_v1/manifest.json`; `prepared_sha256`, `simulator_sha256`, `ledger_sha256`, and `source_4h` must be resolved from `4H_no_ema/manifest.json` and `4Z/manifest.json`.
3. **`stale_4v_setting_in_4ab_outcome` (`metadata_inconsistency`)**: `4AB/outcome.json` copies Stage 4V's `folds[fold].setting` verbatim rather than 4AB's selected rule on 6/8 LOBO folds (`matharena`, `real_webagents`, `researchcodebench`, `swe_rebench`, `swebench_live`, `tau2_bench`). Authoritative 4AB rules live in `4AB/frozen_choices.json` (which matches the frozen receipt 8/8).
4. **`missing_receipt_prepared_sha256` (`gap_in_receipt`)**: Frozen receipt omits `prepared_sha256` (`162ed931e98a...`, verified via `4H_no_ema`, `4AG`, `4V`, `4Z`, `4M`).
5. **`missing_receipt_simulator_sha256` (`gap_in_receipt`)**: Frozen receipt omits ProbityX `simulator_sha256` (`protocol.py`, `metrics.py`).
6. **`missing_receipt_ledger_sha256` (`gap_in_receipt`)**: Frozen receipt omits `nested_split_audit.csv` SHA-256 (`46f1021614f7...`).
7. **`missing_receipt_runner_sha256` (`gap_in_receipt`)**: Frozen receipt omits runner script SHA-256s (`4AB/frozen_choices.json` and `4AG/manifest.json` store them).
8. **`missing_receipt_git_commit` (`gap_in_receipt`)**: Neither the receipt nor `4AB`/`4AG` run manifests record a `git_commit` hash or receipt-generator script identifier.
9. **`missing_lobo_inner_selection_hashes` (`gap_in_receipt`)**: Frozen receipt omits `source_4z_outcome_sha256`, the 56 Stage 4Z inner checkpoint digests, the 8 Stage 4Y `inner_prefix_sha256` digests, and `4AB/<fold>/inner_ranking.csv` digests; additionally, Stage 4AB does not persist raw inner replay CSVs (only aggregated `inner_ranking.csv`).
10. **`missing_item_validation_hashes` (`gap_in_receipt`)**: Frozen receipt omits `4AG/manifest.json`, `validation_row_ids_sha256`, `validation_prefixes.json`, `validation_ranking.csv`, `validation_epoch_curves.csv`, and `original_item_replay.csv` digests.
11. **`missing_comparator_hashes` (`gap_in_receipt`)**: Frozen receipt omits the 9 `comparator_replay_sha256` digests (`4H_no_ema/comparators/<fold>/replay.csv`), the 9 outer candidate replay CSV digests, and the 27 `2PL EMA` prediction parquet digests; `4AG/original_item_replay.csv` contains no comparator rows (item controls must be joined from `4H_no_ema/comparators/item_holdout/replay.csv`).
12. **`missing_eval_responses_in_candidate_replay_csv` (`gap_in_replay_csv`)**: Candidate rows written by `cavia_stage4u.replay_fold` omit `eval_items` and `eval_responses` (blank in `4AB/<fold>/replay.csv`, absent in `4AG/original_item_replay.csv`); evaluation pool sizes and response counts are attested via `canonical_prefixes.json` and `4H_no_ema` comparator CSVs.

## 4. Minimal Commands for Verification & Receipt Regeneration

Read-only hash/control audit (pure stdlib `python3`):
```bash
python3 stage4ah_frozen_repro.py verify
```

Minimal command to regenerate the exact frozen receipt to a new file and assert field-by-field parity against `reports/cavia_hillclimb/codex2_local_frozen_4ab_4ag_v1.json`:
```bash
python3 stage4ah_frozen_repro.py regenerate-receipt --output /tmp/codex2_local_frozen_4ab_4ag_repro.json
```

Full live ML replay from the 27 verified checkpoints + receipt regeneration (project ML environment):
```bash
/Users/nishan/.claude/bin/psn-python stage4ah_frozen_repro.py regenerate-receipt --live-replay --output /tmp/codex2_local_frozen_4ab_4ag_repro.json
```

## 5. Focused Checks Run

- `python3 stage4ah_frozen_repro.py --self-test` (**4/4 PASS**, 25.08s, pure stdlib Python 3.9.6):
  1. `test_live_read_only_verification_passes`: verified 0 failures across 6/6 receipt files, 24/24 LOBO + 3/3 item checkpoints, 9/9 splits, 9/9 rules, 9/9 prefixes, 56/56 4Z inner checkpoints, 8/8 4Y inner prefixes, 27/27 2PL EMA parquets, and exact paired 2PL EMA / Beta(2,2) / 4V comparisons.
  2. `test_regenerated_receipt_matches_frozen_receipt_exactly`: verified exact field-by-field parity (`atol=1e-12`) between `regenerate_frozen_receipt()` and `reports/cavia_hillclimb/codex2_local_frozen_4ab_4ag_v1.json`.
  3. `test_tampered_checkpoint_split_rule_prefix_and_metric_are_flagged`: verified tamper detection on temporary receipt copies for mutated checkpoint SHA-256, split SHA-256, rule parameter, prefix SHA-256, and metric ALC.
  4. `test_inner_validation_only_and_independent_item_ancestry`: verified 4AG item epoch selection (`{5814: 2, 5815: 2, 5816: 2}`) and exact missing-provenance codes.
- `python3 stage4ah_frozen_repro.py regenerate-receipt --output /tmp/stage4ah_regen_check.json`: exited `0` (`REGEN OK`, temp file removed).
- Note: `--live-replay` was not executed in this sandbox because system `/usr/bin/python3` lacks `torch`/`numpy`/`pandas`; run with `/Users/nishan/.claude/bin/psn-python` to also re-execute the live PyTorch replay parity check.
