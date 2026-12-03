"""Pick the demo pairs from demo_data_all.json and write demo/demo_data.js for the page.

Three examples, all from pairs with one recorded run per task (so every truth value is 0 or 1):
each chosen because one task's 4PL prediction moves a long way toward its true outcome between
0 and 31 labels. These are showcases, not typical pairs, and the page says so. The all-benchmark
scene shows the averages.
Aggregate numbers come from the recorded five-draw replays.
"""

import json
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
MAX_SQUARES = 150
NAMES = {"tau2_bench": "τ²-bench", "swebench_live": "SWE-bench-Live", "multi_swebench": "Multi-SWE-bench",
         "matharena": "MathArena", "real_webagents": "WebAgents", "researchcodebench": "ResearchCodeBench",
         "swe_rebench": "SWE-rebench", "liveaopsbench": "LiveAoPSBench"}
BLURB = {"tau2_bench": "Customer-service agent tasks (airline, retail, telecom)",
         "swebench_live": "Recent GitHub issues",
         "multi_swebench": "GitHub issues across 7 programming languages",
         "matharena": "Competition math problems",
         "researchcodebench": "Implementing code from recent ML research papers",
         "real_webagents": "Tasks on cloned real websites"}

# Frozen 2PL EMA ensemble on the matched five-draw replay (LOBO table in the local hill-climb notes,
# experiments/cavia_hillclimb/TTA_SIMULATION.md, which is not in Git).
FROZEN_2PL = {"matharena": .2427, "multi_swebench": .2425, "real_webagents": .2274, "researchcodebench": .2490,
              "swe_rebench": .3066, "liveaopsbench": .2229, "tau2_bench": .2958, "swebench_live": .3184}
FROZEN_2PL_ALL = .2572

def readable(benchmark, content):
    """Short card text: the task request for τ²-bench JSON, otherwise the opening of the prompt."""
    text = str(content)
    if benchmark == "tau2_bench":
        info = json.loads(text)["task"]["user_scenario"]["instructions"]
        text = f"[{info['domain']}] {info['reason_for_call']}"
    text = re.sub(r"^placeholder\s+", "", text)
    text = re.sub(r"Put your final answer within \\boxed\{\}\.\s*(The answer is an integer between 0 and 999 inclusive\.)?",
                  "", text)
    return " ".join(text.split())[:320]


pairs = json.loads((OUT / "demo_data_all.json").read_text())
observations = pd.read_parquet(ROOT / ".local-data/expanded_20261114_v1/observations.parquet",
                               columns=["benchmark_id", "item_id", "content"]).drop_duplicates("item_id")
full_text = dict(zip(observations.item_id, zip(observations.benchmark_id, observations.content)))
table = pd.DataFrame([dict(benchmark=p["benchmark"], subject=p["subject_id"], gain=p["alc2"] - p["alc4"],
                           single=all(len(e["outcomes"]) == 1 for e in p["eval"]), n_eval=len(p["eval"]))
                      for p in pairs])
eligible = table[table.single & (table.n_eval <= MAX_SQUARES)]


def by_model(bench, model, harness="", n_eval=None):
    """The one eligible pair on this benchmark for this model (and harness and task count, when given)."""
    ids = [p["subject_id"] for p in pairs if p["benchmark"] == bench and p["model"] == model
           and str(p["harness"]).startswith(harness) and n_eval in (None, len(p["eval"]))
           and p["subject_id"] in set(eligible[eligible.benchmark == bench].subject)]
    assert len(ids) == 1, (bench, model, ids)
    return ids[0]


def biggest_move(pair, truth):
    """The task of this truth value whose 4PL prediction moves furthest toward it, 0 to last label."""
    sign = 1 if truth else -1
    return max((e for e in pair["eval"] if e["outcomes"][0] == truth),
               key=lambda e: sign * (e["p4"][-1] - e["p4"][0]))


SPECS = [  # (benchmark, subject id, role, chip label)
    ("swebench_live", by_model("swebench_live", "Anthropic Claude Sonnet 4.5", "Sapient Slingshot", 133), "drop",
     "SWE-bench-Live"),
    ("tau2_bench", by_model("tau2_bench", "NVIDIA Nemotron Orchestrator 8B"), "rise", "τ²-bench"),
    ("real_webagents", by_model("real_webagents", "Google Gemma 3 27B"), "drop", "WebAgents"),
]

examples = []
for bench, subject, role, chip in SPECS:
    rows = table[table.benchmark == bench]
    pair = next(p for p in pairs if p["benchmark"] == bench and p["subject_id"] == subject)
    pair = {k: v for k, v in pair.items() if k not in ("fold",)}
    pair.update(name=NAMES[bench], chip=chip, role=role, blurb=BLURB[bench], benchmark_pairs=len(rows),
                median_gain=float(rows.gain.median()))
    if role == "typical":
        pair["pick"] = "Median pair for this benchmark."
    else:
        move = biggest_move(pair, 1 if role == "rise" else 0)
        p0, p1 = round(move["p4"][0] * 100), round(move["p4"][-1] * 100)
        pair["pick"] = f"Chosen for a large move on one task: {p0}% to {p1}%."
    for entry in pair["acquired"] + pair["eval"]:
        entry["text"] = readable(*full_text[entry["id"]])
    for key in ("provider", "harness", "reasoning_effort", "release_date"):
        if not isinstance(pair[key], str):
            pair[key] = ""
    examples.append(pair)
    assert all(len(e["outcomes"]) == 1 for e in pair["eval"])
    print(f"{chip}: {pair['model']} ({pair['harness']}) eval={pair['n_eval']} "
          f"passed {sum(e['outcomes'][0] for e in pair['eval'])}; "
          f"ALC 2PL {pair['alc2']:.4f} -> 4PL {pair['alc4']:.4f}; "
          f"brier2 {pair['brier2']:.3f} brier4 {[round(pair['brier4'][k], 3) for k in (0, 1, 3, 7, 15, 31)]}; "
          f"labels passed {sum(a['label'] for a in pair['acquired'])}/31")
    print("   ", pair["pick"])

replay = pd.read_csv(ROOT / "results/expanded/cavia_4pl_recreate_v1/replay.csv").query("fold != 'item_holdout'")
budgets = [0, 1, 3, 7, 15, 31]
curve4 = [float(replay[f"brier_{n}"].mean()) for n in budgets]
per_bench = (replay.groupby("benchmark").agg(alc4=("alc", "mean"), pairs=("subject", "nunique")).reset_index())
aggregate = dict(
    budgets=budgets, curve4=curve4, alc4=float(replay.alc.mean()), alc2=FROZEN_2PL_ALL, pairs=int(len(replay) / 5),
    benchmarks=[dict(benchmark=r.benchmark, name=NAMES[r.benchmark], pairs=int(r.pairs), alc4=float(r.alc4),
                     alc2=FROZEN_2PL[r.benchmark]) for r in per_bench.itertuples()],
)
print(json.dumps(aggregate, indent=1))
for pair in examples:
    pair["brier4"] = [round(v, 5) for v in pair["brier4"]]
    for entry in pair["eval"]:
        entry["p2"] = round(entry["p2"], 4)
        entry["p4"] = [round(v, 4) for v in entry["p4"]]
payload = json.dumps(dict(examples=examples, aggregate=aggregate), ensure_ascii=False)
(OUT / "demo_data.json").write_text(payload + "\n")
(OUT / "demo_data.js").write_text("window.DEMO = " + payload + ";\n")  # lets the page work from file://
