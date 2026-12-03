"""Build the single-file demo page at the repository root (demo.html) for GitHub Pages.

Inlines demo_data.js and the VT Lumberjacks theme into demo/index.html. The generated page
opens from disk, with only the web fonts loading from Google Fonts (system fonts otherwise).
Run after select_demo.py:  python demo/build_static.py
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TAG = '<script src="demo_data.js"></script>'
PRESENTER_COMPARISON_START = "<!-- presenter comparison -->"
PRESENTER_COMPARISON_END = "<!-- end presenter comparison -->"
# Item-holdout results for the demo's frozen 2PL baseline and adapted 4PL.
# See reports/cavia_hillclimb/stage4ah_frozen_repro.md and CAVIA_4PL.md.
HOLDOUT_COMPARISON = """<div class="holdout">
      <h3>Item holdout</h3>
      <p class="muted small">New tasks on seen benchmarks. Brier ALC across 64 pairs, lower is better.</p>
      <dl class="scores">
        <div class="score"><dt>2PL (frozen)</dt><dd class="n">0.1231</dd></div>
        <div class="score c"><dt>4PL CAVIA</dt><dd class="n">0.1248</dd></div>
      </dl>
      <p class="muted small">2PL scores 0.0017 lower on this split.</p>
    </div>"""
LUMBERJACKS_THEME = """
/* The forest palette from the VT Lumberjacks Beamer deck. */
:root {
  color-scheme: light;
  --forest: #225533;
  --deep-forest: #163a23;
  --gold: #b08a54;
  --bg: #faf7ef;
  --ink: #2a2621;
  --muted: #695d4e;
  --rule: #dad2c3;
  --panel: #f1eada;
  --red: var(--forest);
  --slate: #8c6237;
  --lo: #f3eee2;
  --hi: var(--deep-forest);
}
header, body::before { background: var(--forest); }
header {
  border-bottom: 8px solid var(--deep-forest);
  border-image: repeating-linear-gradient(90deg,
    var(--deep-forest) 0 10px, #827446 10px 11px, #184126 11px 18px,
    #143921 18px 23px, #857a4a 23px 24px, #184126 24px 26px) 1;
}
.tab-red {
  flex: 0 0 26px;
  border-radius: 50%;
  background: radial-gradient(circle closest-side,
    var(--panel) 0 28%, #8c6237 30% 37%, #e9d8b9 39% 57%,
    var(--gold) 59% 73%, #dad2c3 75% 84%, #5f4024 86%);
}
.brand, nav a, nav a[aria-current=page] { color: var(--bg); }
nav a:hover, nav a[aria-current=page] { background: var(--deep-forest); }
nav a[aria-current=page] { box-shadow: inset 0 -2px var(--gold); }
nav a:focus-visible { outline-color: var(--bg); }
h1,h2,h3 { color: var(--forest); font-family: "Latin Modern Sans", Inter, system-ui, sans-serif; }
.model { background: var(--panel); border-radius: 8px; padding: 14px 18px 16px; }
.model svg text { stroke: var(--panel); }
.btn.primary { background: var(--forest); border-color: var(--forest); color: var(--bg); }
.inspect { --slate: #78512e; }
.holdout { align-self: start; padding: 18px; background: var(--panel); border-radius: 8px; }
.holdout h3 { margin-bottom: 6px; }
.holdout .scores { margin: 16px 0; }
.holdout .n { margin-inline: 0; font-size: clamp(26px, 3.4vw, 42px); }
.item-holdout-note { display: none; }
.caveats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media(max-width:700px) { .caveats { grid-template-columns: minmax(0, 1fr); } }
"""

page = (HERE / "index.html").read_text(encoding="utf-8")
data = (HERE / "demo_data.js").read_text(encoding="utf-8")
assert page.count(TAG) == 1, "demo/index.html must load demo_data.js exactly once"
assert "</script" not in data, "data would close the inline script early"

assert "</style>" in page, "demo/index.html must include its main stylesheet"
panel_start = page.index(PRESENTER_COMPARISON_START)
panel_end = page.index(PRESENTER_COMPARISON_END, panel_start) + len(PRESENTER_COMPARISON_END)
page = page[:panel_start] + HOLDOUT_COMPARISON + page[panel_end:]
page = page.replace("</style>", f"{LUMBERJACKS_THEME}</style>", 1)

(REPO / "demo.html").write_text(page.replace(TAG, f"<script>\n{data}</script>"), encoding="utf-8")
(REPO / ".nojekyll").write_text("")  # serve files as-is on GitHub Pages
print(f"wrote {REPO / 'demo.html'} ({(REPO / 'demo.html').stat().st_size / 1024:.0f} KB)")
