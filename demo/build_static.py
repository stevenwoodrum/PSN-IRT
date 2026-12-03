"""Build the single-file demo page at the repository root (index.html) for GitHub Pages.

Inlines demo_data.js into demo/index.html, so the page needs no server or build step and also
opens from disk. Only the web fonts load from Google Fonts (system fonts otherwise).
Run after select_demo.py:  python demo/build_static.py
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TAG = '<script src="demo_data.js"></script>'

page = (HERE / "index.html").read_text(encoding="utf-8")
data = (HERE / "demo_data.js").read_text(encoding="utf-8")
assert page.count(TAG) == 1, "demo/index.html must load demo_data.js exactly once"
assert "</script" not in data, "data would close the inline script early"

(REPO / "index.html").write_text(page.replace(TAG, f"<script>\n{data}</script>"), encoding="utf-8")
(REPO / ".nojekyll").write_text("")  # serve files as-is on GitHub Pages
print(f"wrote {REPO / 'index.html'} ({(REPO / 'index.html').stat().st_size / 1024:.0f} KB)")
