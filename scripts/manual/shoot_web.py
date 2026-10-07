"""Browser screenshots for the manual: testcsi35 (V4) on the permitted-only roots.

Needs mrsi-web serving those roots on port 8902 (see README.md).
"""

from playwright.sync_api import sync_playwright

from _common import SHOTS, SHOWN_DATA, SHOWN_OUT

BASE = "http://127.0.0.1:8902"
OUT = SHOTS
OUT.mkdir(parents=True, exist_ok=True)

# The demo trees live in a scratch folder; show readers the default locations.
ROOTS_JS = f"""
for (const c of document.querySelectorAll('p.roots code')) {{
  c.textContent = c.textContent.endsWith('/data') ? '{SHOWN_DATA}' : '{SHOWN_OUT}';
}}
"""

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=2)

    def go(path):
        page.goto(BASE + path)
        page.wait_for_load_state("networkidle")
        page.evaluate(ROOTS_JS)

    def shot(name, clip_h=None, full=False):
        kw = {"full_page": True}
        if clip_h:
            kw["clip"] = {"x": 0, "y": 0, "width": 1280, "height": clip_h}
        page.screenshot(path=OUT / f"{name}.png", **kw)
        print(name)

    go("/"); shot("web_index", full=True)

    go("/study/testcsi35")
    shot("web_study_top", 560)
    sections = page.locator("main section, body section")
    for i, name in enumerate(("web_study_compute", "web_study_mrsi", "web_study_svs",
                              "web_study_figures")):
        el = sections.nth(i)
        el.scroll_into_view_if_needed()
        el.screenshot(path=OUT / f"{name}.png")
        print(name)

    go("/regional/testcsi35_8?back=testcsi35"); shot("web_regional_core", 900)
    go("/regional/testcsi35_8?back=testcsi35&set=alt&alt=GABA,%20GSH,%20Lac"); shot("web_regional_alt", 700)
    go("/regional/testcsi35_8?back=testcsi35&set=all"); shot("web_regional_all", 760)
    go("/results/testcsi35_8"); shot("web_results_subvoxel", 700)
    go("/svs/testcsi35"); shot("web_svs_results", 760)
    go("/table?path=testcsi35_svs15_composition.csv&back=testcsi35"); shot("web_composition", 640)
    browser.close()
