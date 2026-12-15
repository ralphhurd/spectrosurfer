"""Browser screenshots for the manual: testcsi35 (V4) on the permitted-only roots,
including the MRSinMRS builder and the workspaces (Common / Scratch, promotion).

Needs mrsi-web serving those roots, with the private root, on port 8902 (README.md),
and scratch_fit.py run first. The promotion page is only opened, never submitted.
"""

from playwright.sync_api import sync_playwright

from _common import SHOTS, SHOWN_DATA, SHOWN_OUT

import os
BASE = os.environ.get("MANUAL_WEB", "http://127.0.0.1:8902")
#: roi_example.py's output root, served separately (README.md step 3).
ROI_BASE = os.environ.get("MANUAL_WEB_ROI", "http://127.0.0.1:8903")
OUT = SHOTS
OUT.mkdir(parents=True, exist_ok=True)

# The demo trees live in a scratch folder; show readers the default locations
# (the desktop app's: GUI_output, and ~/Desktop/MRS_scratch for Scratch/Private).
SHOWN_PRIVATE = "~/Desktop/MRS_scratch"
ROOTS_JS = f"""
for (const c of document.querySelectorAll('p.roots code, code')) {{
  const t = c.textContent;
  const m = t.match(/\\/private\\/(scratch\\/GUI_output|private\\/GUI_output|MRS_data)(.*)$/);
  if (m) c.textContent = '{SHOWN_PRIVATE}/' + m[1] + m[2];
  else if (/manual_build\\/data$/.test(t)) c.textContent = '{SHOWN_DATA}';
  else if (/manual_build\\/out/.test(t)) c.textContent = t.replace(/^.*manual_build\\/out/, '{SHOWN_OUT}');
}}
"""

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=2)

    def go(path, ws="common"):
        page.goto(f"{BASE}/w/{ws}{path}")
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

    # The MRSinMRS builder (section 12), as testcsi35's saved choices leave it.
    go("/study/testcsi35/mrsinmrs")
    shot("web_mrsinmrs_top", 900)
    page.locator("th:has(.mi-svsvox)").first.screenshot(path=OUT / "web_mrsinmrs_svs.png")
    print("web_mrsinmrs_svs")
    fig4d = page.locator("tr.mi-figrow", has=page.locator('input.mi-fig[data-item="4d"]')).first
    fig4d.scroll_into_view_if_needed()
    fig4d.screenshot(path=OUT / "web_mrsinmrs_figures.png"); print("web_mrsinmrs_figures")
    box = page.evaluate("""() => {
      const h = [...document.querySelectorAll('section.mrsinmrs h2')].find(x => x.textContent.trim() === 'Extras');
      const end = document.querySelector('.mi-voxels') || document.getElementById('mi-methods');
      const a = h.getBoundingClientRect(), b = end.getBoundingClientRect();
      return {x: a.left - 8 + scrollX, y: a.top - 8 + scrollY, width: Math.max(a.width, b.width) + 16,
              height: b.bottom - a.top + 16};
    }""")
    page.screenshot(path=OUT / "web_mrsinmrs_extras.png", clip=box, full_page=True); print("web_mrsinmrs_extras")

    go("/regional/testcsi35_8?back=testcsi35"); shot("web_regional_core", 900)
    go("/regional/testcsi35_8?back=testcsi35&set=alt&alt=GABA,%20GSH,%20Lac"); shot("web_regional_alt", 700)
    go("/regional/testcsi35_8?back=testcsi35&set=all"); shot("web_regional_all", 760)
    go("/results/testcsi35_8"); shot("web_results_subvoxel", 700)
    go("/svs/testcsi35"); shot("web_svs_results", 760)
    go("/table?path=testcsi35_svs15_composition.csv&back=testcsi35"); shot("web_composition", 640)

    # The simulated study: Compute on its ground-truth labels, the Reference form,
    # and a regional table compared with the ideal sim truth.
    go("/study/sim_cortical")
    page.locator("section.compute").screenshot(path=OUT / "web_sim_compute.png"); print("web_sim_compute")
    fits = page.locator("section", has=page.locator("form.reference")).first
    fits.scroll_into_view_if_needed()
    fits.screenshot(path=OUT / "web_sim_reference.png"); print("web_sim_reference")
    # The table is wider than a page: keep the columns the comparison is read from.
    KEEP = ["structure", "metabolite", "ratio_af", "crlb_af", "conc_mM_est", "ref_mM",
            "delta_mM", "sd_mM", "exceeds_sd", "quality_pass"]
    go("/regional/sim_cortical_8?back=sim_cortical")
    page.evaluate("""keep => {
      const t = document.querySelector('table'); if (!t) return;
      const heads = [...t.querySelectorAll('thead th, tr:first-child th')].map(h => h.textContent.trim());
      const hide = heads.map((h, i) => keep.includes(h) ? -1 : i).filter(i => i >= 0);
      for (const row of t.querySelectorAll('tr'))
        hide.forEach(i => { const c = row.children[i]; if (c) c.style.display = 'none'; });
    }""", KEEP)
    shot("web_sim_regional_ref", 1000)

    # Workspaces (section 11.9): the header, testcsi35 in Scratch with its common fits,
    # the comparison with the agreed fit, and the promotion page (opened, not submitted).
    go("/study/testcsi35", "scratch")
    page.screenshot(path=OUT / "web_switcher.png",
                    clip={"x": 0, "y": 0, "width": 1280, "height": 64}); print("web_switcher")
    shot("web_scratch_study", 900)
    go("/regional/testcsi35_8?back=testcsi35", "scratch")
    page.evaluate("""keep => {
      const t = document.querySelector('table'); if (!t) return;
      const heads = [...t.querySelectorAll('thead th, tr:first-child th')].map(h => h.textContent.trim());
      const hide = heads.map((h, i) => keep.includes(h) ? -1 : i).filter(i => i >= 0);
      for (const row of t.querySelectorAll('tr'))
        hide.forEach(i => { const c = row.children[i]; if (c) c.style.display = 'none'; });
    }""", KEEP)
    shot("web_scratch_regional", 900)
    go("/study/testcsi35/promote", "scratch"); shot("web_promote", 560)

    # Manual ROIs (section 5.4): roi_example.py's root, served on its own port. The
    # regional table cut to the ROI rows and a few FastSurfer regions for context.
    page.goto(f"{ROI_BASE}/w/common/regional/testcsi35_8?back=testcsi35")
    page.wait_for_load_state("networkidle"); page.evaluate(ROOTS_JS)
    page.evaluate("""keep => {
      for (const t of document.querySelectorAll('table')) for (const row of t.querySelectorAll('tbody tr')) {
        const txt = row.textContent;
        if (!keep.some(k => txt.includes(k))) row.style.display = 'none';
      }
    }""", ["roi_lesion", "roi_edema", "acc", "wm75"])
    shot("web_regional_roi", 820)
    browser.close()
