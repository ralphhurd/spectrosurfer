"""SVS tCr anchor -> conc_mM_est on cortical MRSI regional tables."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from mrsi_pipeline.quant.anchor import anchor_scan, anchor_study, study_of
from mrsi_pipeline.quant.relaxation import metabolite_factor_or_assumed

TE = 30.0


def _svs(tmp_path, acc_pass=True, te=TE):
    # tCr_af: ACC 8.0, PCC 10.0, DLPFC 12.0 (fails), L Thalamus 20.0 (subcortical)
    voxels = [("svs3", "SV ACC sLASER 30", "cortical", 8.0, acc_pass),
              ("svs4", "SV PCC sLASER 30", "cortical", 10.0, True),
              ("svs5", "SV R DLPFC sLASER 30", "cortical", 12.0, False),
              ("svs6", "SV L Thalamus sLASER 30", "subcortical", 20.0, True)]
    rows = [{"structure": s, "metabolite": "Cre+PCr", "ratio_af": 1.0, "conc_af": af,
             "conc_mM_af": round(af * 1.2, 2), "quality_pass": ok}
            for s, _d, _c, af, ok in voxels]
    pd.DataFrame(rows).to_csv(tmp_path / "t_svs_results.csv", index=False)
    for s, d, _c, _af, _ok in voxels:     # the ACC box is 35 % acc; the others ~0
        acc = 0.35 if "ACC" in d else 0.01
        (tmp_path / f"t_{s}_composition.csv").write_text(
            f"region,fraction\ngm,0.5\nwm,0.4\ncsf,0.1\nacc,{acc}\n\nbox_mm,15x20x15\n")
    pd.DataFrame([{"structure": s, "series_desc": d, "te_ms": te, "acquisition_class": c}
                  for s, d, c, _af, _ok in voxels]).to_csv(tmp_path / "t_svs_voxels.csv",
                                                           index=False)


def _mrsi(tmp_path, cls="cortical", scan="t_8", te=TE):
    rows = []
    for region in ("acc", "pcc"):
        for m, r in (("NAA", 1.5), ("NAAG", 0.2), ("NAA+NAAG", 1.7), ("Tau", 0.1),
                     ("MM09", 0.5), ("Cre+PCr", 1.0)):
            rows.append({"structure": region, "metabolite": m, "ratio_af": r,
                         "gm_frac": 0.5, "wm_frac": 0.4, "csf_frac": 0.1,
                         "quality_class": cls, "quality_pass": region == "acc"})
    frame = pd.DataFrame(rows)
    frame.to_csv(tmp_path / f"{scan}_regional_results_all.csv", index=False)
    frame[frame.metabolite.isin(["NAA+NAAG", "Cre+PCr"])].to_csv(
        tmp_path / f"{scan}_regional_results.csv", index=False)
    (tmp_path / f"{scan}_recon_manifest.json").write_text(
        json.dumps({"acquisition": {"te_ms": te}}))


def _get(path, region, metab):
    f = pd.read_csv(path).set_index(["structure", "metabolite"])
    return f.loc[(region, metab)]


def test_acc_uses_its_matched_voxel_and_others_the_cortical_mean(tmp_path):
    _svs(tmp_path)
    _mrsi(tmp_path)
    note = anchor_scan(tmp_path, "t_8")
    assert "acc <- svs3" in note and "session mean of 2 cortical SVS" in note
    all_path = tmp_path / "t_8_regional_results_all.csv"
    f_naa = metabolite_factor_or_assumed("NAA", TE)[0]
    acc = _get(all_path, "acc", "NAA")
    assert acc.conc_mM_est == pytest.approx(round(1.5 * 8.0 / f_naa, 2))
    assert acc.anchor.startswith("svs3 SV ACC") and acc.anchor_tCr_mM == 9.6
    # PCC: mean of the passing cortical voxels (ACC 8, PCC 10); not the failing
    # DLPFC, not the subcortical thalamus.
    pcc = _get(all_path, "pcc", "NAA")
    assert pcc.conc_mM_est == pytest.approx(round(1.5 * 9.0 / f_naa, 2))
    assert pcc.anchor == "session mean of 2 cortical SVS (GM/WM 1.3)"


def test_sums_are_parts_assumed_t2_is_marked_and_mm_is_blank(tmp_path):
    _svs(tmp_path)
    _mrsi(tmp_path)
    anchor_scan(tmp_path, "t_8")
    all_path = tmp_path / "t_8_regional_results_all.csv"
    parts = _get(all_path, "acc", "NAA").conc_mM_est + _get(all_path, "acc", "NAAG").conc_mM_est
    total = _get(all_path, "acc", "NAA+NAAG")
    assert total.conc_mM_est == pytest.approx(parts, abs=0.011)
    assert total.conc_mM_source == "sum"
    assert _get(all_path, "acc", "Tau").conc_mM_source == "assumed T2"
    assert math.isnan(_get(all_path, "acc", "MM09").conc_mM_est)
    # The Core table gets the same numbers, sums included, though it lacks the parts.
    core = _get(tmp_path / "t_8_regional_results.csv", "acc", "NAA+NAAG")
    assert core.conc_mM_est == total.conc_mM_est


def test_the_matched_voxel_is_found_by_composition_not_name(tmp_path):
    _svs(tmp_path)
    _mrsi(tmp_path)
    (tmp_path / "t_svs3_composition.csv").write_text(
        "region,fraction\ngm,0.5\nwm,0.4\nacc,0.10\n")
    (tmp_path / "t_svs4_composition.csv").write_text(
        "region,fraction\ngm,0.5\nwm,0.4\nacc,0.30\n")
    note = anchor_scan(tmp_path, "t_8")
    assert "acc <- svs4 SV PCC sLASER 30 (30% acc, matched; GM/WM 1.3)" in note


def test_tcr_is_carried_to_the_region_tissue_mix(tmp_path):
    """GM/WM 1.3: a pure-GM region gets 1.3x the tCr of a pure-WM one."""
    from mrsi_pipeline.quant.anchor import GM_WM_TCR_RATIO, tissue_factor
    _svs(tmp_path)
    _mrsi(tmp_path)
    path = tmp_path / "t_8_regional_results_all.csv"
    f = pd.read_csv(path)
    f.loc[f.structure == "pcc", ["gm_frac", "wm_frac"]] = [0.9, 0.0]   # pure GM
    f.to_csv(path, index=False)
    anchor_scan(tmp_path, "t_8")
    pcc = _get(path, "pcc", "NAA")
    voxel = tissue_factor(0.5, 0.4)                      # the SVS voxels' mix
    # session mean tCr_mM (ACC 9.6, PCC 12.0) carried from the voxels' mix to pure GM
    assert pcc.anchor_tCr_mM == pytest.approx(10.8 * GM_WM_TCR_RATIO / voxel, abs=0.01)
    assert "GM/WM 1.3" in pcc.anchor
    assert tissue_factor(0.0, 0.8) == 1.0 and tissue_factor(0.6, 0.0) == pytest.approx(1.3)


def test_a_region_without_tissue_fractions_gets_no_estimate(tmp_path):
    _svs(tmp_path)
    _mrsi(tmp_path)
    path = tmp_path / "t_8_regional_results_all.csv"
    pd.read_csv(path).drop(columns=["gm_frac", "wm_frac"]).to_csv(path, index=False)
    anchor_scan(tmp_path, "t_8")
    assert pd.read_csv(path).conc_mM_est.isna().all()


def test_no_acc_voxel_falls_back_to_the_mean(tmp_path):
    _svs(tmp_path, acc_pass=False)
    _mrsi(tmp_path)
    anchor_scan(tmp_path, "t_8")
    acc = _get(tmp_path / "t_8_regional_results_all.csv", "acc", "NAA")
    assert acc.anchor == "session mean of 1 cortical SVS (GM/WM 1.3)"


@pytest.mark.parametrize("kw, why", [({"cls": "subcortical"}, "cortical only"),
                                     ({"te": 144.0}, "at this TE")])
def test_subcortical_or_te_mismatch_stays_blank(tmp_path, kw, why):
    _svs(tmp_path)
    _mrsi(tmp_path, **kw)
    assert why in anchor_scan(tmp_path, "t_8")
    f = pd.read_csv(tmp_path / "t_8_regional_results_all.csv")
    assert f.conc_mM_est.isna().all()


def test_idempotent_and_anchor_study_finds_the_scans(tmp_path):
    _svs(tmp_path)
    _mrsi(tmp_path)
    anchor_study(tmp_path, "t")
    once = pd.read_csv(tmp_path / "t_8_regional_results_all.csv")
    notes = anchor_study(tmp_path, "t")
    pd.testing.assert_frame_equal(once, pd.read_csv(tmp_path / "t_8_regional_results_all.csv"))
    assert len(notes) == 1 and study_of("testcsi25_14") == "testcsi25"


def test_study_names_with_repeats_and_single_scans(tmp_path):
    (tmp_path / "troy_9_14_26_svs_results.csv").write_text("")
    assert study_of("troy_9_14_26_4_1", tmp_path) == "troy_9_14_26"
    assert study_of("troy_9_14_26", tmp_path) == "troy_9_14_26"
    _svs(tmp_path)
    _mrsi(tmp_path, scan="t")            # a study with one MRSI, named by the study
    _mrsi(tmp_path, scan="t_3_1")        # a repeat acquisition
    notes = anchor_study(tmp_path, "t")
    assert len(notes) == 2 and all("conc_mM_est from" in n for n in notes)


CONTROL = """ $LCMODL
 TITLE='t_8 acc n=32'
 FILBAS='/elsewhere/basis.basis'
 FILRAW='/other/machine/t_8_acc.RAW'
 FILPS='/other/machine/t_8_acc.PS'
 FILTAB='/other/machine/t_8_acc.tab'
 LTABLE=7
 $END
"""


def test_edit_control_sets_fcalib_notes_title_and_repoints_files(tmp_path):
    from mrsi_pipeline.quant.anchor import FCALIB_TITLE_NOTE, edit_control
    txt = edit_control(CONTROL, 0.72, tmp_path, "t_8_acc", basis=tmp_path / "b.basis")
    assert " FCALIB= 0.72\n $END" in txt
    assert FCALIB_TITLE_NOTE in txt
    assert f"FILRAW='{tmp_path / 't_8_acc.RAW'}'" in txt and "/other/machine" not in txt
    assert f"FILBAS='{tmp_path / 'b.basis'}'" in txt
    back = edit_control(txt, 1.0, tmp_path, "t_8_acc")
    assert "FCALIB" not in back and FCALIB_TITLE_NOTE not in back


def test_recalibration_targets_the_raw_amplitude_and_is_idempotent(tmp_path, monkeypatch):
    """FCALIB = target / (tab Conc / FCALIB already applied); a second call does nothing."""
    import mrsi_pipeline.quant.anchor as A
    reg = tmp_path / "t_8_regions"
    reg.mkdir()
    (reg / "t_8_acc.RAW").write_text("")
    (reg / "t_8_acc.CONTROL").write_text(CONTROL)
    raw_tcr = 12.0

    def tab_text(fcalib):
        return (" LCModel (Version 6.3-1N)\n title\n\n$$CONC 2 lines\n"
                "    Conc.  %SD /Cre+PC  Metabolite\n"
                f" {raw_tcr * fcalib:.4E}   2%   1.000 Cre+PCr\n"
                "$$MISC  1 lines\n  FWHM = 0.030 ppm    S/N =  40\n")

    (reg / "t_8_acc.tab").write_text(tab_text(1.0))
    runs = []

    def fake_run(text, binary):
        f = A._control_fcalib(text)
        runs.append(f)
        (reg / "t_8_acc.tab").write_text(tab_text(f))

    binary = tmp_path / "LCModel"
    binary.write_text("")
    monkeypatch.setattr(A, "_run_lcmodel", fake_run)
    assert A.recalibrate_region_pdfs(tmp_path, "t_8", {"acc": 9.0}, binary=binary) == ["acc"]
    assert runs == [pytest.approx(0.75)]
    assert A.recalibrate_region_pdfs(tmp_path, "t_8", {"acc": 9.0}, binary=binary) == []
    # no anchor any more -> back to arbitrary units
    assert A.recalibrate_region_pdfs(tmp_path, "t_8", {"acc": None}, binary=binary) == ["acc"]
    assert "FCALIB" not in (reg / "t_8_acc.CONTROL").read_text()


def test_no_mm_gaba_fit_is_recalibrated_with_the_default_fit(tmp_path, monkeypatch):
    """--gaba-fit nomm: the region's _nomm control gets FCALIB for the same target
    (from ITS OWN raw tCr), keeps fitting the region's RAW, and writes its own
    outputs -- so both PDFs read the same estimated-mM scale."""
    import re as _re

    import mrsi_pipeline.quant.anchor as A
    reg = tmp_path / "t_8_regions"
    reg.mkdir()
    (reg / "t_8_acc.RAW").write_text("")
    (reg / "t_8_acc.CONTROL").write_text(CONTROL)
    nomm = CONTROL.replace("t_8_acc.PS", "t_8_acc_nomm.PS").replace("t_8_acc.tab", "t_8_acc_nomm.tab")
    (reg / "t_8_acc_nomm.CONTROL").write_text(nomm)
    raw = {"t_8_acc.tab": 12.0, "t_8_acc_nomm.tab": 15.0}

    def tab_text(raw_tcr, fcalib):
        return (" LCModel (Version 6.3-1N)\n title\n\n$$CONC 2 lines\n"
                "    Conc.  %SD /Cre+PC  Metabolite\n"
                f" {raw_tcr * fcalib:.4E}   2%   1.000 Cre+PCr\n"
                "$$MISC  1 lines\n  FWHM = 0.030 ppm    S/N =  40\n")

    for name, r in raw.items():
        (reg / name).write_text(tab_text(r, 1.0))
    runs = {}

    def fake_run(text, binary):
        tab = Path(_re.search(r"FILTAB='([^']+)'", text).group(1))
        runs[tab.name] = (A._control_fcalib(text), _re.search(r"FILRAW='([^']+)'", text).group(1))
        tab.write_text(tab_text(raw[tab.name], runs[tab.name][0]))

    binary = tmp_path / "LCModel"
    binary.write_text("")
    monkeypatch.setattr(A, "_run_lcmodel", fake_run)
    assert A.recalibrate_region_pdfs(tmp_path, "t_8", {"acc": 9.0}, binary=binary) == ["acc"]
    assert runs["t_8_acc.tab"][0] == pytest.approx(0.75)
    assert runs["t_8_acc_nomm.tab"][0] == pytest.approx(0.6)
    assert runs["t_8_acc_nomm.tab"][1] == str(reg / "t_8_acc.RAW")
    assert "FCALIB" in (reg / "t_8_acc_nomm.CONTROL").read_text()


def test_a_stored_reference_follows_re_anchoring(tmp_path):
    """quant/reference: once set, anchor_scan re-applies it, so delta_mM tracks
    conc_mM_est when a scan is re-anchored."""
    from mrsi_pipeline.quant import reference as R
    _svs(tmp_path)
    _mrsi(tmp_path)
    anchor_scan(tmp_path, "t_8")
    est = pd.read_csv(tmp_path / "t_8_regional_results_all.csv")
    pd.DataFrame({"structure": est["structure"], "metabolite": est["metabolite"],
                  "mM": est["conc_mM_est"] - 0.5}).to_csv(tmp_path / "ref.csv", index=False)
    R.apply_reference(tmp_path, "t_8", {"kind": "table", "path": str(tmp_path / "ref.csv")})
    # Anchoring again rewrites the tables; the comparison must survive.
    anchor_scan(tmp_path, "t_8")
    out = pd.read_csv(tmp_path / "t_8_regional_results_all.csv")
    rows = out[out["conc_mM_est"].notna()]
    assert len(rows) and (rows["delta_mM"].round(2) == 0.5).all()
