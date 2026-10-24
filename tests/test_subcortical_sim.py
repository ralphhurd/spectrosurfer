"""The subcortical simulated study (2026-10-23): a third tissue truth, its scoring,
and the anchor opt-in for simulated subcortical scans only."""

import json

import numpy as np
import pandas as pd
import pytest

from mrsi_pipeline.quant.anchor import anchor_scan, simulated
from mrsi_pipeline.synthetic.score import grey_truth, score_session
from mrsi_pipeline.synthetic.truth_model import TissueTruth, remix, remix_parts

TE = 30.0


def _truth(mM, comp):
    ppm = np.linspace(4.3, 0.1, 5)
    return TissueTruth(ppm, mM, np.full(5, comp))


def test_remix_parts_matches_remix_and_weights_three_tissues():
    gm, wm = _truth({"NAA": 10.0, "Cre": 8.0}, 1.0), _truth({"NAA": 8.0, "Cre": 6.0}, 3.0)
    sub = _truth({"NAA": 6.0, "Cre": 9.0, "Gly": 2.0}, 2.0)
    two, ref = remix_parts([(gm, 0.3), (wm, 0.7)]), remix(gm, wm, 0.3)
    assert two.mM == pytest.approx(ref.mM)
    np.testing.assert_allclose(two.composite, ref.composite)
    three = remix_parts([(gm, 1.0), (sub, 2.0), (wm, 1.0)])          # weights normalised
    assert three.mM["NAA"] == pytest.approx((10 + 12 + 8) / 4)
    assert three.mM["Gly"] == pytest.approx(1.0)
    np.testing.assert_allclose(three.composite, (1 + 4 + 3) / 4)


def test_subcortical_rois_score_against_the_subcortical_truth():
    man = {"session": "s", "gm_mM": {"NAA": 10.0, "Cre": 8.0, "PCr": 0.0},
           "wm_mM": {"NAA": 8.0, "Cre": 6.0, "PCr": 0.0},
           "sub_mM": {"NAA": 6.0, "Cre": 9.0, "PCr": 0.0}}
    assert grey_truth(man, "put") is man["sub_mM"]
    assert grey_truth(man, "acc") is man["gm_mM"]
    assert grey_truth({k: v for k, v in man.items() if k != "sub_mM"}, "put") is man["gm_mM"]
    rows = [{"structure": roi, "metabolite": "NAA", "gm_frac": 1.0, "wm_frac": 0.0,
             "ratio_af": 0.0, "crlb_af": 5, "snr_af": 20, "fwhm_af": 0.04} for roi in ("put", "ins")]
    got = {r["roi"]: r["truth_ratio"] for r in score_session(man, rows)}
    assert got == pytest.approx({"put": 6 / 9, "ins": 10 / 8})


def test_simulated_reads_the_word_sim_only():
    assert simulated("MRSI L Subcort sLASER 30 CHESS sim fwhm0.04 snr1.00")
    assert simulated("SV L BG sLASER 30 CHESS sim")
    for desc in ("SV L BG sLASER 30 CHESS", "SV_rACC_sLASER_30", "simulation_like", ""):
        assert not simulated(desc)


def _study(tmp_path, *, sim_voxel: bool, sim_mrsi: bool):
    vox = [("svs12", "SV L BG sLASER 30 CHESS" + (" sim" if sim_voxel else ""), "subcortical"),
           ("svs15", "SV ACC sLASER 30", "cortical")]
    pd.DataFrame([{"structure": s, "metabolite": "Cre+PCr", "ratio_af": 1.0, "conc_af": 9.0,
                   "conc_mM_af": 10.0, "quality_pass": True} for s, _d, _c in vox]
                 ).to_csv(tmp_path / "t_svs_results.csv", index=False)
    for s, d, _c in vox:
        put = 0.30 if "BG" in d else 0.0
        (tmp_path / f"t_{s}_composition.csv").write_text(
            f"region,fraction\ngm,0.6\nwm,0.4\ncsf,0.0\nsubcort,0.6\nput,{put}\n")
    pd.DataFrame([{"structure": s, "series_desc": d, "te_ms": TE, "acquisition_class": c}
                  for s, d, c in vox]).to_csv(tmp_path / "t_svs_voxels.csv", index=False)
    rows = [{"structure": r, "metabolite": m, "ratio_af": v, "gm_frac": 0.85, "wm_frac": 0.15,
             "csf_frac": 0.0, "quality_class": "subcortical", "quality_pass": True}
            for r in ("put", "wm75") for m, v in (("NAA", 0.9), ("Cre+PCr", 1.0))]
    pd.DataFrame(rows).to_csv(tmp_path / "t_8_regional_results.csv", index=False)
    pd.DataFrame(rows).to_csv(tmp_path / "t_8_regional_results_all.csv", index=False)
    desc = "MRSI L Subcort sLASER 30 CHESS" + (" sim fwhm0.04 snr1.00" if sim_mrsi else "")
    (tmp_path / "t_8_recon_manifest.json").write_text(json.dumps(
        {"acquisition": {"te_ms": TE}, "quality_gate": {"series_desc": desc}}))


def test_in_vivo_subcortical_scans_stay_unanchored(tmp_path):
    _study(tmp_path, sim_voxel=False, sim_mrsi=False)
    note = anchor_scan(tmp_path, "t_8")
    assert "cortical only" in note
    assert pd.read_csv(tmp_path / "t_8_regional_results.csv")["conc_mM_est"].isna().all()


def test_a_simulated_subcortical_scan_is_anchored_from_its_simulated_voxel(tmp_path):
    _study(tmp_path, sim_voxel=True, sim_mrsi=True)
    note = anchor_scan(tmp_path, "t_8")
    assert "svs12" in note
    t = pd.read_csv(tmp_path / "t_8_regional_results.csv").set_index(["structure", "metabolite"])
    assert "svs12" in t.loc[("put", "NAA"), "anchor"]
    # voxel tCr 10 mM at gm' 0.6 -> WM-equivalent 10 / 1.18; to put's 0.85 -> x 1.255
    assert t.loc[("put", "NAA"), "anchor_tCr_mM"] == pytest.approx(10 / 1.18 * 1.255, rel=1e-3)


def test_a_simulated_scan_ignores_an_in_vivo_subcortical_voxel(tmp_path):
    _study(tmp_path, sim_voxel=False, sim_mrsi=True)
    anchor_scan(tmp_path, "t_8")
    assert pd.read_csv(tmp_path / "t_8_regional_results.csv")["conc_mM_est"].isna().all()
