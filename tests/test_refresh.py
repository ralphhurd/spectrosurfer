"""mrsi-refresh: rebuild regional tables from the fits on disk, gate as flags only."""

import pandas as pd
import pytest

from mrsi_pipeline.refresh import main, refresh_scan


def _tab(fwhm, snr):
    return (" LCModel (Version 6.3-1N)\n title\n\n"
            "$$CONC 4 lines\n"
            "    Conc.  %SD /Cre+PC  Metabolite\n"
            " 1.00E+01   4%   1.500 NAA\n"
            " 6.00E+00   9%   0.900 Glu\n"
            " 1.00E+00  30%   0.150 Lac\n"
            "$$MISC  1 lines\n"
            f"  FWHM = {fwhm} ppm    S/N =  {snr}\n")


def _scan(tmp_path, blanked=True):
    """A cortical scan: acc fails the gate (and was blanked), wm75 passes."""
    regions = tmp_path / "t_8_regions"
    regions.mkdir()
    (regions / "t_8_acc.tab").write_text(_tab(0.060, 19))
    (regions / "t_8_wm75.tab").write_text(_tab(0.030, 40))
    rows = []
    for region, fwhm, snr, ok in (("acc", 0.06, 19.0, False), ("wm75", 0.03, 40.0, True)):
        for m, ratio, sd in (("NAA", 1.5, 4.0), ("Glu", 0.9, 9.0)):
            gone = blanked and not ok
            rows.append({"structure": region, "metabolite": m,
                         "ratio_af": float("nan") if gone else ratio,
                         "crlb_af": float("nan") if gone else sd,
                         "fwhm_af": fwhm, "snr_af": snr, "n_voxels": 12,
                         "effective_voxels": 7.5, "gm_frac": 0.6, "wm_frac": 0.3,
                         "csf_frac": 0.1, "quality_class": "cortical",
                         "quality_pass": ok,
                         "quality_note": "" if ok else "FWHM 0.060 >= 0.048; S/N 19 < 25"})
    pd.DataFrame(rows).to_csv(tmp_path / "t_8_regional_results.csv", index=False)


def test_blanked_values_come_back_as_flags(tmp_path):
    _scan(tmp_path)
    r = refresh_scan(tmp_path, "t_8")
    core = pd.read_csv(tmp_path / "t_8_regional_results.csv")
    acc = core[core.structure == "acc"].set_index("metabolite")
    assert acc.loc["NAA", "ratio_af"] == pytest.approx(1.5)      # restored
    assert not acc["quality_pass"].any()                         # still flagged
    assert list(core.metabolite.unique()) == ["NAA", "Glu"]      # core set unchanged
    assert r["flagged_rows"] == 2 and r["missing_tab"] == []


def test_all_table_carries_every_metabolite_and_tissue(tmp_path):
    _scan(tmp_path)
    refresh_scan(tmp_path, "t_8")
    allm = pd.read_csv(tmp_path / "t_8_regional_results_all.csv")
    assert set(allm.metabolite) == {"NAA", "Glu", "Lac"}
    assert (allm.gm_frac == 0.6).all() and "quality_pass" in allm.columns
    core = pd.read_csv(tmp_path / "t_8_regional_results.csv")
    merged = core.merge(allm, on=["structure", "metabolite"], suffixes=("", "_all"))
    assert (merged.ratio_af == merged.ratio_af_all).all()


def test_passing_rows_are_unchanged(tmp_path):
    _scan(tmp_path, blanked=False)
    before = pd.read_csv(tmp_path / "t_8_regional_results.csv")
    refresh_scan(tmp_path, "t_8")
    after = pd.read_csv(tmp_path / "t_8_regional_results.csv")[before.columns]
    pd.testing.assert_frame_equal(before[before.quality_pass], after[after.quality_pass])


def test_a_region_without_its_tab_keeps_its_rows(tmp_path):
    _scan(tmp_path)
    (tmp_path / "t_8_regions" / "t_8_acc.tab").unlink()
    r = refresh_scan(tmp_path, "t_8")
    assert r["missing_tab"] == ["acc"]
    core = pd.read_csv(tmp_path / "t_8_regional_results.csv")
    assert set(core.structure) == {"acc", "wm75"}


def test_cli_refreshes_every_scan(tmp_path, capsys):
    _scan(tmp_path)
    assert main(["--output-root", str(tmp_path)]) == 0
    assert "t_8: 2 regions, 3 metabolites" in capsys.readouterr().out


def test_a_core_sum_added_later_enters_the_core_table(tmp_path):
    """Gly+MYO joined the Core set after older scans were fitted; once their fits
    carry it, the refreshed core table gains it after MYO, as a fresh fit has it."""
    regions = tmp_path / "t_4_regions"
    regions.mkdir()
    tab = (" LCModel (Version 6.3-1N)\n title\n\n$$CONC 4 lines\n"
           "    Conc.  %SD /Cre+PC  Metabolite\n"
           " 1.00E+01   4%   1.500 NAA\n 5.00E+00   5%   0.700 MYO\n"
           " 6.00E+00   4%   0.840 Gly+MYO\n"
           "$$MISC  1 lines\n  FWHM = 0.05 ppm    S/N =  20\n")
    (regions / "t_4_put.tab").write_text(tab)
    pd.DataFrame([{"structure": "put", "metabolite": m, "ratio_af": r, "crlb_af": 4.0,
                   "fwhm_af": 0.05, "snr_af": 20.0, "n_voxels": 10, "effective_voxels": 6.0,
                   "gm_frac": 0.8, "wm_frac": 0.2, "csf_frac": 0.0,
                   "quality_class": "subcortical", "quality_pass": True, "quality_note": ""}
                  for m, r in (("NAA", 1.5), ("MYO", 0.7))]
                 ).to_csv(tmp_path / "t_4_regional_results.csv", index=False)
    refresh_scan(tmp_path, "t_4")
    core = pd.read_csv(tmp_path / "t_4_regional_results.csv")
    assert list(core.metabolite) == ["NAA", "MYO", "Gly+MYO"]
    assert core.set_index("metabolite").loc["Gly+MYO", "ratio_af"] == pytest.approx(0.84)
