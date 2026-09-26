"""The fitted-spectrum quality gate (FWHM / S/N), per acquisition class.

Thresholds and their provenance live in ``io.config.QUALITY_PRESETS``; these
pin the classification (on every series description seen in the data), the
threshold choice, the blanking, and the CLI / GUI / config plumbing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mrsi_pipeline.analysis.gates import (
    acquisition_class, apply_spectrum_gate, quality_thresholds, spectrum_failures)
from mrsi_pipeline.io.config import QUALITY_PRESETS, Gates


@pytest.mark.parametrize("desc, expected", [
    ("MRSI Cortical sLASER 30 CHESS", "cortical"),
    ("Cortical_sLASER_30", "cortical"),
    ("MRSI R Subcort sLASER 30 CHESS", "subcortical"),
    ("L_Subcort_sLASER_30", "subcortical"),
    ("R_Subcort_sLASER_30_C13", "subcortical"),
    ("SV ACC sLASER 30", "cortical"),
    ("SV_rACC_sLASER_30", "cortical"),
    ("SV PCC sLASER 30", "cortical"),
    ("SV RIGHT DLPFC sLASER 30", "cortical"),
    ("SV R DLPFC 12x12x15PosteriorsLASER 30", "cortical"),
    ("sLASER 30 _R_DLPFC", "cortical"),
    ("SV L Thalamus sLASER 30", "subcortical"),
    ("SV R BG sLASER 30 CHESS", "subcortical"),
    ("SV L BG18cubed sLASER 30 CHESS", "subcortical"),
    ("SV L Insula sLASER 30", "subcortical"),
    ("SV R Hippo sLASER 30 CHESS", "subcortical"),
    ("MRSI R HC sLASER 30 CHESS", "subcortical"),
    ("sLASER 30 CHESS", None),
    ("slaser_null_csf_csi", None),
    ("13x13_inCenterof10x45x50", None),
    ("", None),
])
def test_acquisition_class_on_every_description_in_the_data(desc, expected):
    assert acquisition_class(desc) == expected


def test_thresholds_follow_class_mode_and_overrides():
    auto = Gates()
    assert quality_thresholds(auto, "cortical")[:2] == QUALITY_PRESETS["cortical"]
    assert quality_thresholds(auto, "subcortical")[:2] == QUALITY_PRESETS["subcortical"]
    unk = quality_thresholds(auto, None)
    assert unk[:2] == QUALITY_PRESETS["subcortical"] and "unclassified" in unk[2]
    forced = quality_thresholds(Gates(quality_gate="cortical"), "subcortical")
    assert forced[:2] == QUALITY_PRESETS["cortical"] and "forced" in forced[2]
    over = quality_thresholds(Gates(max_fwhm_ppm=0.06), "cortical")
    assert over[:2] == (0.06, QUALITY_PRESETS["cortical"][1])
    assert quality_thresholds(Gates(quality_gate="off"), "cortical") is None
    with pytest.raises(ValueError):
        quality_thresholds(Gates(quality_gate="bogus"), "cortical")


def test_boundaries_fwhm_inclusive_snr_exclusive():
    fw, sn = QUALITY_PRESETS["cortical"]
    assert spectrum_failures(fw, sn, fw, sn) == [f"FWHM {fw:.3f} >= {fw:g}"]
    assert spectrum_failures(fw - 0.005, sn, fw, sn) == []
    assert spectrum_failures(0.03, sn - 1, fw, sn) == [f"S/N {sn - 1:g} < {sn:g}"]
    assert spectrum_failures(np.nan, 40, fw, sn) == ["no FWHM reported"]
    assert spectrum_failures(0.2, 1, None, None) == []


def _frame():
    rows = []
    for structure, fwhm, snr in (("acc", 0.057, 19.0), ("rmidfront", 0.038, 48.0),
                                 ("thal", 0.090, 12.0), ("nacc", 0.12, 5.0)):
        for met, ratio in (("Glu", 0.8), ("GABA", 0.1)):
            rows.append(dict(structure=structure, metabolite=met, ratio_af=ratio,
                             crlb_af=10.0, fwhm_af=fwhm, snr_af=snr, n_voxels=5,
                             effective_voxels=4.0, conc_af=7.0, conc_mM_af=8.0))
    return pd.DataFrame(rows)


def test_a_failing_spectrum_is_blanked_in_full_and_passing_ones_untouched():
    f = _frame()
    out, blanked = apply_spectrum_gate(f, Gates(), "cortical")
    fail = out.structure != "rmidfront"
    for col in ("ratio_af", "crlb_af", "conc_af", "conc_mM_af"):
        assert out.loc[fail, col].isna().all()
        pd.testing.assert_series_equal(out.loc[~fail, col], f.loc[~fail, col].astype(float))
    assert (out.fwhm_af == f.fwhm_af).all() and (out.snr_af == f.snr_af).all()
    assert list(out.quality_pass) == list(~fail)
    assert set(dict(blanked)) == {"acc", "thal", "nacc"}
    assert out.loc[out.structure == "acc", "quality_note"].iloc[0] == \
        "FWHM 0.057 >= 0.048; S/N 19 < 25"


def test_subcortical_class_uses_its_own_thresholds():
    out, blanked = apply_spectrum_gate(_frame(), Gates(), "subcortical")
    # thal (0.090, 12) passes at 0.10 / 8; nacc (0.12, 5) fails; acc (0.057, 19) passes
    assert set(dict(blanked)) == {"nacc"}
    assert (out.quality_class == "subcortical").all()


def test_svs_voxels_are_each_judged_by_their_own_class():
    f = _frame().drop(columns=["conc_mM_af"])       # a missing column is tolerated
    classes = {"acc": "cortical", "rmidfront": "cortical", "thal": "subcortical", "nacc": None}
    out, blanked = apply_spectrum_gate(f, Gates(), classes)
    assert set(dict(blanked)) == {"acc", "nacc"}
    assert out.loc[out.structure == "nacc", "quality_class"].iloc[0] == \
        "unclassified->subcortical"


def test_gate_off_returns_the_frame_untouched():
    f = _frame()
    out, blanked = apply_spectrum_gate(f, Gates(quality_gate="off"), "cortical")
    assert out is f and blanked == []
    assert "quality_pass" not in out.columns


def test_series_desc_is_read_and_optional():
    from mrsi_pipeline.imaging.pfile import MRSIGeometry, _text_or_empty

    class Hdr:
        rhs_se_desc = (b"SV ACC sLASER 30" + b"\x00" * 8)
    assert _text_or_empty(Hdr(), "rhs_se_desc") == "SV ACC sLASER 30"
    assert _text_or_empty(object(), "rhs_se_desc") == ""
    assert MRSIGeometry.__dataclass_fields__["series_desc"].default == ""


@pytest.mark.parametrize("module", ["mrsi_pipeline.recon.cli", "mrsi_pipeline.svs.cli"])
def test_cli_flags_default_to_auto_and_override(module):
    import importlib
    build = importlib.import_module(module).build_parser
    base = ["--data-dir", "x", "--out-dir", "y"]
    a = build().parse_args(base)
    assert (a.quality_gate, a.max_fwhm, a.min_snr) == ("auto", None, None)
    b = build().parse_args(base + ["--quality-gate", "off", "--max-fwhm", "0.06",
                                   "--min-snr", "12"])
    assert (b.quality_gate, b.max_fwhm, b.min_snr) == ("off", 0.06, 12.0)


def test_recon_gates_carry_the_quality_settings():
    from mrsi_pipeline.recon.cli import _gates_from, build_parser
    a = build_parser().parse_args(["--data-dir", "x", "--quality-gate", "cortical",
                                   "--min-snr", "20"])
    g = _gates_from(a)
    assert (g.quality_gate, g.max_fwhm_ppm, g.min_snr) == ("cortical", None, 20.0)


def test_config_file_accepts_and_round_trips_the_gate_keys(tmp_path):
    from mrsi_pipeline.io.config_file import dump_config_toml, load_config_file
    cfg = tmp_path / "c.toml"
    cfg.write_text('[gates]\nquality_gate = "subcortical"\nmax_fwhm = 0.09\nmin_snr = 7.0\n')
    d = load_config_file(cfg)
    assert (d["quality_gate"], d["max_fwhm"], d["min_snr"]) == ("subcortical", 0.09, 7.0)
    again = tmp_path / "d.toml"
    again.write_text(dump_config_toml(d))
    assert load_config_file(again) == d


def test_gui_dropdown_drives_the_recon_and_svs_argv(qtbot):
    from mrsi_pipeline.ui.app import AppWindow
    win = AppWindow()
    qtbot.addWidget(win)
    page, recon = win.segmentation, win.recon
    recon.data_dir_edit.setText("/tmp/nowhere")
    assert "--quality-gate" not in recon.build_argv()          # auto = CLI default
    page.quality_gate_combo.setCurrentIndex(page.quality_gate_combo.findData("off"))
    argv = recon.build_argv()
    assert argv[argv.index("--quality-gate") + 1] == "off"
    assert "--quality-gate" in recon.build_svs_argv()
    assert page.current_config_dict()["quality_gate"] == "off"


def test_an_unrecognised_description_is_said_out_loud(capsys):
    from mrsi_pipeline.recon.cli import _note_unclassified
    _note_unclassified("sLASER 30 CHESS", Gates(), "voxel 9")
    assert "subcortical thresholds" in capsys.readouterr().err
    _note_unclassified("SV ACC sLASER 30", Gates(), "voxel 15")
    _note_unclassified("sLASER 30 CHESS", Gates(quality_gate="cortical"), "voxel 9")
    assert capsys.readouterr().err == ""
