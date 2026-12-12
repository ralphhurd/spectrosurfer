"""A foreign LCModel basis's names reported under ours (RH 2026-11-11: an outside PRESS study,
press_te35_3t_01a.basis: one total creatine 'Cre', 'PCh', 'mI', no glycine)."""
from mrsi_pipeline.lcmodel.basis_names import canonical_columns, naming_for_basis, read_tab
from mrsi_pipeline.lcmodel.control import DEFAULT_COMBINATIONS, LCModelControl


def _basis(tmp_path, names, name="b.basis"):
    p = tmp_path / name
    p.write_text("".join(f" $NMBASI\n METABO = '{m}',\n $END\n" for m in names))
    return p


def test_ours_maps_to_itself(tmp_path):
    n = naming_for_basis(str(_basis(tmp_path, ["Cre", "PCr", "GPC", "Pch", "MYO", "Gly", "NAA", "NAAG", "Glu", "Gln"])))
    assert n.identity and n.combinations == DEFAULT_COMBINATIONS


def test_press_te35_style_basis(tmp_path):
    b = _basis(tmp_path, ["Ala", "Cre", "GABA", "Gln", "Glu", "GPC", "PCh", "mI", "NAA", "NAAG"])
    n = naming_for_basis(str(b))
    assert n.combinations == ("NAA+NAAG", "GPC+PCh", "Glu+Gln", "Lip13a+Lip13b",
                              "MM14+Lip13a+Lip13b+MM12", "MM09+Lip09", "MM20+Lip20")
    assert n.rename == {"Cre": "Cre+PCr", "GPC+PCh": "GPC+Pch", "PCh": "Pch", "mI": "MYO"}
    assert n.damped == ("Cre",)
    c = LCModelControl(basis=b, raw=tmp_path / "x.RAW", title="t")      # the CONTROL follows it
    assert c.combinations == n.combinations and [d.name for d in c.shift_damping] == ["Cre"]
    assert canonical_columns(["mI", "mI %SD", "mI/Cre", "GPC+PCh/Cre", "FWHM (ppm)"], n.rename) == \
        ["MYO", "MYO %SD", "MYO/Cre+PCr", "GPC+Pch/Cre+PCr", "FWHM (ppm)"]


def test_separate_cr_and_pcr_and_glycine(tmp_path):
    n = naming_for_basis(str(_basis(tmp_path, ["Cr", "PCr", "GPC", "PCh", "Ins", "Gly"])))
    assert "Cr+PCr" in n.combinations and n.rename["Cr+PCr"] == "Cre+PCr"
    assert "Gly+Ins" in n.combinations and n.rename["Gly+Ins"] == "Gly+MYO" and n.rename["Ins"] == "MYO"


def test_read_tab_renames_from_the_control_beside_it(tmp_path):
    b = _basis(tmp_path, ["Cre", "GPC", "PCh", "mI", "NAA"])
    (tmp_path / "v.CONTROL").write_text(f" $LCMODL\n FILBAS='{b}'\n $END\n")
    (tmp_path / "v.tab").write_text(
        " LCModel (Version 6.3-1N)\n\n"
        "$$CONC 4 lines in following concentration table = NCONC+1\n"
        "    Conc.  %SD   /Cre   Metabolite\n"
        " 3.22E-02   3%   1.000 Cre\n"
        " 1.10E-02   9%   0.340 GPC+PCh\n"
        " 2.00E-02   8%   0.620 mI\n"
        "$$MISC  1 lines in following misc. output table\n"
        "  FWHM = 0.048 ppm    S/N =  23    Data shift = 0.001 ppm\n")
    assert read_tab(tmp_path / "v.tab").metabolites == ["Cre+PCr", "GPC+Pch", "MYO"]


def test_blank_padded_names(tmp_path):
    n = naming_for_basis(str(_basis(tmp_path, ["Cr    ", "PCr   ", "GPC   ", "PCh   ", "Ins   ", "NAA   "])))
    assert "Cr+PCr" in n.combinations and n.rename["Ins"] == "MYO" and n.damped == ("Cr", "PCr")


def test_a_stopband_basis_omits_crch2_and_ours_does_not(tmp_path):
    from mrsi_pipeline.lcmodel.basis_names import basis_omits
    sim = tmp_path / "sim.basis"
    sim.write_text(" $BASIS1\n IDBASI = 'SpectroSurfer GE PRESS TE35 TE1 17.5 stopband 185 Hz',\n $END\n"
                   " $BASIS\n METABO = 'Cre',\n $END\n $BASIS\n METABO = 'PCr',\n $END\n"
                   " $BASIS\n METABO = 'Pch',\n $END\n $BASIS\n METABO = 'MYO',\n $END\n")
    plain = _basis(tmp_path, ["Cre", "PCr", "Pch", "MYO"], "plain.basis")
    assert basis_omits(str(sim)) == ("-CrCH2",) and basis_omits(str(plain)) == ()
    text = LCModelControl(basis=sim, raw=tmp_path / "x.RAW", title="t").render()
    assert " NOMIT = 1\n CHOMIT(1) = '-CrCH2'\n" in text
    assert "NOMIT" not in LCModelControl(basis=plain, raw=tmp_path / "x.RAW", title="t").render()
    assert "NOMIT" not in LCModelControl(basis=sim, raw=tmp_path / "x.RAW", title="t", omit=()).render()


def test_gssg_is_fitted_and_summed_when_the_basis_has_it(tmp_path):
    """0.12.0 (RH 2026-12-12): the basis decides. No hidden GSSG omit; a basis with both
    glutathione forms reports GSH, GSSG and GSH+GSSG; the standard basis has no GSSG."""
    from mrsi_pipeline.lcmodel.basis_names import basis_omits, extra_combinations
    both = _basis(tmp_path, ["Cre", "PCr", "GPC", "Pch", "MYO", "Gly", "GSH", "GSSG"], "both.basis")
    std = _basis(tmp_path, ["Cre", "PCr", "GPC", "Pch", "MYO", "Gly", "GSH"], "std.basis")
    assert basis_omits(str(both)) == () and basis_omits(str(std)) == ()
    assert extra_combinations(str(both)) == ("GSH+GSSG",) and extra_combinations(str(std)) == ()
    c = LCModelControl(basis=both, raw=tmp_path / "x.RAW", title="t")
    assert c.combinations == DEFAULT_COMBINATIONS + ("GSH+GSSG",)
    text = c.render()
    assert "NOMIT" not in text and "'GSH+GSSG'" in text
    s = LCModelControl(basis=std, raw=tmp_path / "x.RAW", title="t")
    assert s.combinations == DEFAULT_COMBINATIONS and "GSSG" not in s.render()
    # a caller's own combinations are left alone
    assert LCModelControl(basis=both, raw=tmp_path / "x.RAW", title="t",
                          combinations=("NAA+NAAG",)).combinations == ("NAA+NAAG",)


def test_a_foreign_basis_with_both_glutathione_forms_gets_the_sum(tmp_path):
    b = _basis(tmp_path, ["Ala", "Cre", "GABA", "Gln", "Glu", "GPC", "PCh", "mI", "NAA", "NAAG",
                          "GSH", "GSSG"])
    c = LCModelControl(basis=b, raw=tmp_path / "x.RAW", title="t")
    assert c.combinations[-1] == "GSH+GSSG" and "GPC+PCh" in c.combinations


def test_gaba_nomm_keeps_the_controls_own_omissions(tmp_path):
    from mrsi_pipeline.lcmodel.gaba_nomm import OMIT, nomm_control
    both = _basis(tmp_path, ["Cre", "PCr", "GSH", "GSSG"], "both.basis")
    text = nomm_control(LCModelControl(basis=both, raw=tmp_path / "x.RAW", title="t",
                                       omit=("GSSG",)).render(), tmp_path / "out")
    assert f" NOMIT = {len(OMIT) + 1}" in text and " CHOMIT(1) = 'GSSG'" in text
    assert text.count("NOMIT") == 1
