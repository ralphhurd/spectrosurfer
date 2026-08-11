

def test_voxel_fit_carries_the_lcmodel_version(tmp_path):
    """A result must be able to say which fitter produced it.

    Versions differ between machines — 6.3-1J, -1N and -1R were all in play
    across one laptop and one server — and numbers from different versions are
    not poolable without checking they agree. Before this the version was parsed
    into TabResult and discarded, so a CSV could not be traced to its fitter
    without hunting through .tab files.
    """
    from mrsi_pipeline.lcmodel.assemble import VoxelFit
    from mrsi_pipeline.lcmodel.tab import TabResult

    csv = tmp_path / "v.csv"
    csv.write_text("Row, Col, NAA, NAA %SD, NAA/Cre+PCr\n1, 1, 1.0, 5, 1.0\n")
    tab = TabResult(concentrations=[], fwhm_ppm=0.05, snr=10.0,
                    version="LCModel (Version 6.3-1N)")
    fit = VoxelFit.from_outputs(1, 1, csv, tab)
    assert fit.version == "LCModel (Version 6.3-1N)"
