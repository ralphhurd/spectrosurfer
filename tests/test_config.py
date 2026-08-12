

def test_external_files_are_the_fallback_not_the_override(tmp_path):
    """A hand-supplied ``_external`` file is used only when nothing was generated.

    The opposite precedence -- external always wins -- would let a stale file
    from a collaborator silently override a fresh local segmentation, which is
    the failure mode hardest to notice.
    """
    from mrsi_pipeline.io.config import resolve_structure_path

    data, gen = tmp_path / "study", tmp_path / "out"
    data.mkdir(); gen.mkdir()
    ext = data / "s_percentages_put_external.txt"
    ext.write_text("mask_value tissue%\n1 1.0\n")

    # Only an external file exists -> it is used.
    assert resolve_structure_path(data, "s", "put", gen) == ext

    # A generated file appears -> it wins, external is ignored.
    made = gen / "s_percentages_put.txt"
    made.write_text("mask_value tissue%\n1 0.5\n")
    assert resolve_structure_path(data, "s", "put", gen) == made

    # Nothing at all -> the generated path is reported, so the error names a
    # file the user expects rather than the external variant.
    assert resolve_structure_path(data, "s", "caud", gen) == gen / "s_percentages_caud.txt"


def test_external_files_are_discovered_under_their_plain_token(tmp_path):
    """``put_external`` is the region ``put``, not a region called ``put_external``."""
    from mrsi_pipeline.io.config import discover_structure_tokens

    data = tmp_path / "study"; data.mkdir()
    (data / "s_percentages_put_external.txt").write_text("mask_value tissue%\n1 1.0\n")
    (data / "s_percentages_thal.txt").write_text("mask_value tissue%\n1 1.0\n")
    assert discover_structure_tokens(data, "s") == ["put", "thal"]
