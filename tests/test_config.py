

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


def test_csv_is_found_in_the_generated_tree(tmp_path):
    """The fit is read from where the recon wrote it, not from the study dir.

    This is what makes a study self-contained: ``mrsi-recon`` writes its CSV into
    ``--out-dir`` while ``--data-dir`` holds only the P-file, T1 and phase map.
    Without this the results step could not read a fit it had just produced.
    """
    from mrsi_pipeline.io.config import DEFAULT_CSV_SUFFIX, resolve_csv_path

    data, gen = tmp_path / "study", tmp_path / "out"
    data.mkdir(); gen.mkdir()
    header = "Col , Row , NAA , Gln\n13 , 13 , 1.0 , 0.2\n"
    made = gen / f"s{DEFAULT_CSV_SUFFIX}"
    made.write_text(header)
    assert resolve_csv_path(data, "s", DEFAULT_CSV_SUFFIX, gen) == made


def test_csv_error_names_both_places_searched(tmp_path):
    """An empty pair of directories must say *which two*, or it is unactionable."""
    import pytest

    from mrsi_pipeline.io.config import DEFAULT_CSV_SUFFIX, resolve_csv_path

    data, gen = tmp_path / "study", tmp_path / "out"
    data.mkdir(); gen.mkdir()
    with pytest.raises(ValueError) as exc:
        resolve_csv_path(data, "s", DEFAULT_CSV_SUFFIX, gen)
    assert str(data) in str(exc.value) and str(gen) in str(exc.value)


def test_tokens_are_discovered_across_both_trees(tmp_path):
    """Generated and hand-supplied regions appear in one list, deduplicated.

    A study will routinely be part generated (the anatomy FastSurfer knows) and
    part supplied (non-anatomical regions like ``middle3x3``), so discovery that
    saw only one tree would silently drop half of a normal study's ROIs.
    """
    from mrsi_pipeline.io.config import discover_structure_tokens

    data, gen = tmp_path / "study", tmp_path / "out"
    data.mkdir(); gen.mkdir()
    body = "mask_value tissue%\n1 1.0\n"
    (data / "s_percentages_middle3x3.txt").write_text(body)
    (data / "s_percentages_put_external.txt").write_text(body)
    (gen / "s_percentages_put.txt").write_text(body)
    (gen / "s_percentages_caud.txt").write_text(body)

    tokens = discover_structure_tokens(data, "s", gen)
    assert set(tokens) == {"middle3x3", "put", "caud"}
    assert tokens.count("put") == 1
