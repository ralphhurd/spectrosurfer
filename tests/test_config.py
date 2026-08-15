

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


def test_scan_id_falls_back_to_the_directory_name(tmp_path):
    """A freshly downloaded study has no derived files to name itself from.

    🔑 Every other source in detect_scan_id is a *derived* file, so a study that
    has only been downloaded returned None and callers used the literal string
    "scan". Two such studies sharing an output directory then wrote
    scan_r_subcort.csv over each other, silently — the same collision this
    project has already been bitten by once.
    """
    from mrsi_pipeline.io.config import detect_scan_id

    study = tmp_path / "testcsi52"
    (study / "32440_4_1_pfile.7").mkdir(parents=True)
    assert detect_scan_id(study) == "testcsi52"

    # ⚠️ But only for a directory that holds an acquisition. An empty one still
    # returns None, so a mistyped path is reported as such instead of running on
    # under a plausible-looking name.
    empty = tmp_path / "not-a-study"
    empty.mkdir()
    assert detect_scan_id(empty) is None

    # A derived file still wins — it carries the id the analysis already used.
    (study / "testcsi53_percentages_gm.txt").write_text("mask_value tissue%\n1 1.0\n")
    assert detect_scan_id(study) == "testcsi53"


def test_missing_regions_is_its_own_type(tmp_path):
    """"Not segmented yet" must be distinguishable from "something is wrong".

    It was a bare ValueError converted to SystemExit, so the recon reported a
    hard error over a completed fit whose CSV was already written.
    """
    import pytest

    from mrsi_pipeline.io.config import NoRegionFiles, PipelineConfig

    study = tmp_path / "study"
    study.mkdir()
    csv = study / "s_r_subcort.csv"
    csv.write_text("Col , Row , NAA\n13 , 13 , 1.0\n")
    with pytest.raises(NoRegionFiles):
        PipelineConfig.from_recon(study, "s", csv)
    assert issubclass(NoRegionFiles, ValueError)  # old handlers still work
