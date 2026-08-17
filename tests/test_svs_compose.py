"""The composition file as a thing someone reads.

Its correctness is not only numeric. It is a short table a person scans while
deciding whether a voxel is worth keeping, so what is left OUT matters as much
as what is in: a block of thirteen structures where nine read 0.000 buries the
two that carry the answer.
"""
# --- the file is a table someone reads ----------------------------------


def _read(path):
    import csv
    out = {}
    for row in csv.reader(path.open()):
        if len(row) == 2:
            try:
                out[row[0]] = float(row[1])
            except ValueError:
                out[row[0]] = row[1]
    return out


def test_trace_structures_are_left_out(tmp_path, monkeypatch):
    """A 13-row block where nine read 0.000 buries the two that matter."""
    from mrsi_pipeline.svs import compose as C

    comp = {"hippo": 0.40, "amyg": 0.0489, "thal": 0.0151, "put": 0.004,
            "caud": 0.0, "acc": 0.0, "gm": 0.637, "wm": 0.243,
            "csf": 0.0912, "subcort": 0.0151}

    class Geom:
        press_size = (15.0, 36.0, 13.0)
        press_center = (-29.8, 3.3, -21.4)

    path = C.write_composition(tmp_path / "v.csv", comp, Geom())
    got = _read(path)
    assert "hippo" in got and "amyg" in got and "thal" in got
    assert "put" not in got, "0.4% is trace and should be dropped"
    assert "caud" not in got and "acc" not in got


def test_tissue_classes_survive_even_at_zero(tmp_path):
    """⚠️ csf especially: it is the number CSF_WARN_FRACTION is about.

    A csf row that vanished below the threshold would leave a reader unable to
    tell "almost none" from "not measured".
    """
    from mrsi_pipeline.svs import compose as C

    class Geom:
        press_size = (15.0, 20.0, 15.0)
        press_center = (24.8, 60.3, 26.0)

    comp = {"supfront": 0.227, "gm": 0.412, "wm": 0.419,
            "csf": 0.0, "subcort": 0.0}
    got = _read(C.write_composition(tmp_path / "v.csv", comp, Geom()))
    for token in C.ALWAYS_REPORTED:
        assert token in got, f"{token} must be reported whatever its value"
    assert got["csf"] == 0.0 and got["subcort"] == 0.0


def test_named_total_still_counts_what_was_omitted(tmp_path):
    """The file stays self-consistent: shown structures <= named_total."""
    from mrsi_pipeline.svs import compose as C

    class Geom:
        press_size = (22.0, 25.0, 18.0)
        press_center = (11.9, 28.9, 0.0)

    comp = {"put": 0.1984, "caud": 0.1958, "pal": 0.0763, "nacc": 0.0564,
            "thal": 0.0180, "ins": 0.0019, "gm": 0.5736, "wm": 0.2667,
            "csf": 0.1596, "subcort": 0.5447}
    got = _read(C.write_composition(tmp_path / "v.csv", comp, Geom()))
    assert "ins" not in got, "0.19% is trace"
    shown = sum(v for k, v in got.items() if k in C.NAMED_STRUCTURES)
    assert shown <= got["named_total"] + 1e-9
    # and the difference IS the omitted trace, not a rounding artefact
    assert abs(got["named_total"] - shown - 0.0019) < 1e-6
