"""Tests for the CLI --config (TOML) loader and flag precedence."""

from __future__ import annotations

import pandas as pd
import pytest

from mrsi_pipeline.cli.main import load_config_file, main


def _write_config(path, data_dir, scan, **extra):
    body = f'''
data_dir = "{data_dir}"
scan_id = "{scan}"
metabolite_set = "alt"
alt_metabolites = ["naa", "glu+gln"]
structures = ["put"]

[gates]
tissue_threshold = 0.2
metab_crlb = 25
'''
    path.write_text(body)
    return path


def test_load_config_file_flattens_gates(tmp_path):
    cfg = tmp_path / "c.toml"
    _write_config(cfg, "/some/dir", "scanX")
    overrides = load_config_file(cfg)
    assert overrides["data_dir"] == "/some/dir"
    assert overrides["metabolite_set"] == "alt"
    assert overrides["alt_metabolites"] == ["naa", "glu+gln"]
    assert overrides["tissue_threshold"] == 0.2
    assert overrides["metab_crlb"] == 25


def test_load_config_rejects_unknown_keys(tmp_path):
    cfg = tmp_path / "bad.toml"
    cfg.write_text('scan_id = "x"\nnonsense = 1\n')
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config_file(cfg)

    cfg.write_text('scan_id = "x"\n[gates]\nwrong = 1\n')
    with pytest.raises(ValueError, match=r"unknown \[gates\] keys"):
        load_config_file(cfg)


def test_cli_runs_from_config(synthetic_scan, tmp_path):
    data_dir, scan = synthetic_scan
    cfg = tmp_path / "run.toml"
    _write_config(cfg, str(data_dir), scan)
    out = tmp_path / "out.csv"
    rc = main(["--config", str(cfg), "--out", str(out)])
    assert rc == 0
    df = pd.read_csv(out)
    # alt set (naa, glu+gln) resolved case-insensitively, restricted to putamen.
    assert set(df["metabolite"]) == {"NAA", "Glu+Gln"}
    # wm75 is synthesised whenever gm/wm fractions exist (the WM reference), so
    # it accompanies the requested structures.
    assert set(df["structure"]) == {"put", "wm75"}


def test_flag_overrides_config(synthetic_scan, tmp_path):
    data_dir, scan = synthetic_scan
    cfg = tmp_path / "run.toml"
    _write_config(cfg, str(data_dir), scan)
    out = tmp_path / "out.csv"
    # Override the metabolite set on the command line.
    rc = main(["--config", str(cfg), "--metabolite-set", "core", "--out", str(out)])
    assert rc == 0
    df = pd.read_csv(out)
    assert set(df["metabolite"]) == {"NAA", "Gln", "Glu"}
