"""The per-sub-voxel gate report.

Its whole value is that it explains the ROI table, so the load-bearing test is
the agreement one: for every (structure, metabolite), the number of sub-voxels
the report says passed must equal the ``n_voxels`` the aggregation actually
averaged. A report that drifted from the gate logic would be worse than none —
it would explain results that were never computed that way.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mrsi_pipeline.analysis.gate_report import gate_summary, voxel_gate_report
from mrsi_pipeline.io.config import Gates, PipelineConfig
from mrsi_pipeline.metabolites.table import metabolite_frame
from mrsi_pipeline.pipeline import run_pipeline

METABS = ["NAA", "Glu", "Cre+PCr"]


def _study(tmp_path, write_lcmodel_csv, write_segmentation_txt, *, sds, tissue):
    """A 2x2 study whose per-voxel CRLBs and tissue fractions are dictated."""
    subvoxels = []
    for index, (col, row) in enumerate([(1, 1), (2, 1), (1, 2), (2, 2)]):
        data = {}
        for m in METABS:
            sd = sds[index].get(m, 1.0)
            data[m] = (1.0, sd, 0.5)
        subvoxels.append((col, row, data))
    write_lcmodel_csv(tmp_path / "s01_r_subcort.csv", subvoxels, METABS)
    write_segmentation_txt(tmp_path / "s01_percentages_put.txt", tissue)
    return PipelineConfig.from_scan_dir(tmp_path, "s01", metabolite_set="all")


def _report_for(result, gates):
    denom_sd = metabolite_frame(result.long, "Cre+PCr")["sd"]
    return voxel_gate_report(result.long, result.segmentation, denom_sd,
                             result.metabolites, gates, result.grid)


def test_report_counts_match_the_aggregation(
    tmp_path, write_lcmodel_csv, write_segmentation_txt
):
    """The property that makes the report worth reading."""
    sds = [
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 3.0},   # passes everything
        {"NAA": 5.0, "Glu": 99.0, "Cre+PCr": 3.0},   # Glu CRLB too high
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 99.0},  # denominator failed
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 3.0},   # excluded by tissue%
    ]
    gates = Gates()
    cfg = _study(tmp_path, write_lcmodel_csv, write_segmentation_txt,
                 sds=sds, tissue=[0.9, 0.9, 0.9, 0.0])
    cfg.gates = gates
    result = run_pipeline(cfg)
    report = _report_for(result, gates)

    for _, row in result.results.iterrows():
        counted = int(row["n_voxels"])
        claimed = int(
            report.loc[report["structure"] == row["structure"],
                       f"passed_{row['metabolite']}"].sum()
        )
        assert claimed == counted, f"{row['structure']}/{row['metabolite']}"


def test_reason_names_the_first_failing_gate(
    tmp_path, write_lcmodel_csv, write_segmentation_txt
):
    """With the metabolite gate explicitly ON — it is opt-in since 2026-08-05."""
    sds = [
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 3.0},
        {"NAA": 99.0, "Glu": 99.0, "Cre+PCr": 3.0},
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 99.0},
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 3.0},
    ]
    gates = Gates(metab_crlb_limit=30.0)
    cfg = _study(tmp_path, write_lcmodel_csv, write_segmentation_txt,
                 sds=sds, tissue=[0.9, 0.9, 0.9, 0.0])
    cfg.gates = gates
    report = _report_for(run_pipeline(cfg), gates).set_index("mask_value")

    assert report.loc[1, "reason"] == ""            # passed
    assert report.loc[2, "reason"] == "metabolite %SD"
    assert "Cre+PCr %SD" in report.loc[3, "reason"]  # denominator beats metabolite
    assert "tissue%" in report.loc[4, "reason"]      # not in the structure at all


def test_the_metabolite_gate_is_off_by_default(
    tmp_path, write_lcmodel_csv, write_segmentation_txt
):
    """A voxel whose own %SD is hopeless still counts, so long as the
    denominator is sound — the gate selected on the value, not the quality."""
    sds = [
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 3.0},
        {"NAA": 99.0, "Glu": 99.0, "Cre+PCr": 3.0},   # metabolites hopeless
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 99.0},   # denominator failed
        {"NAA": 5.0, "Glu": 12.0, "Cre+PCr": 3.0},
    ]
    gates = Gates()
    assert gates.metab_crlb_limit is None
    cfg = _study(tmp_path, write_lcmodel_csv, write_segmentation_txt,
                 sds=sds, tissue=[0.9, 0.9, 0.9, 0.0])
    cfg.gates = gates
    report = _report_for(run_pipeline(cfg), gates).set_index("mask_value")

    assert report.loc[2, "passed_any"]          # kept, despite 99 %SD
    assert report.loc[2, "reason"] == ""
    assert not report.loc[3, "passed_any"]      # denominator still gates
    assert "Cre+PCr %SD" in report.loc[3, "reason"]


def test_coordinates_invert_the_mask_value(
    tmp_path, write_lcmodel_csv, write_segmentation_txt
):
    """(col, row) must round-trip, or the list points at the wrong anatomy."""
    gates = Gates()
    cfg = _study(tmp_path, write_lcmodel_csv, write_segmentation_txt,
                 sds=[{} for _ in range(4)], tissue=[0.9] * 4)
    cfg.gates = gates
    result = run_pipeline(cfg)
    report = _report_for(result, gates)

    for _, row in report.iterrows():
        assert result.grid.mask_value(int(row["col"]), int(row["row"])) == \
            int(row["mask_value"])


def test_a_voxel_appears_once_per_structure_it_belongs_to(
    tmp_path, write_lcmodel_csv, write_segmentation_txt
):
    """Membership is a tissue gate, not a partition — the 3x3 blocks overlap."""
    gates = Gates()
    cfg = _study(tmp_path, write_lcmodel_csv, write_segmentation_txt,
                 sds=[{} for _ in range(4)], tissue=[0.9] * 4)
    write_segmentation_txt(tmp_path / "s01_percentages_ins.txt", [0.9, 0.0, 0.0, 0.0])
    cfg = PipelineConfig.from_scan_dir(tmp_path, "s01", metabolite_set="all",
                                       gates=gates)
    report = _report_for(run_pipeline(cfg), gates)

    assert set(report["structure"]) == {"put", "ins"}
    assert (report["mask_value"] == 1).sum() == 2  # in both


def test_summary_is_readable(tmp_path, write_lcmodel_csv, write_segmentation_txt):
    gates = Gates()
    cfg = _study(tmp_path, write_lcmodel_csv, write_segmentation_txt,
                 sds=[{"Cre+PCr": 99.0} for _ in range(4)],
                 tissue=[0.9] * 4)
    cfg.gates = gates
    text = gate_summary(_report_for(run_pipeline(cfg), gates))
    assert "put: 0/4 sub-voxels passed" in text
    assert "Cre+PCr" in text  # says why, not just how many


def test_empty_report_does_not_explode():
    assert gate_summary(pd.DataFrame()) == "no structures"
