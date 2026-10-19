"""Recon tab: the Reference… button applies a reference and the panel highlights."""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("pytestqt")


def _study(tmp_path):
    f = pd.DataFrame({"structure": ["acc", "acc", "wm75"], "metabolite": ["NAA", "Glu", "NAA"],
                      "crlb_af": [2.0, 5.0, 2.0], "conc_mM_est": [10.0, 8.0, 9.0],
                      "quality_pass": [True] * 3})
    for name in ("s_8_regional_results.csv", "s_8_regional_results_all.csv"):
        f.to_csv(tmp_path / name, index=False)
    pd.DataFrame({"structure": ["acc", "acc", "wm75"], "metabolite": ["NAA", "Glu", "NAA"],
                  "mM": [9.5, 7.9, 9.05]}).to_csv(tmp_path / "ref.csv", index=False)


def test_reference_button_applies_and_the_panel_highlights(qtbot, tmp_path, monkeypatch):
    from mrsi_pipeline.ui import reference_panel
    from mrsi_pipeline.ui.recon_tab import ReconTab

    _study(tmp_path)
    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.out_dir_edit.setText(str(tmp_path))
    tab.scan_id_edit.setText("s")
    assert tab.study_scans() == ["s_8"]

    class FakeDialog:
        def __init__(self, *a, **k):
            pass

        def exec(self):
            return 1

        def choice(self):
            return {"kind": "table", "path": str(tmp_path / "ref.csv"), "label": "control"}

    monkeypatch.setattr(reference_panel, "ReferenceDialog", FakeDialog)
    tab.choose_reference()
    out = pd.read_csv(tmp_path / "s_8_regional_results_all.csv")
    assert list(out["exceeds_sd"]) == [True, False, False]      # 0.5 > 0.2; 0.1 < 0.4; 0.05 < 0.18
    assert (tmp_path / "s_8_regional_results_all.xlsx").is_file()
    panel = tab.reference_panel
    assert not panel.isHidden() and panel.scan.currentText() == "s_8"
    hdr = [panel.table.horizontalHeaderItem(j).text() for j in range(panel.table.columnCount())]
    col = hdr.index("delta_mM")
    colours = [panel.table.item(i, col).background().color().name().upper()
               for i in range(panel.table.rowCount())]
    assert colours[0] == "#" + reference_panel.R.FILL and colours[1] != colours[0]
    assert "1 of 3 values beyond" in panel.status.text()
