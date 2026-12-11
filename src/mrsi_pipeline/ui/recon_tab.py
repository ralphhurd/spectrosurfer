"""Recon tab: reconstruct and fit a study from its P-file, without an LCModel CSV.

The controls here change the numbers, so every one of them round-trips through
the config and is recorded in the run's manifest — two studies processed months
apart are only comparable if their recon settings are known
(``docs/recon-plan.md`` §3.8).

Defaults follow what was measured on `testcsi53`, not convention:

* **Fermi on, 75/40.** The SNR / spatial-blurring trade: gate pass 37 -> 58 %
  and S/N 6 -> 8 against the old 90/10, at the minimum of distant contamination
  (energy beyond one acquired voxel, 2.1 %). §3.4 set it off over a 3.7x cost in
  independent samples, but that was measured on the MATLAB's filter — which is a
  50 % diameter, not the 25 % it was long written up as.
* **Post-zerofill ECC on, linear.** Roughly doubles the independent-sample count
  (N_eff 9x9: 21.3 -> 49.8) at no lineshape cost — it is phase-only. Switch it
  **off** to run the §3.11 bias study, which has not been done.
* **Acquired-grid ECC off** — measured inert on both available studies.
* **Prewhitening off** — loses SNR with Fermi on; see :mod:`~mrsi_pipeline.recon.prewhiten`.

Off-by-default options are shown disabled-looking rather than hidden, so the
choice is visible rather than implicit.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

#: SAGE's convention: diameter at the 50% point, transition the 90%->10% width.
#: Imported rather than restated — the tab and the CLI must not ship different
#: filters under the same name.
from ..recon.fermi import DEFAULT_DIAMETER_PCT as DEFAULT_FERMI_DIAMETER
from ..recon.fermi import DEFAULT_TRANSITION_PCT as DEFAULT_FERMI_TRANSITION
from ..imaging.pfile import DEFAULT_ZEROFILL

#: LCModel is single-threaded and CPU-bound, and each sub-voxel is an independent
#: subprocess, so throughput scales with cores almost linearly and then stops:
#: measured 1 -> 18 workers = 10.7x on an 18-core M5 Pro, with 24 and 36 no
#: faster. One fit per core is therefore the right default.
DEFAULT_WORKERS = os.cpu_count() or 6



class ReconTab(QWidget):
    """P-file -> recon -> LCModel fits -> study CSV -> ROI results."""

    #: Emitted with the exit code once a run finishes, success or failure. The
    #: fit runs on a worker thread, so this is the only completion point.
    run_finished = Signal(int)
    #: Emitted after each acquisition's fit in a multi-run (scan_id, exit code),
    #: so Panels 3/4 can add the completed fit as soon as it lands.
    acquisition_finished = Signal(str, int)

    def __init__(self) -> None:
        super().__init__()
        self.result = None
        #: Supplied by AppWindow so the Recon tab fits with the Segmentation
        #: tab's gates — two pages must not disagree about which sub-voxels count.
        self.gates_getter = None
        #: Supplied by AppWindow: Panel 1's study labelled volume, projected onto
        #: each acquisition's grid before its fit. None when Anatomy hasn't run.
        self.labels_getter = None
        #: Emitted (ident, scan_id, code) after each acquisition in a multi-run,
        #: so Panels 3/4 can add the completed fit as it lands.
        self._worker = None
        self._thread = None
        #: Queue of (kind, argv) jobs for a multi-acquisition run, and a label for
        #: the progress line ("series k of m").
        self._jobs: list = []
        self._job_label = ""
        self._build_ui()

    # --- construction ----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        # Inputs and Fitting side by side, Recon in two columns below: the
        # option boxes used to stack to ~1,100 px and squeeze the log -- the
        # part of this tab that is actually watched during a run -- to two lines.
        top = QHBoxLayout()
        top.addWidget(self._inputs_box(), stretch=3)
        top.addWidget(self._fit_box(), stretch=2)
        root.addLayout(top)
        root.addWidget(self._recon_box())

        actions = QHBoxLayout()
        self.run_btn = QPushButton("Reconstruct && fit")
        self.run_btn.clicked.connect(self.run)
        # Single-voxel series live in the same study directory, so reconstructing
        # them is one more button rather than a trip to the terminal. Disabled
        # when the study has none, which also tells the user at a glance whether
        # this exam carries any.
        self.svs_btn = QPushButton("Single voxels")
        self.svs_btn.clicked.connect(self.run_svs)
        # ⚠️ Explicitly disabled until a study is chosen. Qt buttons default to
        # enabled, so without this the button is live before anything has been
        # discovered and then flips off — the one state worse than "off" is
        # "off after briefly looking on".
        self.svs_btn.setEnabled(False)
        # ⚠️ ITS OWN control, deliberately not the MRSI checkbox above. Per-coil
        # ECC means something different here: it comes from the ACQUIRED
        # unsuppressed water rather than residual water, and the two
        # acquisitions are set up independently. Wiring the MRSI box to this
        # button would silently change SVS whenever the grid setting moved.
        self.svs_ecc_check = QCheckBox("Legacy per-frame SVS ECC")
        self.svs_ecc_check.setChecked(False)
        self.svs_ecc_check.setToolTip(
            "LEGACY (reproduce pre-2026-09 numbers): phase each suppressed frame "
            "to its own residual water instead of referencing the acquired "
            "unsuppressed water coherently.\n\n"
            "OFF by default. The default now takes ECC from the ACQUIRED "
            "unsuppressed water and applies the SAME phase to the metabolite and "
            "water frames, which lets pure water subtraction cancel the mechanical "
            "gradient sidebands and gives sharper lines. The per-frame path "
            "de-cohered those sidebands and amplified them on strongly suppressed "
            "trains. Check this only to reproduce old fits.")
        self.svs_ecc_check.setEnabled(False)
        self._sync_svs()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p%")
        self.progress.setMaximumWidth(220)
        self.status = QLabel("")
        # RH, 2026-10-19: compare the study's regional mM with a reference (ideal
        # sim truth, another scan, or a CSV); delta beyond the estimate's own SD
        # is highlighted here and in <scan>_regional_results[_all].xlsx.
        self.ref_btn = QPushButton("Reference…")
        self.ref_btn.setToolTip(
            "Compare this study's regional mM (conc_mM_est) with a reference: the "
            "ideal sim truth, another scan's results, or a CSV of structure, "
            "metabolite, mM. Adds ref_mM, delta_mM, sd_mM and exceeds_sd "
            "to the regional tables, writes a highlighted .xlsx, and is kept up to "
            "date on every later fit (mrsi-reference does the same from a terminal).")
        self.ref_btn.clicked.connect(self.choose_reference)
        actions.addWidget(self.run_btn)
        actions.addWidget(self.svs_btn)
        actions.addWidget(self.ref_btn)
        actions.addWidget(self.svs_ecc_check)
        actions.addWidget(self.progress)
        actions.addWidget(self.status, stretch=1)
        root.addLayout(actions)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText(
            "Recon progress, QC and the per-ROI summary appear here."
        )
        root.addWidget(self.log, stretch=1)
        from .reference_panel import ReferencePanel
        self.reference_panel = ReferencePanel()
        self.reference_panel.setVisible(False)
        root.addWidget(self.reference_panel, stretch=1)

    def _inputs_box(self) -> QGroupBox:
        box = QGroupBox("Inputs")
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.data_dir_edit = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self.data_dir_edit, stretch=1)
        row_layout.addWidget(browse)
        form.addRow("Data directory", row)
        # Recognised-source feedback: a Flywheel download or scanner export is
        # staged to the canonical layout on run, so say what was detected.
        self.source_label = QLabel("")
        self.source_label.setStyleSheet("color:#667; font-size:11px;")
        self.source_label.setWordWrap(True)
        form.addRow("", self.source_label)
        # Multi-subject Flywheel dump: a spectrowips tree holds many subjects.
        # Pick one; choosing it points the data dir at that subject/exam.
        self.subject_combo = QComboBox()
        self.subject_combo.setToolTip(
            "This folder holds several subjects (a Flywheel spectrowips dump). "
            "Choose one to load its study.")
        self.subject_combo.activated.connect(self._on_subject_chosen)
        self._subject_row_label = QLabel("Subject / exam")
        form.addRow(self._subject_row_label, self.subject_combo)
        self.subject_combo.setVisible(False)
        self._subject_row_label.setVisible(False)

        self.scan_id_edit = QLineEdit()
        self.scan_id_edit.setPlaceholderText("auto-detected from the study files")
        form.addRow("Scan id", self.scan_id_edit)

        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setPlaceholderText("defaults to ~/Desktop/GUI_output")
        form.addRow("Output root", self.out_dir_edit)

        # 🔑 Which MRSI, when a study holds several. A study can hold more than one
        # MRSI acquisition — different series (testcsi51 s5/s6) OR two passes of the
        # same series (troy default+modified, both series 4). Each is one row here,
        # all ticked by default: Panel 2 fits the ticked set against Panel 1's one
        # segmentation, so there is no going back to re-segment per series.
        #: The scan id WE filled in, so a user's own is never overwritten.
        self._auto_scan_id = ""
        #: Called when the series changes, so Anatomy can follow it.
        self.series_changed_hook = None
        self.series_list = QListWidget()
        self.series_list.setToolTip(
            "The spectroscopy series in this study. Ticked ones are fitted through "
            "the MRSI path (against Panel 1's segmentation). Single-voxel series are "
            "reconstructed from the Single voxels button, not here. Two acquisitions "
            "of the same series are shown as N_1 / N_2.")
        self.series_list.setMaximumHeight(96)
        self.series_list.itemChanged.connect(self._on_series_changed)
        form.addRow("Series to fit", self.series_list)
        self.data_dir_edit.textChanged.connect(self._discover)
        return box

    def _recon_box(self) -> QGroupBox:
        box = QGroupBox("Recon")
        cols = QHBoxLayout(box)
        form = QFormLayout()    # left: k-space filter, coil combination, water removal
        ecc = QFormLayout()     # right: eddy-current correction
        cols.addLayout(form, stretch=1)
        cols.addLayout(ecc, stretch=1)

        self.zerofill_spin = QSpinBox()
        self.zerofill_spin.setRange(8, 128)
        self.zerofill_spin.setSingleStep(2)
        self.zerofill_spin.setValue(DEFAULT_ZEROFILL)
        self.zerofill_spin.setToolTip(
            f"Recon grid, N x N sub-voxels over the FOV. {DEFAULT_ZEROFILL} for every "
            "study by default, as the legacy MATLAB used.\n\n"
            "The P-file's own value (rhr_rh_user4) is recorded but not used: "
            "testcsi23 asks for 64, a 4x finer and 4x more correlated grid than "
            "any other study.\n\n"
            "Used for both the projection and the fit, so the tissue fractions "
            "and the spectra sit on the same grid. Must be even and at least the "
            "acquired matrix.")
        form.addRow("Zero-fill", self.zerofill_spin)

        self._spatial_items = [
            ("Fermi filter + zero-fill (default)", "fermi"),
            ("Kirchner overdiscrete B0 correction", "kirchner"),
        ]
        self.spatial_combo = QComboBox()
        self.spatial_combo.addItems([label for label, _ in self._spatial_items])
        self.spatial_combo.setToolTip(
            "The spatial path after coil combination.\n\n"
            "Fermi: the k-space Fermi filter, zero-fill to the analysis grid, then "
            "post-zero-fill ECC.\n\n"
            "Kirchner (MRM 2017): zero-fill to a 4x finer grid, frequency-align "
            "every fine sub-voxel by its own B0, then combine to the analysis grid "
            "with a Gaussian target response whose PSF matches Fermi 75/40. "
            "Brick-reference ECC runs on the output. Narrower lines, but much of "
            "its SNR gain is noise decorrelation, which LCModel's %SD does not "
            "account for (docs/overdiscrete.md).")
        form.addRow("Spatial", self.spatial_combo)
        self._b0_source_items = [
            ("residual water (no extra scan)", "water"),
            ("HOS field map", "map"),
            ("ECC per fine sub-voxel (zero-fill 64)", "ecc"),
        ]
        self.b0_source_combo = QComboBox()
        self.b0_source_combo.addItems([label for label, _ in self._b0_source_items])
        self.b0_source_combo.setToolTip(
            "How Kirchner aligns each fine sub-voxel before the target response "
            "combines them.\n\n"
            "residual water: one frequency per fine sub-voxel, from its own "
            "residual water (smoothed).\n\n"
            "HOS field map: the study's last HOS map before this MRSI; sign and "
            "offset fitted against the water. Not usable on existing studies: the "
            "maps are at a different shim state.\n\n"
            "ECC per fine sub-voxel: zero-fill to 64 and remove each fine "
            "sub-voxel's full water phase (brick ECC). In simulation it narrows "
            "lines as much as the others with the most honest %SD and the lowest "
            "true scatter (docs/overdiscrete.md).")
        form.addRow("  B0 from", self.b0_source_combo)

        self.fermi_check = QCheckBox("Fermi k-space filter")
        self.fermi_check.setChecked(True)
        self.fermi_check.setToolTip(
            "On by default at 75/40 — the SNR / spatial-resolution trade.\n\n"
            "Against no filter: PSF widens 1.20 -> 1.48 acquired voxels, but "
            "sidelobes drop 22% -> 10% and the energy landing beyond one voxel "
            "drops 9.6% -> 2.1%, while the Cre+PCr gate pass rises 28% -> 58%."
        )
        form.addRow(self.fermi_check)

        self.fermi_diameter = self._spin(DEFAULT_FERMI_DIAMETER, 10.0, 100.0, 5.0)
        self.fermi_diameter.setToolTip(
            "SAGE convention: diameter as % of the acquired matrix, at the 50% "
            "point. Lower is more aggressive.\n\n"
            "The MATLAB recon's own fixed parameters are 50% diameter with a "
            "54.9% transition (at a 16 matrix) — set those to compare against "
            "the legacy recon."
        )

        self.fermi_transition = self._spin(DEFAULT_FERMI_TRANSITION, 1.0, 100.0, 5.0)
        self.fermi_transition.setToolTip(
            "SAGE convention: transition width as % of the matrix, measured "
            "between the 90% and 10% points.\n\n"
            "This, not the diameter, is what suppresses the sidelobes that carry "
            "distant contamination. The range reaches 100% because the MATLAB's "
            "own transition is 54.9% at a 16 matrix (62.8% at 14)."
        )
        fermi_row = QWidget()
        fermi_layout = QHBoxLayout(fermi_row)
        fermi_layout.setContentsMargins(0, 0, 0, 0)
        fermi_layout.addWidget(self.fermi_diameter)
        fermi_layout.addWidget(QLabel("transition (%)"))
        fermi_layout.addWidget(self.fermi_transition)
        fermi_layout.addStretch(1)
        form.addRow("  diameter (%)", fermi_row)

        self.fermi_legacy = QCheckBox("legacy (as-written MATLAB) form")
        self.fermi_legacy.setToolTip(
            "The MATLAB divides by kt outside the exponential — a bug, but the "
            "one every prior study was reconned with. For reproduction only."
        )
        form.addRow("", self.fermi_legacy)

        self.ecc_zf_check = QCheckBox("Eddy-current correction after zero-filling")
        self.ecc_zf_check.setChecked(True)
        self.ecc_zf_check.setToolTip(
            "On by default: roughly doubles the independent-sample count "
            "(N_eff 9x9 21.3 -> 49.8) at no lineshape cost. Uncheck to run the "
            "bias study — it changes ROI averages, not per-voxel fits."
        )
        ecc.addRow(self.ecc_zf_check)

        self.ecc_extrapolation = QComboBox()
        self.ecc_extrapolation.addItems(["linear", "hold", "none"])
        self.ecc_extrapolation.setToolTip(
            "Phase treatment once residual water has decayed. 'linear' continues "
            "at the measured frequency offset and is decisively best against the "
            "SAGE reference; 'hold' freezes it and suppresses the effect."
        )
        ecc.addRow("  extrapolation", self.ecc_extrapolation)

        # (label shown, value passed as --ecc-reference)
        self._ecc_reference_items = [
            ("brick-wall 40 Hz (original)", "brick"),
            ("smooth (taper + phase model)", "smooth"),
            ("polynomial in space (Coello-style)", "poly"),
            ("polynomial in space, eddy terms only", "poly_eddy"),
        ]
        self.ecc_reference = QComboBox()
        self.ecc_reference.addItems([label for label, _ in self._ecc_reference_items])
        self.ecc_reference.setCurrentIndex(1)   # smooth: the default since 2026-09-24
        self.ecc_reference.setToolTip(
            "How ECC gets the water phase it removes. Applies to every ECC stage "
            "that is switched on (per-coil, post-zero-fill, acquired grid).\n\n"
            "brick-wall 40 Hz (original): the phase of a brick-wall low-passed "
            "water. Its sharp edge rings, and the ringing is stamped onto every "
            "signal as ~1.5-2 % sidebands at +-40 Hz -- around water (5.0 and "
            "4.4 ppm) and around every metabolite. SAGE does not show them.\n\n"
            "smooth: a raised-cosine low-pass (no ringing, no sidebands). The "
            "combined-signal stages use a smooth per-voxel model of the phase "
            "(constant + frequency offset + 1-100 ms eddy-current terms); the "
            "per-coil stage keeps the raw tapered phase, because a single coil's "
            "water is too noisy -- and in CSF-nulled voxels too beat-ridden -- for "
            "the model. Tracks SAGE at least as well; N_eff higher on troy_3t2 "
            "and testcsi35. Changes every fitted number.\n\n"
            "polynomial in space (Coello-style, MRM 2020): the smooth model's "
            "time-varying part fitted across sub-voxels with a 2-D polynomial, "
            "each keeping its own zero-order phase. Borrows the field's spatial "
            "smoothness to remove reference noise; the B0 frequency is smoothed "
            "too, so voxels align less closely.\n\n"
            "eddy terms only: the same for the eddy-current terms; each sub-voxel "
            "keeps its own frequency.\n\n"
            "Per-coil ECC uses the raw tapered phase for every non-brick choice.")
        ecc.addRow("  water reference", self.ecc_reference)
        self.ecc_poly_order = QSpinBox()
        self.ecc_poly_order.setRange(1, 8)
        self.ecc_poly_order.setValue(4)
        self.ecc_poly_order.setToolTip(
            "Degree of the spatial polynomial (polynomial references only). Low "
            "orders smooth more; high ones follow the field more closely and "
            "keep more of the reference noise.")
        ecc.addRow("  polynomial order", self.ecc_poly_order)
        # (label shown, value passed as --ecc-per-coil-reference)
        self._per_coil_reference_items = [
            ("automatic (taper for smooth / polynomial)", "auto"),
            ("polynomial in space, eddy terms only", "poly_eddy"),
            ("taper (raw tapered phase)", "taper"),
        ]
        self.per_coil_reference = QComboBox()
        self.per_coil_reference.addItems([l for l, _ in self._per_coil_reference_items])
        self.per_coil_reference.setToolTip(
            "Reference for the per-coil ECC stage. Automatic keeps the behaviour "
            "before this option: the raw tapered phase whenever the water "
            "reference is smooth or polynomial, because one coil's water is too "
            "noisy for a per-voxel model.\n\n"
            "Polynomial, eddy terms only: each coil's eddy-current terms fitted "
            "across space (the polynomial order above), each coil keeping its own "
            "frequency. Lowest overall bias in the 2026-10-11 simulation pilot; "
            "see docs/multicoil-study.md.")

        self.ecc_check = QCheckBox("ECC on the acquired grid (before zero-fill)")
        self.ecc_check.setToolTip(
            "The physical correction. Measured inert on both available studies, "
            "so off by default — worth enabling where eddy currents are worse."
        )
        ecc.addRow(self.ecc_check)

        # ⚠️ These two default ON in the GUI while the CLI leaves them OFF, and
        # the divergence is deliberate: the GUI is the arm being compared
        # against SAGE, the CLI is what reproduces existing analyses. Anything
        # published from a GUI run therefore needs re-baselining against a CLI
        # run, so the labels say so rather than leaving it to be discovered.
        self.ecc_per_coil_check = QCheckBox(
            "ECC per coil, inside the combination (as SAGE does)")
        self.ecc_per_coil_check.setChecked(False)
        self.ecc_per_coil_check.setToolTip(
            "SAGE applies ECC to each channel before combining. Ours combines "
            "first and aligns only each channel's zeroth order, so per-channel "
            "time-dependent phase survives into the sum.\n\n"
            "⚠️ This CHANGES EVERY STUDY, including well-behaved ones — it is "
            "where testcsi53's caudate goes 4/8 to 6/8. OFF by default since "
            "2026-10-18, here AND on the command line (no true gain in the "
            "multi-coil simulations; the ground-truth tests ran with it off). "
            "Check it to reproduce a number from 2026-09 to 10-18; the run then "
            "passes --ecc-per-coil.")
        ecc.addRow(self.ecc_per_coil_check)
        ecc.addRow("  per-coil reference", self.per_coil_reference)

        lipid_row = QWidget()
        lipid_layout = QHBoxLayout(lipid_row)
        lipid_layout.setContentsMargins(0, 0, 0, 0)
        self.ecc_lipid_check = QCheckBox("Reject lipid-dominated water as the ECC reference")
        # ⚠️ OFF by default, unlike --ecc-per-coil beside it. Measured on three
        # real studies and it pays off on ONE: testcsi30 s8 gains 14 passing
        # sub-voxels, while testcsi50 s8 and testcsi51 s6 gain NOTHING at the
        # region level and degrade more voxels than they improve (5 worse / 3
        # better and 2 worse / 1 better). Defaulting it on would have handed a
        # tester quietly worse data with no headline number moving to show it.
        self.ecc_lipid_check.setChecked(False)
        self.ecc_lipid_check.setToolTip(
            "Where a sub-voxel's out-of-band lipid exceeds its residual water, "
            "that water cannot serve as the phase reference: what survives the "
            "40 Hz filter at later t is a beat at the water-lipid difference, "
            "and ECC stamps that ripple onto the metabolites. Such voxels take "
            "their phase from a surface fitted to the good ones instead.\n\n"
            "A study with no lipid problem is left BIT-FOR-BIT unchanged — "
            "testcsi_test flags none of its 81 sub-voxels.\n\n"
            "⚠️ OFF by default, because it helps ONE of the three real studies "
            "measured. testcsi30 s8 gains 14 passing sub-voxels; testcsi50 s8 "
            "and testcsi51 s6 gain none and make more voxels worse than better "
            "— on testcsi51 a 0.029 ppm voxel goes to 0.053. Turn it on to "
            "compare against SAGE, or where a run reports many flagged "
            "sub-voxels; check the per-voxel fits either way.\n\n"
            "⚠️ Judged at whichever stage ECC runs. Coil combination itself "
            "suppresses lipid, so a single channel's ratio is ~7x the combined "
            "image's and the per-coil pass is where it mostly fires.")
        # 0.5 rather than 1.0: RH judged it better by eye, and it is what
        # the measurement says too. Voxel (11,15) of testcsi30 s8 sits at
        # 0.91, so a limit of 1.0 never touches it, while at 0.5 its
        # Cre+PCr %SD goes 8 -> 3 and its NAA/Cre moves 17%.
        self.ecc_lipid_ratio = self._spin(0.5, 0.1, 10.0, 0.1)
        self.ecc_lipid_ratio.setToolTip(
            "Lipid/water ratio above which a sub-voxel's own water is refused. "
            "1.0 means lipid equals water.\n\n"
            "⚠️ There is a WORKING WINDOW and it fails quietly on both sides. "
            "Too high and the voxels that would benefit are never flagged; too "
            "low and so much is flagged that the surface has nothing to fit "
            "from, or the flagged region grows wider than the fit can reach, "
            "and those voxels are refused. On testcsi30 s8: at 0.3, 38 of 77 "
            "flagged sub-voxels were unreachable; at 0.0 the fit pool is empty "
            "and NOTHING is corrected. The run reports both counts — watch "
            "them rather than trusting the number.")
        lipid_layout.addWidget(self.ecc_lipid_check)
        lipid_layout.addWidget(self.ecc_lipid_ratio)
        lipid_layout.addStretch(1)
        ecc.addRow(lipid_row)

        self.prewhiten_check = QCheckBox("Prewhitened coil combination")
        self.prewhiten_check.setToolTip(
            "Roemer combination using the measured noise covariance. Loses SNR "
            "with Fermi on (23.5 vs 31.3); helps only on the unapodised path."
        )
        form.addRow(self.prewhiten_check)

        self.remove_water_check = QCheckBox("Remove residual water (HSVD)")
        self.remove_water_check.setChecked(False)
        self.remove_water_check.setToolTip(
            "HSVD residual-water removal: model the water and subtract its full "
            "complex lineshape (absorptive base + dispersive wing) before fitting. "
            "OFF by default since 2026-10-13: on noisy data it removes a broad "
            "negative tail with the water, and with it off GABA test-retest "
            "precision improved 13 % with no loss elsewhere. Check to reproduce "
            "the 2026-09-24 to 10-13 runs (passes --remove-water). Applies to the "
            "single-voxel path too (after PWS).\n\n"
            "The water amplitudes are fitted jointly with every other HSVD "
            "component (since 2026-09-23), so real signal near the water -- "
            "NAA at 4.38 ppm -- is no longer subtracted with it. The older "
            "water-only fit over-subtracted at 4.2-4.4 ppm; mrsi-recon "
            "--water-fit kept reproduces it."
        )
        form.addRow(self.remove_water_check)

        self.gaba_nomm_check = QCheckBox("Extra GABA fit without MM/lipid basis")
        self.gaba_nomm_check.setChecked(False)
        self.gaba_nomm_check.setToolTip(
            "Also refit every region with LCModel's simulated macromolecule and "
            "lipid terms omitted, and report that fit's GABA only, in extra "
            "columns (gaba_nomm_ratio, gaba_nomm_crlb, gaba_nomm_mM_est) beside "
            "the default fit's. Every other metabolite stays the default fit's "
            "(passes --gaba-fit nomm).\n\n"
            "Against ground truth it cuts the GABA overestimate by 60-70 % and "
            "improved ACC GABA test-retest (within-subject SD 0.029 -> 0.018, "
            "V2-V8), but it worsens Glu/Gln in grey matter -- so use it when GABA "
            "is the endpoint, and quote which fit each number comes from. Adds "
            "one LCModel fit per region.")
        form.addRow(self.gaba_nomm_check)

        self.ratio_priors_check = QCheckBox("LCModel metabolite soft constraints (ratio priors)")
        self.ratio_priors_check.setChecked(True)
        self.ratio_priors_check.setToolTip(
            "LCModel's built-in metabolite ratio priors: soft Gaussian constraints "
            "on Asp, GABA, Glc, Scyllo, Tau (each /Big3) and "
            "GSH/(Gln+GSH) (0.286 +/- 0.126). ON by default. Untick to fit without "
            "them (passes --no-ratio-priors) -- applies to the grid, regional and "
            "single-voxel fits. The Lip/MM and -CrCH2/tCr priors always stay on.\n\n"
            "With them on, GSH partly follows Gln (+0.007 to +0.020 GSH/tCr when "
            "Gln goes x0.5 -> x1.5 in the 50-draw sims). With every prior off, GSH "
            "no longer followed Gln, with no precision gain and a worse GSH RMSE "
            "(metabolite-only off not yet simulated). Untick Reuse when changing "
            "it, or the old fits are kept.")
        form.addRow(self.ratio_priors_check)

        self.fermi_check.toggled.connect(self._sync_enabled)
        self.spatial_combo.currentIndexChanged.connect(self._sync_enabled)
        self.ecc_zf_check.toggled.connect(self._sync_enabled)
        self.ecc_check.toggled.connect(self._sync_enabled)
        self.ecc_per_coil_check.toggled.connect(self._sync_enabled)
        self.ecc_reference.currentIndexChanged.connect(self._sync_enabled)
        self.per_coil_reference.currentIndexChanged.connect(self._sync_enabled)
        self._sync_enabled()
        return box

    def gates(self):
        """The Segmentation tab's gates when wired up, else the defaults."""
        from ..io.config import Gates

        return self.gates_getter() if self.gates_getter else Gates()

    def gates_summary(self) -> str:
        g = self.gates()
        metab = ("off" if g.metab_crlb_limit is None
                 else f"< {g.metab_crlb_limit:g}")
        text = (f"tissue% > {g.tissue_threshold:g}, metab %SD {metab}, "
                f"Cre+PCr %SD < {g.denom_crlb_limit:g}")
        if g.gm_gate_enabled:
            text += f", gm/(gm+wm) > {g.gm_min:g}"
        text += f"; fitted-spectrum gate {g.quality_gate}"
        return text

    def _fit_box(self) -> QGroupBox:
        box = QGroupBox("Fitting")
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        # The standard basis folder ($MRSI_BASIS_DIR, else the default basis's own
        # folder) fills the list; Browse… adds a file from anywhere. Always starts on
        # the default (RH, 2026-11-18): a PRESS basis must not carry over silently.
        self.basis_combo = QComboBox()
        self.basis_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.basis_combo.setMinimumContentsLength(28)
        self._fill_basis_combo()
        basis_browse = QPushButton("Browse…")
        basis_browse.clicked.connect(self._browse_basis)
        basis_row = QHBoxLayout()
        basis_row.addWidget(self.basis_combo, 1)
        basis_row.addWidget(basis_browse)
        form.addRow("Basis", basis_row)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 64)
        self.workers_spin.setValue(DEFAULT_WORKERS)
        self.workers_spin.setToolTip(
            "Concurrent LCModel fits. Each runs in its own scratch directory, so "
            "results do not depend on this — only wall clock does.\n\n"
            f"Defaults to this machine's {DEFAULT_WORKERS} cores. Measured on an "
            "M5 Pro (99 sub-voxels): 1 worker 192s, 6 workers 42s, 18 workers "
            "16s. Past the core count it flattens — 24 and 36 were both slightly "
            "slower than 18."
        )
        form.addRow("Workers", self.workers_spin)

        self.reuse_check = QCheckBox("Reuse fits already on disk")
        self.reuse_check.setChecked(False)
        self.reuse_check.setToolTip(
            "Skip sub-voxels already fitted — makes a re-run after a gate change "
            "or an interruption take seconds instead of minutes.\n\n"
            "OFF by default: a reused fit was produced by whatever recon "
            "settings were in force when it was written, so after a settings "
            "change it silently mixes conditions."
        )
        form.addRow(self.reuse_check)

        self.gates_label = QLabel("—")
        self.gates_label.setWordWrap(True)
        self.gates_label.setToolTip(
            "Gates come from the Segmentation tab so the two pages cannot "
            "disagree about which sub-voxels count. Change them there."
        )
        form.addRow("Gates", self.gates_label)
        return box

    @staticmethod
    def _spin(value, lo, hi, step) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(1)
        s.setValue(value)
        return s

    def _sync_enabled(self) -> None:
        """Grey out settings that belong to an unchecked option."""
        kirchner = self._spatial_items[self.spatial_combo.currentIndex()][1] == "kirchner"
        # The Kirchner target SRF replaces the Fermi window.
        self.fermi_check.setEnabled(not kirchner)
        for w in (self.fermi_diameter, self.fermi_transition, self.fermi_legacy):
            w.setEnabled(self.fermi_check.isChecked() and not kirchner)
        self.b0_source_combo.setEnabled(kirchner)
        # The reference applies to whichever ECC stage runs, so it is live
        # while any of them is on.
        self.ecc_reference.setEnabled(
            self.ecc_zf_check.isChecked() or self.ecc_check.isChecked()
            or self.ecc_per_coil_check.isChecked())
        poly = self._ecc_reference_items[self.ecc_reference.currentIndex()][1] in (
            "poly", "poly_eddy")
        per_coil = self._per_coil_reference_items[self.per_coil_reference.currentIndex()][1]
        self.per_coil_reference.setEnabled(self.ecc_per_coil_check.isChecked())
        self.ecc_poly_order.setEnabled(
            (poly and self.ecc_reference.isEnabled())
            or (per_coil.startswith("poly") and self.ecc_per_coil_check.isChecked()))
        if poly:
            # The polynomial model continues its fitted frequency: linear only.
            self.ecc_extrapolation.setCurrentText("linear")
        self.ecc_extrapolation.setEnabled(self.ecc_zf_check.isChecked() and not poly)

    # --- inputs ----------------------------------------------------------

    def _fill_basis_combo(self) -> None:
        from ..recon.cli import _default_basis, basis_dir, list_basis_sets

        default = _default_basis()
        self.basis_combo.clear()
        self.basis_combo.addItem(f"Default: {default.name}", "")
        self.basis_combo.setItemData(0, str(default), Qt.ToolTipRole)
        folder = basis_dir()
        for f in list_basis_sets(folder):
            if f.resolve() == default.resolve():
                continue
            self.basis_combo.addItem(f.name, str(f))
            self.basis_combo.setItemData(self.basis_combo.count() - 1, str(f), Qt.ToolTipRole)
        self.basis_combo.setToolTip(
            f"LCModel basis set. Listed: the .basis files in {folder} "
            f"(set ${'MRSI_BASIS_DIR'} to use another folder); Browse… picks one elsewhere.")
        self.basis_combo.setCurrentIndex(0)

    def _browse_basis(self) -> None:
        from ..recon.cli import basis_dir

        start = self.basis_path() or str(basis_dir())
        path, _ = QFileDialog.getOpenFileName(self, "LCModel basis set", start,
                                              "LCModel basis (*.basis *.BASIS);;All files (*)")
        if not path:
            return
        i = self.basis_combo.findData(path)
        if i < 0:
            self.basis_combo.addItem(Path(path).name, path)
            i = self.basis_combo.count() - 1
            self.basis_combo.setItemData(i, path, Qt.ToolTipRole)
        self.basis_combo.setCurrentIndex(i)

    def basis_path(self) -> str:
        """The chosen basis file, or ``""`` for the default."""
        return self.basis_combo.currentData() or ""

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Study directory",
                                                self.data_dir_edit.text().strip()
                                                or getattr(self, "browse_start", ""))
        if path:
            self.data_dir_edit.setText(path)

    #: What the single-voxel button does, shown when it is available.
    _SVS_TIP = ("Reconstruct and fit every single-voxel (SVS) series in this "
                "study: water-referenced coil combination, per-frame ECC, pure "
                "water subtraction, then the same LCModel basis and control as "
                "the MRSI.\n\nSegment the study first for tissue composition "
                "and panel E, exactly as the MRSI needs.")

    def _sync_svs(self) -> None:
        """Enable the single-voxel button, and say why when it is disabled.

        🔑 **A greyed button with no reason is a support question.** The usual
        cause is simply that this study has no single-voxel series — several
        do not, including the original ``mrsi_data/testcsi_test`` that the
        manual's examples use, where the SVS acquisitions live in a different
        copy of the study. The tooltip now names the directory it looked in.
        """
        data_dir = self.data_dir_edit.text().strip()
        found = self.has_single_voxels()
        self.svs_btn.setEnabled(found)
        self.svs_ecc_check.setEnabled(found)
        if found:
            self.svs_btn.setToolTip(self._SVS_TIP)
        elif not data_dir:
            self.svs_btn.setToolTip("Choose a study directory first.")
        else:
            self.svs_btn.setToolTip(
                f"No single-voxel (1x1) P-file or Siemens SVS DICOM in {data_dir}.\n\nThe MRSI "
                f"acquisition alone does not enable this: a study needs its own "
                f"SVS series, delivered as extra <exam>_<series>_*pfile.7 "
                f"directories beside the MRSI's.")

    def _discover(self) -> None:
        from ..io.config import detect_scan_id, effective_scan_id, discover_pfile
        from ..io.sources import enumerate_studies

        data_dir = Path(self.data_dir_edit.text().strip() or ".")
        # A multi-subject Flywheel dump (spectrowips) resolves to several studies;
        # show a picker instead of trying to read one. A single study (or scanner
        # export, or standard dir) is one entry and flows through as normal.
        studies = enumerate_studies(data_dir) if data_dir.is_dir() else []
        if len(studies) > 1:
            self._show_subject_picker(studies)
            return
        self._hide_subject_picker()
        # A Flywheel download / scanner export won't discover as a canonical study
        # until it is staged (on run); say what was recognised, and key the scan
        # id to the study label the way resolve_data_dir will.
        info = studies[0] if studies else None
        self.source_label.setText(info.summary() if info else "")
        self._populate_series(data_dir)
        # The scan id here is the BASE (series-less): Panel 1's one segmentation and
        # Panel 2's per-acquisition ids ({base}_{ident}) both hang off it. Never
        # suffix it with a series, or the segmentation cache splits per series.
        if self._scan_id_is_auto():
            from ..io.sources import base_scan_id
            self._set_auto_scan_id(base_scan_id(data_dir) or "")
        self._sync_svs()

    def _show_subject_picker(self, studies) -> None:
        """List the subjects in a multi-subject dump; the rest is cleared until
        one is chosen (choosing points the data dir at that subject/exam)."""
        self.subject_combo.blockSignals(True)
        self.subject_combo.clear()
        for s in studies:
            self.subject_combo.addItem(s.choice_label(), str(s.path))
        self.subject_combo.blockSignals(False)
        self.subject_combo.setVisible(True)
        self._subject_row_label.setVisible(True)
        self.source_label.setText(
            f"{len(studies)} studies in this folder — choose a subject")
        self.series_list.clear()
        self._set_series_row_visible(False)
        self.svs_btn.setEnabled(False)

    def _hide_subject_picker(self) -> None:
        self.subject_combo.setVisible(False)
        self._subject_row_label.setVisible(False)

    def _on_subject_chosen(self, index: int) -> None:
        path = self.subject_combo.itemData(index)
        if path:
            self.data_dir_edit.setText(path)   # -> _discover, now a single study

    def current_pfile(self):
        """The P-file for the first checked acquisition, for tabs needing geometry.

        Results validates the CSV's grid against the P-file, so it has to match
        the acquisition whose CSV is shown; a 15x11 CSV against a 9x11 geometry
        reports a shape mismatch that is really a wrong-P-file mismatch.
        """
        from ..io.config import discover_pfile

        data_dir = Path(self.data_dir_edit.text().strip() or ".")
        if not data_dir.is_dir():
            return None
        try:
            return discover_pfile(data_dir, series=self.current_series())
        except ValueError:
            return None

    def _populate_series(self, data_dir: Path) -> None:
        """List the study's MRSI acquisitions as a checkable list, all ticked.

        One row per acquisition (:func:`io.sources.mrsi_acquisitions`): a distinct
        series, or two passes of one series shown as ``N_1``/``N_2``. The row is
        hidden for a single-acquisition study (the normal case), which then runs
        exactly as before. Works pre-stage, so an unstaged scanner export /
        Flywheel download lists its MRSI instead of showing nothing.
        """
        from ..io.sources import mrsi_acquisitions

        try:
            acqs = mrsi_acquisitions(data_dir) if data_dir.is_dir() else []
        except Exception:
            acqs = []

        # Keep the tick state across a re-enumeration (touching another control
        # re-runs discovery); default every acquisition on for a fresh study.
        previous = set(self.checked_idents())
        fresh = self.series_list.count() == 0
        blocked, self._series_blocked = getattr(self, "_series_blocked", False), True
        self.series_list.clear()
        for ident, series in acqs:
            label = (f"series {ident}" if "_" not in ident
                     else f"series {series} · pass {ident.split('_')[1]}")
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, (ident, series))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            on = fresh or not previous or ident in previous
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.series_list.addItem(item)
        self._series_blocked = blocked

        several = len(acqs) > 1
        self.series_list.setVisible(several)
        self._set_series_row_visible(several)

    def acquisitions(self) -> list[tuple[str, int]]:
        """``(ident, series)`` for every listed acquisition, in order."""
        return [self.series_list.item(i).data(Qt.UserRole)
                for i in range(self.series_list.count())]

    def checked_idents(self) -> list[str]:
        """Idents of the ticked acquisitions (all, when the row is hidden)."""
        out = []
        for i in range(self.series_list.count()):
            it = self.series_list.item(i)
            if it.checkState() == Qt.Checked:
                out.append(it.data(Qt.UserRole)[0])
        return out

    def _set_series_row_visible(self, visible: bool) -> None:
        """Hide the LABEL too, not only the list.

        ⚠️ QFormLayout.addRow returns None in PySide6, so the label has to be
        found through labelForField; hiding only the field leaves an orphan
        caption beside empty space.
        """
        form = self.series_list.parentWidget()
        layout = form.layout() if form is not None else None
        if layout is None or not hasattr(layout, "labelForField"):
            return
        label = layout.labelForField(self.series_list)
        if label is not None:
            label.setVisible(visible)

    def current_series(self) -> int | None:
        """The first checked acquisition's series, or None for a single-MRSI study.

        Kept for the SVS path and P-file preview. A single-acquisition study
        returns None (no ``--series`` needed), exactly as the old dropdown did.
        """
        if self.series_list.count() < 2:
            return None
        for i in range(self.series_list.count()):
            it = self.series_list.item(i)
            if it.checkState() == Qt.Checked:
                return int(it.data(Qt.UserRole)[1])
        return None

    def _scan_id_is_auto(self) -> bool:
        """Has the user typed their own id, or is this still ours to manage?"""
        text = self.scan_id_edit.text().strip()
        return not text or text == self._auto_scan_id

    def _set_auto_scan_id(self, value: str) -> None:
        self._auto_scan_id = value
        self.scan_id_edit.setText(value)

    def _on_series_changed(self, *args) -> None:
        if getattr(self, "_series_blocked", False):
            return
        # The scan id is the BASE (series-less); per-acquisition ids {base}_{ident}
        # are built at run time, so ticking a box does not move the base.
        if self._scan_id_is_auto():
            from ..io.sources import base_scan_id

            data_dir = self.data_dir_edit.text().strip()
            if data_dir:
                self._set_auto_scan_id(base_scan_id(data_dir) or "")
        self._sync_svs()
        if self.series_changed_hook:
            self.series_changed_hook()

    # --- what this stage hands to the next -------------------------------

    def output_root(self) -> Path | None:
        """Where a run writes. Mirrors ``mrsi-recon``'s own default exactly.

        The Results page looks here for the study CSV, so the two must not
        disagree about the default — hence one implementation, shared.
        """
        from ..recon.cli import default_output_root

        chosen = self.out_dir_edit.text().strip()
        if chosen:
            return Path(chosen).expanduser()
        data_dir = self.data_dir_edit.text().strip()
        return default_output_root(Path(data_dir).expanduser()) if data_dir else None

    def csv_path(self) -> Path | None:
        """The study CSV the last run wrote, if it is there."""
        root, scan_id = self.output_root(), self.scan_id_edit.text().strip()
        if not root or not scan_id:
            return None
        path = root / f"{scan_id}_r_subcort.csv"
        return path if path.exists() else None

    def panel_c_path(self) -> Path | None:
        """Figure 2's panel C from the last run, if it was drawn.

        Resolved through the shared finder, so a study fitted before panel C was
        filed with the other panels is still found at the output root.
        """
        root, scan_id = self.output_root(), self.scan_id_edit.text().strip()
        if not root or not scan_id:
            return None
        from ..imaging.discover import detect_exam
        from ..imaging.render import find_panel_c

        data_dir = self.data_dir_edit.text().strip()
        exam = detect_exam(data_dir) if data_dir else None
        return find_panel_c(root, scan_id, exam)

    def settings(self) -> dict:
        """Current recon settings, flat — the form the manifest records."""
        return {
            "zerofill": self.zerofill_spin.value(),
            "fermi": self.fermi_check.isChecked(),
            "fermi_diameter": self.fermi_diameter.value(),
            "fermi_transition": self.fermi_transition.value(),
            "fermi_legacy": self.fermi_legacy.isChecked(),
            "ecc_zf": self.ecc_zf_check.isChecked(),
            "ecc": self.ecc_check.isChecked(),
            "ecc_extrapolation": self.ecc_extrapolation.currentText(),
            "ecc_reference": self._ecc_reference_items[
                self.ecc_reference.currentIndex()][1],
            "ecc_poly_order": self.ecc_poly_order.value(),
            "ecc_per_coil_reference": self._per_coil_reference_items[
                self.per_coil_reference.currentIndex()][1],
            "spatial": self._spatial_items[self.spatial_combo.currentIndex()][1],
            "b0_source": self._b0_source_items[self.b0_source_combo.currentIndex()][1],
            "prewhiten": self.prewhiten_check.isChecked(),
            "ecc_per_coil": self.ecc_per_coil_check.isChecked(),
            "ecc_lipid": self.ecc_lipid_check.isChecked(),
            "ecc_lipid_ratio": self.ecc_lipid_ratio.value(),
            "remove_water": self.remove_water_check.isChecked(),
            "gaba_nomm": self.gaba_nomm_check.isChecked(),
            "ratio_priors": self.ratio_priors_check.isChecked(),
            "workers": self.workers_spin.value(),
            "reuse": self.reuse_check.isChecked(),
        }

    def apply_settings(self, values: dict) -> None:
        """Populate the controls from a flat settings dict."""
        mapping = {
            "fermi": self.fermi_check, "fermi_legacy": self.fermi_legacy,
            "ecc_zf": self.ecc_zf_check, "ecc": self.ecc_check,
            "prewhiten": self.prewhiten_check, "reuse": self.reuse_check,
            "ecc_per_coil": self.ecc_per_coil_check,
            "ecc_lipid": self.ecc_lipid_check,
            "remove_water": self.remove_water_check,
            "gaba_nomm": self.gaba_nomm_check,
            "ratio_priors": self.ratio_priors_check,
        }
        for key, widget in mapping.items():
            if key in values:
                widget.setChecked(bool(values[key]))
        for key, widget in (("fermi_diameter", self.fermi_diameter),
                            ("fermi_transition", self.fermi_transition)):
            if key in values:
                widget.setValue(float(values[key]))
        if "workers" in values:
            self.workers_spin.setValue(int(values["workers"]))
        if values.get("ecc_poly_order"):
            self.ecc_poly_order.setValue(int(values["ecc_poly_order"]))
        if values.get("zerofill"):
            self.zerofill_spin.setValue(int(values["zerofill"]))
        if values.get("ecc_extrapolation"):
            self.ecc_extrapolation.setCurrentText(values["ecc_extrapolation"])
        for key, combo, items in (("spatial", self.spatial_combo, self._spatial_items),
                                  ("b0_source", self.b0_source_combo,
                                   self._b0_source_items)):
            for i, (_, value) in enumerate(items):
                if values.get(key) == value:
                    combo.setCurrentIndex(i)
        if values.get("ecc_per_coil_reference"):
            for i, (_, value) in enumerate(self._per_coil_reference_items):
                if value == values["ecc_per_coil_reference"]:
                    self.per_coil_reference.setCurrentIndex(i)
        if values.get("ecc_reference"):
            for i, (_, value) in enumerate(self._ecc_reference_items):
                if value == values["ecc_reference"]:
                    self.ecc_reference.setCurrentIndex(i)
        self._sync_enabled()

    # --- run -------------------------------------------------------------

    def build_argv(self, *, data_dir=None, pfile=None, scan_id=None,
                   out_dir=None) -> list[str]:
        """The `mrsi-recon` command line these controls describe.

        The tab drives the same CLI the terminal does, so a run is reproducible
        from what the manifest records — there is no second code path. The
        ``data_dir``/``pfile``/``scan_id`` overrides are for a multi-acquisition
        run, which points each fit at one staged P-file and its own scan id; the
        no-argument form is the single-acquisition case, unchanged.
        """
        argv = ["--data-dir", data_dir or self.data_dir_edit.text().strip()]
        if pfile is not None:
            argv += ["--pfile", str(pfile)]
        else:
            argv += self._series_argv()
        # ⚠️ A multi-acquisition run points --data-dir at the STAGED tree, so the
        # out-dir must be given explicitly — otherwise mrsi-recon would default it
        # to a sibling of the staged temp dir and lose the study's output root
        # (where the projection just wrote its region files).
        out_dir = out_dir or self.out_dir_edit.text().strip()
        if out_dir:
            argv += ["--out-dir", str(out_dir)]
        scan_id = scan_id or self.scan_id_edit.text().strip()
        if scan_id:
            argv += ["--scan-id", scan_id]
        if self.basis_path():
            argv += ["--basis", self.basis_path()]

        settings = self.settings()
        argv += ["--zerofill", str(settings["zerofill"])]
        if settings["spatial"] == "kirchner":
            # The one "water reference" combo governs every ECC stage, so on
            # this path it also sets the output / fine-grid ECC. Without this
            # the Kirchner path fell back to its brick default and a "smooth"
            # selection was silently ignored (RH, 2026-10-10: fits labelled
            # +brickecc).
            argv += ["--spatial", "kirchner", "--b0-source", settings["b0_source"],
                     "--od-ecc-reference", settings.get("ecc_reference", "brick")]
        if not settings["fermi"]:
            argv.append("--no-fermi")
        else:
            argv += ["--fermi-diameter", str(settings["fermi_diameter"]),
                     "--fermi-transition", str(settings["fermi_transition"])]
            if settings["fermi_legacy"]:
                argv.append("--fermi-legacy")
        if not settings["ecc_zf"]:
            argv.append("--no-ecc-zf")
        if settings["ecc"]:
            argv.append("--ecc")
        if settings["prewhiten"]:
            argv.append("--prewhiten")
        # Explicit both ways (like HSVD), so a run never depends on the CLI
        # default -- off since 2026-10-18, on before.
        argv.append("--ecc-per-coil" if settings.get("ecc_per_coil") else "--no-ecc-per-coil")
        if settings.get("ecc_lipid"):
            argv += ["--ecc-lipid-limit", str(settings["ecc_lipid_ratio"])]
        # The box speaks both ways, so a run never depends on the CLI default
        # (off since 2026-10-13; on 2026-09-24 to 10-13).
        argv.append("--remove-water" if settings.get("remove_water", False)
                    else "--no-remove-water")
        # Explicit both ways, like HSVD: the run never depends on the CLI default.
        argv += ["--gaba-fit", "nomm" if settings.get("gaba_nomm", False) else "default"]
        argv.append("--ratio-priors" if settings.get("ratio_priors", True) else "--no-ratio-priors")
        argv += ["--ecc-extrapolation", settings["ecc_extrapolation"],
                 "--ecc-reference", settings.get("ecc_reference", "brick"),
                 "--ecc-poly-order", str(settings.get("ecc_poly_order", 4)),
                 "--ecc-per-coil-reference", settings.get("ecc_per_coil_reference", "auto"),
                 "--workers", str(settings["workers"])]
        if settings["reuse"]:
            argv.append("--reuse")

        g = self.gates()
        argv += ["--tissue-threshold", str(g.tissue_threshold),
                 "--denom-crlb", str(g.denom_crlb_limit)]
        if g.metab_crlb_limit is not None:  # omitted means off, the default
            argv += ["--metab-crlb", str(g.metab_crlb_limit)]
        if g.gm_gate_enabled:
            argv += ["--gm-gate", "--gm-min", str(g.gm_min)]
        argv += self._quality_gate_argv(g)
        return argv

    @staticmethod
    def _quality_gate_argv(g) -> list[str]:
        """The fitted-spectrum gate flags; nothing for the CLI's own default."""
        argv = [] if g.quality_gate == "auto" else ["--quality-gate", g.quality_gate]
        if g.max_fwhm_ppm is not None:
            argv += ["--max-fwhm", str(g.max_fwhm_ppm)]
        if g.min_snr is not None:
            argv += ["--min-snr", str(g.min_snr)]
        return argv

    def _series_argv(self) -> list[str]:
        """``--series N`` when the study offers a choice, else nothing."""
        series = self.current_series()
        return ["--series", str(series)] if series is not None else []

    def build_svs_argv(self) -> list[str]:
        """The ``mrsi-svs`` command line these controls describe.

        Deliberately a *subset* of the fields: data dir, output root, scan id,
        basis, and this button's OWN per-coil ECC box. Fermi, prewhitening,
        workers and the lipid gate are k-space and grid concepts that a single
        voxel does not have, so passing them would imply a control that does
        not exist.

        ⚠️ The default SVS ECC references the acquired unsuppressed water
        coherently (no flag). :attr:`svs_ecc_check` only requests the LEGACY
        per-frame path for reproducing old numbers.
        """
        argv = ["--data-dir", self.data_dir_edit.text().strip()]
        if self.out_dir_edit.text().strip():
            argv += ["--out-dir", self.out_dir_edit.text().strip()]
        else:
            argv += ["--out-dir", str(self.output_root())]
        if self.scan_id_edit.text().strip():
            argv += ["--scan-id", self.scan_id_edit.text().strip()]
        if self.basis_path():
            argv += ["--basis", self.basis_path()]
        if self.svs_ecc_check.isChecked():
            argv.append("--ecc-per-frame")
        # HSVD water removal box is shared with the grid path (unchecked by default).
        if self.remove_water_check.isChecked():
            argv.append("--remove-water")
        # Shared with the grid path, explicit both ways.
        argv.append("--ratio-priors" if self.ratio_priors_check.isChecked() else "--no-ratio-priors")
        argv += self._quality_gate_argv(self.gates())
        return argv

    def has_single_voxels(self) -> bool:
        """Whether this study holds any single-voxel series."""
        data_dir = self.data_dir_edit.text().strip()
        if not data_dir:
            return False
        try:
            from ..svs.cli import discover_spf, discover_svs
            from ..io.sources import detect_study

            # SPF acquisitions run from this same button (RH), so a study that
            # holds only those must still enable it.
            if discover_svs(data_dir) or discover_spf(data_dir):
                return True
            # A Flywheel download / scanner export is not canonical until staged,
            # so its SVS series are invisible to discover_svs here. Enable the
            # button for a recognised source and let the run stage and find them.
            # A Siemens session holds its single voxels as MR Spectroscopy DICOM.
            return detect_study(data_dir).layout in ("flywheel", "scanner_export",
                                                     "siemens")
        except Exception as exc:
            # ⚠️ Do not let a real failure look like "this study has none".
            # Reading P-file headers can fail for its own reasons, and silently
            # returning False would present that as a study without SVS.
            self.svs_btn.setToolTip(
                f"Could not read the P-file headers in {data_dir}:\n"
                f"{type(exc).__name__}: {exc}")
            return False

    def run_svs(self) -> None:
        """Reconstruct and fit the single-voxel series."""
        self._start(self.build_svs_argv(), kind="svs")

    def run(self) -> None:
        if not self.data_dir_edit.text().strip():
            self.status.setText("Choose a study directory first.")
            return
        if self._thread is not None or self._jobs:
            return  # already running; the button is disabled, but be certain

        # No acquisition listed, or one with no segmentation to project: the
        # original single run. ⚠️ A single acquisition WITH a segmentation must
        # still be projected -- Anatomy runs --segment-only, so without the
        # project step no region files are ever written for it.
        n_acq = len(self.acquisitions())
        labels = self.labels_getter() if self.labels_getter else None
        if n_acq == 0 or (n_acq == 1 and labels is None):
            self._start(self.build_argv(), kind="recon")
            return

        self._run_acquisitions()

    def _run_acquisitions(self) -> None:
        """Fit the ticked MRSI acquisitions in turn, against Panel 1's segmentation.

        Per acquisition, two jobs: project Panel 1's labelled volume onto THIS
        acquisition's grid (``mrsi-segment --labels …``, reusing the one
        segmentation), then reconstruct + fit (``mrsi-recon --pfile …``). Each is
        keyed to ``{base}_{ident}`` so two passes of one series never collide; a
        single-acquisition study keeps the series-less ``{base}``, as it always has,
        and an acquisition already fitted keeps the name it was fitted under
        (:func:`~mrsi_pipeline.io.sources.acquisition_scan_id`).
        """
        checked = self.checked_idents()
        if not checked:
            self.status.setText("Tick at least one MRSI acquisition to fit.")
            return
        data_dir = self.data_dir_edit.text().strip()
        try:
            from ..io.sources import (acquisition_scan_id, resolve_data_dir,
                                      staged_mrsi_pfiles)

            _study, staged, _ = resolve_data_dir(data_dir)
            pmap = dict(staged_mrsi_pfiles(staged))
        except Exception as exc:  # staging can fail on a malformed source
            self.status.setText(f"Could not stage the study: {exc}")
            return

        labels = self.labels_getter() if self.labels_getter else None
        base = self.scan_id_edit.text().strip() or "scan"
        common = self.baseline_root_getter() if getattr(self, "baseline_root_getter", None) else None
        if common is not None and self.output_root() is not None:
            # Scratch: the MRSI mM anchor (session SVS tCr) is read from this tree,
            # so seed it from the common tree's single-voxel tables (web/jobs.py).
            from ..web.jobs import seed_svs_anchor
            seed_svs_anchor(base, Path(common), self.output_root())
        # One study output root for every acquisition, taken from the RAW study
        # dir (not the staged temp tree), so the region files and the fits land
        # together where Results looks for them.
        out_root = str(self.output_root()) if self.output_root() else None

        single = len(self.acquisitions()) == 1
        jobs: list = []
        for ident in checked:
            pfile = pmap.get(ident)
            if pfile is None:
                continue
            sid = acquisition_scan_id(base, ident, pfile, single=single,
                                      out_root=out_root)
            if labels is not None:
                jobs.append(("segment",
                             self._project_argv(staged, pfile, labels, sid, out_root),
                             ident, sid))
            jobs.append(("recon",
                         self.build_argv(data_dir=str(staged), pfile=pfile,
                                         scan_id=sid, out_dir=out_root),
                         ident, sid))
        if not jobs:
            self.status.setText("No MRSI acquisitions to fit.")
            return
        if labels is None:
            self.status.setText(
                "No segmentation yet — fitting without tissue ROIs. Run Panel 1 "
                "(Anatomy) first for the region join.")

        self._jobs = jobs
        self._jobs_total = sum(1 for j in jobs if j[0] == "recon")
        self._jobs_done = 0
        self.log.setPlainText("")
        self.run_btn.setEnabled(False)
        self.svs_btn.setEnabled(False)
        self.svs_ecc_check.setEnabled(False)
        self._run_next_job()

    def _project_argv(self, staged, pfile, labels, scan_id, out_root) -> list[str]:
        """`mrsi-segment` argv that projects the one labelled volume onto a grid.

        ``--labels`` skips FastSurfer entirely, so this is the cheap per-series
        projection; ``--pfile`` selects the exact acquisition and ``--scan-id``
        names its region files, all under the shared study output root.
        """
        argv = ["--data-dir", str(staged), "--pfile", str(pfile),
                "--labels", str(labels), "--scan-id", scan_id,
                # The fit's own grid, or the fractions land on other sub-voxels.
                "--zerofill", str(self.zerofill_spin.value())]
        if out_root:
            argv += ["--out-dir", str(out_root)]
        return argv

    def _run_next_job(self) -> None:
        if not self._jobs:
            self.run_btn.setEnabled(True)
            self.svs_btn.setEnabled(self.has_single_voxels())
            self.svs_ecc_check.setEnabled(self.has_single_voxels())
            self.progress.setValue(100)
            self.status.setText(
                f"Done — {self._jobs_total} acquisition"
                f"{'s' if self._jobs_total != 1 else ''} fitted.")
            self.refresh_reference()
            self.run_finished.emit(0)
            return
        kind, argv, ident, sid = self._jobs[0]
        stage = "projecting" if kind == "segment" else "reconstructing + fitting"
        self.status.setText(
            f"{ident} ({self._jobs_done + 1}/{self._jobs_total}): {stage}…")
        self.progress.setValue(0)
        self._thread = QThread(self)
        self._worker = _ReconWorker(argv, kind=kind)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_job_finished)
        self._thread.start()

    def _on_job_finished(self, code: int, log: str, error: str) -> None:
        self._thread.quit()
        self._thread.wait()
        self._thread.deleteLater()
        self._thread = None
        self._worker = None

        kind, _argv, ident, sid = self._jobs.pop(0)
        if log:
            self.log.appendPlainText(log.rstrip() + "\n")
        if error or code != 0:
            self._jobs = []
            self.run_btn.setEnabled(True)
            self.svs_btn.setEnabled(self.has_single_voxels())
            self.svs_ecc_check.setEnabled(self.has_single_voxels())
            msg = error or f"exit {code}"
            self.status.setText(f"{ident} failed: {msg}")
            QMessageBox.warning(self, "Reconstruction error",
                                f"{ident}: {msg}")
            self.run_finished.emit(code or 1)
            return
        if kind == "recon":
            self._jobs_done += 1
            self.acquisition_finished.emit(sid, 0)   # Panels 3/4 add this fit
        self._run_next_job()

    def segmentation_missing(self) -> str | None:
        """The output root that holds no region files yet, or None.

        Checked BEFORE the fits start. Without it the sequence is: fit for a
        minute or more, discover the ROI join cannot run, go to Anatomy, come
        back and fit again. The fits themselves do not need the segmentation --
        the gates and the join do -- so this asks rather than refuses.
        """
        data_dir = self.data_dir_edit.text().strip()
        if not data_dir:
            return None
        try:
            from ..io.config import detect_scan_id, effective_scan_id, discover_structure_tokens

            out = (self.out_dir_edit.text().strip() or str(self.output_root()))
            scan = (self.scan_id_edit.text().strip()
                    or detect_scan_id(Path(data_dir)) or "scan")
            if discover_structure_tokens(Path(data_dir), scan, Path(out)):
                return None
            return out
        except Exception:
            return None       # never block a run on this check failing

    def confirm_without_segmentation(self, out_dir: str) -> bool:
        """Ask before fitting a study that has not been segmented.

        ⚠️ Returns True unconditionally when the widget is not on screen. A
        modal dialog raised from a headless test blocks forever with nothing to
        click, which is exactly what happened the first time this was written --
        the suite stopped rather than failed. Interactive use is unaffected;
        programmatic use proceeds, which is the old behaviour.
        """
        if not self.isVisible():
            return True
        answer = QMessageBox.question(
            self, "No segmentation yet",
            f"No region files were found in {out_dir}.\n\n"
            "The sub-voxels will be fitted, but the tissue gates and the "
            "per-ROI join need a segmentation, so this run would stop at the "
            "study CSV and have to be repeated afterwards.\n\n"
            "Fit anyway?",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok,
            QMessageBox.StandardButton.Cancel)
        return answer == QMessageBox.StandardButton.Ok

    def _start(self, argv: list[str], *, kind: str) -> None:
        if not self.data_dir_edit.text().strip():
            self.status.setText("Choose a study directory first.")
            return
        if self._thread is not None:
            return

        missing = self.segmentation_missing() if kind == "recon" else None
        if missing is not None and not self.confirm_without_segmentation(missing):
            self.status.setText("Segment first (Anatomy tab), then fit.")
            return

        self.log.setPlainText("Running…")
        self.progress.setValue(0)
        self.status.setText("starting…")
        self.run_btn.setEnabled(False)
        self.svs_btn.setEnabled(False)
        self.svs_ecc_check.setEnabled(False)

        # The fit is minutes long, so it runs off the GUI thread: a frozen window
        # is indistinguishable from a hung one, and this tab's whole point is
        # watching a long job.
        self._thread = QThread(self)
        self._worker = _ReconWorker(argv, kind=kind)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._thread.start()

    def _on_progress(self, percent: int, stage: str) -> None:
        self.progress.setValue(percent)
        self.status.setText(stage)

    def _on_finished(self, code: int, log: str, error: str) -> None:
        self._thread.quit()
        self._thread.wait()
        self._thread.deleteLater()
        self._thread = None
        self._worker = None

        self.run_btn.setEnabled(True)
        self.svs_btn.setEnabled(self.has_single_voxels())
        self.svs_ecc_check.setEnabled(self.has_single_voxels())
        if log:
            self.log.setPlainText(log)
            self.log.verticalScrollBar().setValue(0)
        if error:
            self.status.setText(f"Error: {error}")
            self.run_finished.emit(code)
            QMessageBox.warning(self, "Reconstruction error", error)
            return
        self.progress.setValue(100 if code == 0 else self.progress.value())
        self.status.setText("Done." if code == 0 else f"Failed (exit {code}).")
        self.refresh_reference()          # the recon's anchor step re-applied it
        self.run_finished.emit(code)

    # --- reference comparison ------------------------------------------------

    def study_scans(self) -> list[str]:
        """This study's MRSI scans with regional results in the output root."""
        from ..io.config import detect_scan_id
        from ..quant.reference import study_scans
        root = self.output_root()
        if not root:
            return []
        base = self.scan_id_edit.text().strip()
        data_dir = self.data_dir_edit.text().strip()
        if not base and data_dir:
            base = detect_scan_id(Path(data_dir).expanduser()) or Path(data_dir).name
        return study_scans(root, base) if base else []

    def choose_reference(self) -> None:
        from ..quant.reference import apply_reference, clear_reference, current
        from .reference_panel import ReferenceDialog
        root, scans = self.output_root(), self.study_scans()
        if not root or not scans:
            QMessageBox.information(self, "Reference", "Fit this study first: no regional "
                                    "results for it in the output folder.")
            return
        dlg = ReferenceDialog(root, self, current=current(root, scans[0]))
        if not dlg.exec():
            return
        ref = dlg.choice()
        if ref is None:
            QMessageBox.warning(self, "Reference", "Choose a scan or a table.")
            return
        notes = []
        for scan in scans:
            try:
                notes.append(clear_reference(root, scan) if ref == "clear"
                             else apply_reference(root, scan, ref))
            except Exception as exc:  # noqa: BLE001 -- report, keep the tab usable
                notes.append(f"{scan}: {exc}")
        self.log.appendPlainText("\n".join(f"# {n}" for n in notes))
        self.refresh_reference()

    def refresh_reference(self) -> None:
        self.reference_panel.load(self.output_root(), self.study_scans())

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Refresh the gate summary: they may have changed on the other tab."""
        super().showEvent(event)
        self.gates_label.setText(self.gates_summary())


class _ReconWorker(QObject):
    """Runs :func:`mrsi_pipeline.recon.cli.main` on a worker thread.

    Output is captured rather than streamed: the CLI writes progress to stderr
    and the summary tables to stdout, and interleaving them into the pane while
    the bar is moving buys nothing over the final report.
    """

    progress = Signal(int, str)
    finished = Signal(int, str, str)  # exit code, log text, error text

    def __init__(self, argv: list[str], *, kind: str = "recon") -> None:
        self._kind = kind
        super().__init__()
        self._argv = argv

    def run(self) -> None:
        import contextlib
        import io

        if self._kind == "svs":
            from ..svs import cli
        elif self._kind == "segment":
            from ..cli import segment as cli
        else:
            from ..recon import cli

        out, err = io.StringIO(), io.StringIO()
        code, error = 0, ""
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                if self._kind == "svs":
                    # mrsi-svs has no progress callback: it is a handful of
                    # voxels, not 99 sub-voxels, so there is nothing to report
                    # between "started" and "done".
                    self.progress.emit(0, "reconstructing single voxels…")
                    code = cli.main(self._argv)
                else:
                    # recon and segment both take a progress callback.
                    code = cli.main(self._argv, progress=self._report)
        except SystemExit as exc:  # argparse and _config_for both use it
            # NoRegionFiles no longer reaches here — cli.run() handles it and
            # returns 0, so an unsegmented study finishes cleanly with a note
            # instead of raising a dialog over a completed fit.
            code, error = 2, str(exc) or "the recon exited early"
        except Exception as exc:  # surface it rather than killing the window
            code, error = 1, f"{type(exc).__name__}: {exc}"
        text = (err.getvalue() + "\n" + out.getvalue()).strip()
        self.finished.emit(int(code or 0), text, error)

    def _report(self, fraction: float, stage: str) -> None:
        self.progress.emit(int(round(100 * fraction)), stage)
