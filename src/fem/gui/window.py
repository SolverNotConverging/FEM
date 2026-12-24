"""Qt workbench for parameterised 3D FEM models."""

from dataclasses import replace
from functools import partial
from pathlib import Path

from PySide6 import QtWidgets as W
from PySide6.QtCore import QSignalBlocker, Qt, QSize, QTimer
from PySide6.QtGui import QAction

import fem
from fem.common.viewer import ResultViewer
from . import EXAMPLES, construction, editors, project as model
from .backends import LABELS
from .patch import lumped_patch_project, patch_project
from .circular import circular_project, dipole_project
from .mesh_panel import mesh_size_label
from .appearance import STYLE, icon
from .jobs import JobRunner
from .panels import Navigation, column, fill_table, table
from .port_editor import PortEditor
from .settings import SettingsPane
from .viewport import Viewport


_MODEL, _MESH, _SECTION, _RESULT, _CODE, _MODES = range(6)
_RIBBONS = {
    "Home": "new open save | undo redo | parameter material place | mesh solve stop | result python",
    "Materials": "materials material | edit_material delete_material",
    "Geometry": "block cylinder sphere | plane rectangle circle polygon sheet extrude layer | translate rotate | unite subtract intersect | history",
    "Physics": "solver domain | port lumped modes",
    "Mesh": "settings mesh stop | exterior section | final",
    "Study": "study sweep | solve stop",
    "Results": "result | network | farfield polar | final",
    "View": "fit fitparts | iso x y z | model exterior section | code",
}


class Workbench(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setStyleSheet(STYLE)
        self.setWindowIcon(icon("brick"))
        screen = self.screen().availableGeometry()
        self.resize(min(1400, screen.width() - 32), min(920, screen.height() - 56))
        self.path = None
        self.project = self.saved = None
        self.past, self.future = [], []
        self.hidden = set()
        self.drawing = None
        self.editor = None
        self.pending = False
        self._previewed = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._preview_edit)
        self.active_material = ""
        self.active_plane = self.active_profile = ""
        self.selected_face = ("", "")
        self.mesh = None
        self.final_mesh = None
        self.results = []
        self.viewer = None
        self.mode_viewer = self.mode_result = self.mode_project = None
        self.viewing_path = self.result_project = None
        self.runner = JobRunner(self)
        self.runner.finished.connect(self._finished)
        self.runner.cancelled.connect(lambda: self._idle("Job cancelled."))
        self.runner.failed.connect(self._failed)
        self.runner.message.connect(self.log_message)

        workspace = W.QWidget()
        workspace.setObjectName("workspace")
        self.setCentralWidget(workspace)
        layout = column(workspace)
        self._build_actions()
        self._build_ribbon(layout)
        split = W.QSplitter()
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        self.nav = Navigation()
        self.nav.setMinimumWidth(172)
        self.nav.edited.connect(self.edit)
        self.nav.selection.connect(self.highlight)
        self.nav.material_selected.connect(self.choose_material)
        self.nav.tree.itemClicked.connect(self._inspect_node)
        self.nav.visibility.connect(self.toggle_visible)
        self.nav.tree.customContextMenuRequested.connect(self._context_menu)
        split.addWidget(self.nav)
        self.settings = SettingsPane(self.actions_by_key)
        self.settings.material_changed.connect(self.choose_material)
        self.settings.study_mesh_changed.connect(self._choose_mesh)
        self.settings.backend_changed.connect(self._choose_backend)
        self.settings.port_selected.connect(partial(self.edit, "ports"))
        self.mesh_panel = self.settings.mesh
        self.mesh_panel.build_requested.connect(self._build_mesh)
        self.mesh_panel.choose_requested.connect(self._choose_mesh)
        self.mesh_panel.inspect_requested.connect(self._inspect_mesh)
        self.mesh_panel.removed.connect(self._mesh_nodes)
        split.addWidget(self.settings)
        right = W.QSplitter(Qt.Orientation.Vertical)
        right.setChildrenCollapsible(False)
        split.addWidget(right)
        split.setStretchFactor(2, 1)
        split.setSizes([253, 306, 830])
        self._build_views(right)
        self._build_tables(right)
        right.setStretchFactor(0, 1)
        right.setSizes([590, 195])
        self.stats = W.QLabel()
        self.stats.setTextFormat(Qt.TextFormat.PlainText)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(120)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.cancel_button = W.QToolButton()
        self.cancel_button.setDefaultAction(self.actions_by_key["stop"])
        self.cancel_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.statusBar().addPermanentWidget(self.cancel_button)
        self.statusBar().addPermanentWidget(self.stats)
        self.new()
        QTimer.singleShot(0, self._frame_model)

    def _frame_model(self):
        s = self.project.settings
        if s.auto_domain or self.project.profiles:
            self.viewport.fit_solids()
        else:
            self.viewport.fit()

    def _build_actions(self):
        self.actions_by_key = {}

        def action(key, title, callback, shortcut=None, symbol=None):
            item = QAction(icon(symbol or key), title, self)
            item.setObjectName(key)
            if shortcut:
                item.setShortcut(shortcut)
            item.triggered.connect(
                lambda: self._attempt(callback) if self._commit_input() else None
            )
            self.addAction(item)
            self.actions_by_key[key] = item

        action("new", "New antenna", self.new, "Ctrl+N")
        action("open", "Open…", self.open_file, "Ctrl+O")
        action("save", "Save", self.save, "Ctrl+S")
        action("saveas", "Save project as…", partial(self.save, True), "Ctrl+Shift+S", "save")
        action("guide", "Two-port waveguide", partial(self.new, "guide"), symbol="port")
        action("circular", "Circular waveguide", partial(self.new, "circular"), symbol="cylinder")
        action("radiator", "Open-ended waveguide", partial(self.new, "radiator"), symbol="cylinder")
        action("dipole", "Round-wire dipole", partial(self.new, "dipole"), symbol="lumped")
        action("patch", "Microstrip-fed patch", partial(self.new, "patch"), symbol="layer")
        action(
            "lumped_patch", "Lumped-fed patch", partial(self.new, "lumped_patch"), symbol="lumped"
        )
        action("exit", "Exit", self.close, "Ctrl+Q", "x")
        action("python", "Export Python…", self.export, "Ctrl+Shift+E")
        action("undo", "Undo", self.undo, "Ctrl+Z")
        action("redo", "Redo", self.redo, "Ctrl+Y")
        action("edit", "Properties", self.edit_selected, "F4")
        action("delete", "Delete", self.delete_selected)
        action("parameter", "Add parameter", partial(self.edit, "parameters"))
        action("material", "Add material", partial(self.edit, "materials"))
        action("materials", "Materials", self._materials, symbol="material")
        action(
            "edit_material",
            "Edit material",
            partial(self._active_material_action, False),
            symbol="edit",
        )
        action(
            "delete_material",
            "Delete material",
            partial(self._active_material_action, True),
            symbol="delete",
        )
        action("place", "Place object", self._overview, symbol="material")
        action("port", "Waveguide port", partial(self.edit, "ports", None, "Waveguide"))
        action("lumped", "Lumped port", partial(self.edit, "ports", None, "Lumped"))
        action("modes", "Port modes", self._calculate_modes, symbol="monitor")
        action("plane", "Work plane", partial(self.edit, "planes"))
        for name in ("Rectangle", "Circle", "Polygon"):
            action(name.lower(), name, partial(self.edit, "profiles", None, name))
        action("extrude", "Extrude", partial(self.edit, "features", None, "Extrude"))
        action("sheet", "Sheet", partial(self.edit, "features", None, "Sheet"))
        self.actions_by_key["sheet"].setToolTip(
            "Place a two-sided conductor from a work-plane profile. For a rectangle, "
            "you can also use a Block with one zero size."
        )
        action("layer", "Add layer", partial(self.edit, "features", None, "Layer"))
        action("faces", "Pick face", self._face_mode)
        self.actions_by_key["faces"].setCheckable(True)
        action("boundary", "Override face impedance", partial(self.edit, "boundaries"))
        action("sweep", "Frequency sweep", partial(self.edit, "solver", None, "Sweep"))
        action("history", "History", lambda: self.lists.setCurrentIndex(1))
        action("drawbrick", "Draw brick", partial(self._start_drawing, "Brick"))
        action("drawcylinder", "Draw cylinder", partial(self._start_drawing, "Cylinder"))
        action("escape", "Cancel drawing", self._cancel_drawing, "Esc", "x")
        action("cancel", "Cancel edit", self._cancel_editor, "Esc", "x")
        for name in (*editors.FIELDS, *editors.BOOLEANS):
            action(
                name.lower(),
                name,
                partial(self.edit, "features", None, name),
                symbol="brick" if name == "Block" else None,
            )
        action("domain", "PML", partial(self.edit, "domain"), symbol="pml")
        self.actions_by_key["domain"].setToolTip(
            "Inspect the exterior PML and far-field monitor or set the gap and thickness."
        )
        action("settings", "Compare meshes", partial(self.edit, "mesh"))
        action("mesh", "Build mesh", partial(self.run, False), "F6")
        action("solver", "Physics settings", partial(self.edit, "solver"))
        action("study", "Study settings", self._study, symbol="solver")
        action("solve", "Compute", partial(self.run, True), "F5")
        action("stop", "Stop", self.runner.cancel)
        action("result", "Open results…", partial(self.open_file, True))
        action("network", "S-parameters", partial(self._show_result, "network"), symbol="result")
        action("farfield", "3D far field", partial(self._show_result, "farfield"))
        action("polar", "1D polar cut", partial(self._show_result, "polar"))
        action("final", "Final mesh", lambda: self._show_mesh(self.final_mesh), symbol="mesh")
        action("fit", "Fit view", lambda: self.viewport.fit(), "Ctrl+0")
        action("fitparts", "Fit solids", lambda: self.viewport.fit_solids(), "Ctrl+1", "brick")
        action("model", "3D model", lambda: self.views.setCurrentIndex(_MODEL), symbol="brick")
        action("section", "2D section", lambda: self.views.setCurrentIndex(_SECTION))
        action("exterior", "3D mesh", lambda: self.views.setCurrentIndex(_MESH), symbol="mesh")
        action("code", "Show Python", lambda: self.views.setCurrentIndex(_CODE), symbol="python")
        for key in ("iso", "x", "y", "z"):
            action(
                key,
                "Isometric" if key == "iso" else key.upper() + " view",
                lambda axis=key: self.viewport.orient(axis),
                symbol="domain" if key == "iso" else key,
            )

    def _build_ribbon(self, layout):
        head = W.QFrame()
        head.setObjectName("header")
        row = W.QHBoxLayout(head)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        brand = W.QLabel("FEM")
        brand.setObjectName("brand")
        row.addWidget(brand)
        file = W.QToolButton()
        file.setObjectName("file")
        file.setText("File")
        menu = W.QMenu(file)
        entries = (
            "new",
            "open",
            "save",
            "saveas",
            "|",
            *EXAMPLES,
            "|",
            "python",
            "result",
            "|",
            "exit",
        )
        for key in entries:
            if key == "|":
                menu.addSeparator()
            else:
                menu.addAction(self.actions_by_key[key])
        file.setMenu(menu)
        file.setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        row.addWidget(file)
        self.ribbon = W.QTabBar()
        self.ribbon.setExpanding(False)
        self.ribbon.setObjectName("ribbon")
        self.ribbon.setDrawBase(False)
        for name in _RIBBONS:
            self.ribbon.addTab(name)
        row.addWidget(self.ribbon, 1)
        self.subtitle = W.QLabel("3D   /   Antenna")
        self.subtitle.setObjectName("subtitle")
        row.addWidget(self.subtitle)
        layout.addWidget(head)
        toolbar = W.QToolBar()
        toolbar.setIconSize(QSize(24, 24))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        layout.addWidget(toolbar)

        def populate(index):
            toolbar.clear()
            for key in _RIBBONS[self.ribbon.tabText(index)].split():
                if key == "|":
                    toolbar.addSeparator()
                else:
                    toolbar.addAction(self.actions_by_key[key])
            if self.ribbon.tabText(index) == "Geometry":
                toolbar.addSeparator()
                for label, keys in (
                    ("Faces", ("faces", "boundary")),
                    ("Grid tools", ("drawbrick", "drawcylinder", "brick")),
                ):
                    more = W.QToolButton()
                    more.setText(label)
                    more.setIcon(icon(keys[0]))
                    more.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                    more.setPopupMode(W.QToolButton.InstantPopup)
                    menu = W.QMenu(more)
                    for key in keys:
                        menu.addAction(self.actions_by_key[key])
                    more.setMenu(menu)
                    toolbar.addWidget(more)
            if self.project and not self.pending and not self.runner.busy and not self.drawing:
                name = self.ribbon.tabText(index)
                if name == "Mesh":
                    self._mesh_page()
                elif name == "Study":
                    self._study()
                elif name == "Materials":
                    self._materials()
                elif name in ("Geometry", "Home"):
                    self._overview()
                elif name == "Physics":
                    self.edit("solver")
                elif name == "Results":
                    self._results_page()

        self.ribbon.currentChanged.connect(populate)
        populate(0)

    def _build_views(self, right):
        view = W.QWidget()
        layout = column(view)
        self.stack = W.QStackedWidget()
        bar = W.QFrame()
        bar.setObjectName("graphicsBar")
        tools = W.QHBoxLayout(bar)
        tools.setContentsMargins(9, 1, 5, 1)
        tools.setSpacing(2)
        self.area_name = W.QLabel("Graphics")
        self.area_name.setStyleSheet("font-weight:600;color:#294b68;")
        tools.addWidget(self.area_name)
        tools.addStretch()
        self.mesh_label = W.QLabel()
        self.mesh_label.setTextFormat(Qt.TextFormat.PlainText)
        self.mesh_label.setObjectName("hint")
        tools.addWidget(self.mesh_label)
        self.full_domain = W.QCheckBox("Full domain")
        self.full_domain.setToolTip(
            "Show the exterior mesh of the entire physical domain, including the surrounding air."
        )
        self.full_domain.toggled.connect(self._mesh_extent_changed)
        self.full_domain.hide()
        tools.addWidget(self.full_domain)
        tools.addSpacing(10)
        for key in ("fit", "fitparts", "iso", "x", "y", "z"):
            button = W.QToolButton()
            button.setDefaultAction(self.actions_by_key[key])
            tools.addWidget(button)
        layout.addWidget(bar)
        self.cut_controls = W.QFrame()
        cuts = W.QHBoxLayout(self.cut_controls)
        cuts.setContentsMargins(10, 3, 10, 3)
        cuts.addWidget(W.QLabel("Section"))
        self.plane = W.QComboBox()
        for label, axis in (("XZ", "y"), ("XY", "z"), ("YZ", "x")):
            self.plane.addItem(label, axis)
        cuts.addWidget(self.plane)
        self.depth = W.QSlider(Qt.Horizontal)
        self.depth.setRange(0, 100)
        self.depth.setValue(50)
        self.depth.setTracking(False)
        cuts.addWidget(self.depth, 1)
        self._cut_fraction = 0.5
        self.depth_label = W.QLabel()
        cuts.addWidget(self.depth_label)
        self.depth_mm = W.QDoubleSpinBox()
        self.depth_mm.setDecimals(6)
        self.depth_mm.setSuffix(" mm")
        self.depth_mm.setKeyboardTracking(False)
        self.depth_mm.setSingleStep(0.1)
        self.depth_mm.setToolTip("Type the section coordinate in millimetres.")
        cuts.addWidget(self.depth_mm)
        self.depth_mm.valueChanged.connect(self._coordinate_changed)
        self.depth.sliderMoved.connect(self._slice_location)
        self.plane.currentIndexChanged.connect(lambda: self._section_changed())
        self.depth.valueChanged.connect(self._section_changed)
        self.cut_controls.hide()
        layout.addWidget(self.cut_controls)
        self.viewport = Viewport()
        self.viewport.picked.connect(self._pick_feature)
        self.viewport.face_picked.connect(self._face_picked)
        self.viewport.base_picked.connect(self._picked, Qt.ConnectionType.QueuedConnection)
        self.viewport.pick_cancelled.connect(self._cancel_drawing)
        drawing_row = W.QHBoxLayout()
        self.pick_hint = W.QLabel()
        self.pick_hint.setObjectName("panelTitle")
        self.pick_hint.setWordWrap(True)
        drawing_row.addWidget(self.pick_hint, 1)
        self.cancel_pick = W.QToolButton()
        self.cancel_pick.setDefaultAction(self.actions_by_key["escape"])
        self.cancel_pick.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        drawing_row.addWidget(self.cancel_pick)
        layout.addLayout(drawing_row)
        self.stack.addWidget(self.viewport)
        self.results_area = W.QScrollArea()
        self.results_area.setWidgetResizable(True)
        self.stack.addWidget(self.results_area)
        self.code = W.QPlainTextEdit()
        self.code.setObjectName("code")
        self.code.setReadOnly(True)
        self.code.setLineWrapMode(W.QPlainTextEdit.LineWrapMode.NoWrap)
        self.stack.addWidget(self.code)
        self.mode_area = W.QScrollArea()
        self.mode_area.setWidgetResizable(True)
        self.stack.addWidget(self.mode_area)
        self.use_mode = W.QPushButton("Use mode")
        self.use_mode.clicked.connect(self._use_mode)
        self.use_mode.hide()
        tools.addWidget(self.use_mode)
        self.save_modes = W.QPushButton("Save modes…")
        self.save_modes.clicked.connect(lambda: self._attempt(self._save_modes))
        self.save_modes.hide()
        tools.addWidget(self.save_modes)
        layout.addWidget(self.stack, 1)
        row = W.QHBoxLayout()
        self.views = W.QTabBar()
        self.views.setDrawBase(False)
        for tab in ("3D Model", "3D Mesh", "2D Section", "Results", "Python", "Port Modes"):
            self.views.addTab(tab)
        self.views.setTabVisible(_MODES, False)
        self.views.currentChanged.connect(self._view)
        self.views.setExpanding(False)
        row.addWidget(self.views, 1)
        layout.addLayout(row)
        right.addWidget(view)

    def _build_tables(self, right):
        lower = W.QSplitter()
        self.lists = W.QTabWidget()
        self.parameters = table(["Name", "Expression", "Value"])
        self.parameters.setToolTip(
            "Double-click an expression to edit it. Values use the display units of each field."
        )
        self.parameters.itemChanged.connect(self._parameter_change)
        self.history = table(["Step", "Operation", "Material", "Inputs"])
        self.history.cellDoubleClicked.connect(lambda i, j: self.edit("features", i))
        self.history.cellClicked.connect(lambda i, j: self.nav.pick(self.project.features[i].name))
        self.history.setContextMenuPolicy(Qt.CustomContextMenu)
        self.history.customContextMenuRequested.connect(self._history_menu)
        self.lists.addTab(self.parameters, "Parameters")
        self.lists.addTab(self.history, "History")
        corner = W.QWidget()
        buttons = W.QHBoxLayout(corner)
        buttons.setContentsMargins(0, 0, 3, 0)
        buttons.setSpacing(0)
        for key, slot in (
            ("parameter", partial(self.edit, "parameters")),
            ("edit", lambda: self._table_action(False)),
            ("delete", lambda: self._table_action(True)),
        ):
            button = W.QToolButton()
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setIcon(icon(key))
            button.setToolTip(
                "Add parameter" if key == "parameter" else self.actions_by_key[key].text()
            )
            button.clicked.connect(lambda checked=False, fn=slot: self._attempt(fn))
            buttons.addWidget(button)
        self.lists.setCornerWidget(corner)
        lower.addWidget(self.lists)
        log_panel = W.QFrame()
        log_panel.setObjectName("panel")
        panel = column(log_panel)
        label = W.QLabel("Messages")
        label.setObjectName("panelTitle")
        panel.addWidget(label)
        self.messages = W.QPlainTextEdit()
        self.messages.setObjectName("log")
        self.messages.setMaximumBlockCount(1500)
        self.messages.setReadOnly(True)
        panel.addWidget(self.messages)
        lower.addWidget(log_panel)
        lower.setSizes([650, 440])
        right.addWidget(lower)

    def _attempt(self, callback):
        try:
            return callback()
        except Exception as exc:
            self._error(str(exc))

    def _commit_input(self):
        # A shortcut can arrive before Qt has committed a table editor on focus loss.
        self._input_valid = True
        if self.parameters.state() == W.QAbstractItemView.State.EditingState:
            self.parameters.setFocus()
        return self._input_valid

    def _error(self, text):
        self.log_message(text)
        box = W.QMessageBox(W.QMessageBox.Icon.Warning, "FEM", "", parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.exec()

    def log_message(self, text):
        self.messages.appendPlainText(text)
        self.statusBar().showMessage(text.splitlines()[0][:110] if text else "", 6000)

    def _view(self, index):
        if index != _MODEL and self.actions_by_key["faces"].isChecked():
            self._clear_face()
        self.cut_controls.setVisible(index == _SECTION)
        self.full_domain.setVisible(index == _MESH and self.viewport.has_object_mesh)
        self.area_name.setText(
            {_CODE: "Python", _RESULT: "Results", _MODES: "Port modes"}.get(index, "Graphics")
        )
        self.save_modes.setVisible(index == _MODES)
        if index != _RESULT and self.viewer:
            self.viewer._pause()
        if index != _MODES and self.mode_viewer:
            self.mode_viewer._pause()
        self.stack.setCurrentIndex({_RESULT: 1, _CODE: 2, _MODES: 3}.get(index, 0))
        if index == _MODEL:
            self.viewport.show_model()
        elif index in (_MESH, _SECTION):
            try:
                if index == _SECTION:
                    self._slice_location(100 * self._cut_fraction)
                self.viewport.show_mesh(
                    section=index == _SECTION,
                    normal=self.plane.currentData(),
                    fraction=self._cut_fraction,
                    full_domain=self.full_domain.isChecked(),
                )
            except Exception as exc:
                self.views.setCurrentIndex(_MODEL)
                self.log_message(str(exc))
        self._enable()

    def _mesh_extent_changed(self):
        if self.views.currentIndex() == _MESH:
            self._view(_MESH)

    def _slice_location(self, fraction):
        if self.mesh:
            lo, hi = self._mesh_limits["xyz".index(self.plane.currentData())]
            value = lo + (hi - lo) * fraction / 100
            self.depth_label.setText(f"{self.plane.currentData()} =")
            with QSignalBlocker(self.depth_mm):
                self.depth_mm.setRange(lo, hi)
                self.depth_mm.setValue(value)

    def _coordinate_changed(self, value):
        if self.mesh:
            lo, hi = self._mesh_limits["xyz".index(self.plane.currentData())]
            self._cut_fraction = min(1, max(0, (value - lo) / (hi - lo)))
            with QSignalBlocker(self.depth):
                self.depth.setValue(round(self._cut_fraction * 100))
            self._section_changed()

    def _section_changed(self, percent=None):
        if percent is not None:
            self._cut_fraction = percent / 100
        if self.views.currentIndex() == _SECTION:
            self._view(_SECTION)

    def _caption(self):
        text = ""
        if self.mode_result and self.views.currentIndex() == _MODES:
            modes = self.mode_result.port_modes
            text = f"{self.mode_result.port}   ·   {len(modes)} modes"
            if modes.metadata.get("port_microstrip"):
                text += "   ·   Microstrip"
            elif modes.metadata.get("port_has_backing") is False:
                text += "   ·   Open end"
        elif self.viewer and self.views.currentIndex() == _RESULT:
            if self.result_project is None:
                state = "Saved archive"
            elif self.project != self.result_project:
                state = "Previous model"
            else:
                state = "Current run"
            text = state + "   ·   " + self.viewing_path.name
        elif self.mesh and self.views.currentIndex() in (_MESH, _SECTION):
            state = (
                "Final mesh"
                if self.mesh.output
                else "Study mesh"
                if self.mesh is self.mesh_panel.active
                else "Preview"
            )
            text = f"{state}   ·   {len(self.mesh.elements):,} tetrahedra"
        elif self.views.currentIndex() == _MODEL:
            if self._previewed:
                text = f"Preview   ·   {self.editor.apply.text()} to confirm"
            elif isinstance(self.editor, editors.PmlEditor):
                text = "Radiation boundaries"
            else:
                text = (
                    f"Placement material   ·   {self.active_material}"
                    if self.active_material
                    else "Choose a material"
                )
        self.mesh_label.setText(
            self.mesh_label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 251)
        )

    def _enable(self):
        busy = self.runner.busy
        for key, act in self.actions_by_key.items():
            enabled = not busy or key in (
                "exit",
                "save",
                "saveas",
                "python",
                "code",
                "result",
                "model",
                "fit",
                "iso",
                "x",
                "y",
                "z",
                "section",
                "exterior",
            )
            if key in ("fit", "iso", "x", "y", "z"):
                enabled = self.views.currentIndex() in (_MODEL, _SECTION, _MESH)
            elif key == "fitparts":
                enabled = self.views.currentIndex() == _MODEL
            elif key in ("section", "exterior"):
                enabled = self.mesh is not None
            elif key == "final":
                enabled = enabled and self.final_mesh is not None
            elif key in ("edit_material", "delete_material"):
                enabled = enabled and self._active_material_index() is not None
                if key == "delete_material":
                    enabled = enabled and not self.settings.material_in_use
            elif key in ("network", "farfield", "polar"):
                target = "S-parameters" if key == "network" else "Directivity"
                enabled = (
                    enabled
                    and self.viewer is not None
                    and self.viewer._component.findText(target) >= 0
                )
            elif key == "stop":
                enabled = busy
            elif key == "undo":
                enabled = enabled and bool(self.past)
            elif key == "redo":
                enabled = enabled and bool(self.future)
            elif key == "modes":
                enabled = enabled and any(p.kind == "Waveguide" for p in self.project.ports)
            elif key in ("rectangle", "circle", "polygon"):
                enabled = enabled and bool(self.active_material and self.project.planes)
            elif key in ("extrude", "sheet"):
                enabled = enabled and bool(self.project.profiles)
            elif key == "layer":
                enabled = enabled and any(f.kind == "Extrude" for f in self.project.features)
            elif key in ("block", "brick", "cylinder", "sphere", "drawbrick", "drawcylinder"):
                enabled = enabled and bool(self.active_material)
            elif key in ("translate", "rotate", "unite", "subtract", "intersect"):
                solids = sum(
                    not isinstance(self.resolved.shapes[name], fem.shapes.Sheet)
                    for name in self.resolved.roots
                )
                enabled = enabled and solids >= (1 if key in ("translate", "rotate") else 2)
            if self.drawing:
                enabled = key == "escape"
            elif key == "cancel":
                enabled = not busy and self.editor is not None
            elif self.pending:
                enabled = enabled and key in ("fit", "fitparts", "iso", "x", "y", "z", "stop")
            else:
                enabled = enabled and key != "escape"
            act.setEnabled(enabled)
        locked = self.pending or bool(self.drawing)
        self.nav.setEnabled(not locked)
        mode_preview = self.mode_viewer is not None and isinstance(self.editor, PortEditor)
        self.views.setEnabled(not locked or mode_preview)
        self.lists.setEnabled(not busy and not locked)
        self.settings.setEnabled(not busy and not self.drawing)
        self.pick_hint.setVisible(bool(self.drawing))
        self.cancel_pick.setVisible(bool(self.drawing))
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self._mode_button()
        self.views.setTabEnabled(_RESULT, self.viewer is not None and not locked)
        self.views.setTabEnabled(_CODE, not locked)
        for tab in (_MESH, _SECTION):
            self.views.setTabEnabled(tab, self.mesh is not None and not locked)
        self._caption()

    def _title(self):
        name = self.path.name if self.path else self.template_name
        self.setWindowTitle(f"{name}{' *' if self.project != self.saved else ''} — FEM Antenna")
        backend = self.project.settings.backend
        self.stats.setText(f"{LABELS.get(backend, backend)}     |     mm    GHz    °")

    def _refresh(self):
        self._title()
        self.nav.refresh(self.project, self.resolved, self.hidden, self.results)
        self._mesh_nodes()
        self.choose_material(self.active_material)
        self._parameters()
        fill_table(
            self.history,
            [
                (
                    f.name,
                    f.kind,
                    f.material,
                    ", ".join(x for x in (f.profile, f.support, *f.inputs) if x),
                )
                for f in self.project.features
            ],
        )
        self.code.setPlainText(model.python_source(self.project))
        self.mesh_label.setText("")
        self._enable()

    def _parameters(self):
        fill_table(
            self.parameters,
            [
                (p.name, p.expression, f"{self.resolved.parameters[p.name]:.8g}")
                for p in self.project.parameters
            ],
            editable=(0, 1),
        )

    def _install(self, project, title, path=None):
        resolved = model.validate(project)
        self._dismiss_editor()
        self._release_modes()
        self.viewport.set_model(project, resolved)
        self.viewport.reset_visibility()
        self.viewport.orient("iso")
        self.hidden.clear()
        self.project = self.saved = project
        self.resolved = resolved
        self.active_plane = project.planes[-1].name if project.planes else ""
        self.active_profile = project.profiles[-1].name if project.profiles else ""
        self._clear_face()
        allowed = set(model.material_names(project))
        self.active_material = next(
            (m.name for m in project.materials if m.name in allowed),
            project.features[-1].material if project.features else "",
        )
        self.mesh_panel.reset(project, resolved)
        self.settings.show_page(self.settings.overview)
        self.path, self.template_name = path, title
        self.past.clear()
        self.future.clear()
        self.mesh = None
        self.final_mesh = None
        with QSignalBlocker(self.full_domain):
            self.full_domain.setChecked(False)
        self._release_result()
        self.results.clear()
        self.views.setCurrentIndex(_MODEL)
        self._frame_model()
        self.nav.search.clear()
        self.lists.setCurrentIndex(0)
        self.ribbon.setCurrentIndex(0)
        self._refresh()
        self.messages.clear()
        self.log_message(f"Opened {title}.")

    def change(self, project, description, *, record=True):
        if self.runner.busy:
            raise ValueError("Stop the active job before editing the model.")
        if project == self.project:
            return
        resolved = model.validate(project)
        # Only initial mesh controls and study-only changes preserve the other
        # candidate grids. Geometry, material, port or physics edits invalidate them.
        s = project.settings
        compatible = project == replace(
            self.project,
            settings=replace(
                self.project.settings,
                size=s.size,
                order=s.order,
                geometry_order=s.geometry_order,
                refinements=s.refinements,
                modes=s.modes,
                backend=s.backend,
            ),
        )
        self.viewport.set_model(project, resolved)
        if project != self.mode_project:
            self._release_modes()
        self._dismiss_editor()
        if record:
            self.past.append((self.project, description))
            self.future.clear()
        self.project, self.resolved = project, resolved
        self._clear_face()
        for attr, items in (("active_plane", project.planes), ("active_profile", project.profiles)):
            if getattr(self, attr) not in {x.name for x in items}:
                setattr(self, attr, items[-1].name if items else "")
        self.hidden.intersection_update(resolved.roots)
        for name in self.hidden:
            self.viewport.set_visible(name, False)
        if compatible:
            self.mesh_panel.sync(project, resolved)
        else:
            self.mesh_panel.reset(project, resolved)
        self.final_mesh = None
        self.mesh = None
        if self.mesh_panel.active:
            self._load_mesh(self.mesh_panel.active)
        self.views.setCurrentIndex(_MODEL)
        self._refresh()
        if self.settings.scroll.widget() is self.settings.study:
            self.settings.show_study(project)
        elif self.settings.scroll.widget() is self.settings.ports:
            self.settings.show_ports(project)
        self.log_message(
            description + "." + (" Saved results refer to previous runs." if self.results else "")
        )

    def _step(self, source, destination, prefix):
        if source:
            other, description = source[-1]
            current = self.project
            self.change(other, prefix + description, record=False)
            source.pop()
            destination.append((current, description))
            self._enable()

    def undo(self):
        self._step(self.past, self.future, "Undo · ")

    def redo(self):
        self._step(self.future, self.past, "Redo · ")

    def _parameter_change(self, item):
        row = item.row()
        try:
            param = model.Parameter(
                *(self.parameters.item(row, col).text().strip() for col in (0, 1))
            )
            self.change(
                editors.update_item(self.project, "parameters", row, param), f"Updated {param.name}"
            )
        except Exception as exc:
            self._input_valid = False
            self._parameters()
            self._error(str(exc))

    def highlight(self, name):
        if name:
            self.views.setCurrentIndex(_MODEL)
        self._attempt(lambda: self.viewport.select(name))

    def toggle_visible(self, name, visible):
        if visible:
            self.hidden.discard(name)
        else:
            self.hidden.add(name)
        self.viewport.set_visible(name, visible)

    def _selection(self):
        for grid, group in ((self.parameters, "parameters"), (self.history, "features")):
            if grid.hasFocus() and grid.currentRow() >= 0:
                return group, grid.currentRow()
        return self.nav.current()

    def _move_feature(self, index, delta):
        steps = list(self.project.features)
        target = index + delta
        step = steps.pop(index)
        steps.insert(target, step)
        self.change(
            replace(self.project, features=tuple(steps)), f"Moved {step.name} to step {target + 1}"
        )
        self.nav.pick(step.name)
        self.history.selectRow(target)

    def _order_actions(self, menu, index):
        steps = self.project.features
        for delta, label in ((-1, "Move earlier"), (1, "Move later")):
            target = index + delta
            action = menu.addAction(label)
            enabled = not self.pending and not self.runner.busy and 0 <= target < len(steps)
            if enabled:
                first, second = steps[min(index, target) : max(index, target) + 1]
                enabled = first.name not in (*second.inputs, second.support)
            action.setEnabled(enabled)
            move = partial(self._move_feature, index, delta)
            action.triggered.connect(lambda checked=False, fn=move: self._attempt(fn))

    def _history_menu(self, point):
        index = self.history.rowAt(point.y())
        if index < 0:
            return
        self.history.selectRow(index)
        menu = W.QMenu(self)
        self._order_actions(menu, index)
        menu.exec(self.history.viewport().mapToGlobal(point))
        menu.deleteLater()

    def _context_menu(self, point):
        item = self.nav.tree.itemAt(point)
        if item is None or not (item.group or item.material):
            return
        self.nav.tree.setCurrentItem(item)
        menu = W.QMenu(self)
        if item.group == "materials" or item.material:
            if item.material:
                self.choose_material(item.material)
            for key in ("material", "edit_material", "delete_material"):
                menu.addAction(self.actions_by_key[key])
        else:
            menu.addAction(self.actions_by_key["edit"])
            if isinstance(item.index, int) and item.group != "mesh":
                menu.addAction(self.actions_by_key["delete"])
        if item.group == "features":
            menu.addSeparator()
            self._order_actions(menu, item.index)
        if item.group == "ports" and item.index is None:
            menu.addSeparator()
            for key in ("lumped", "port"):
                menu.addAction(self.actions_by_key[key])
        if item.group in ("geometry", "planes", "profiles"):
            menu.addSeparator()
            for key in (
                "block",
                "cylinder",
                "sphere",
                "plane",
                "rectangle",
                "circle",
                "polygon",
                "sheet",
                "extrude",
                "layer",
            ):
                menu.addAction(self.actions_by_key[key])
        if item.group == "mesh":
            menu.addAction(self.actions_by_key["mesh"])
            menu.addAction(self.actions_by_key["study"])
        if (
            item.group == "features"
            and item.name in self.resolved.roots
            and not isinstance(self.resolved.shapes[item.name], fem.shapes.Sheet)
        ):
            menu.addSeparator()
            for key in ("translate", "rotate", "unite", "subtract", "intersect", "boundary"):
                menu.addAction(self.actions_by_key[key])
        menu.exec(self.nav.tree.viewport().mapToGlobal(point))
        menu.deleteLater()

    def edit_selected(self):
        group, index = self._selection()
        if group:
            self.edit(group, index)
        else:
            self.log_message("Select a solid, material, parameter or setup item first.")

    def _table_action(self, delete):
        if not self._commit_input():
            return
        grid = self.lists.currentWidget()
        if grid.currentRow() < 0:
            self.log_message("Select a row in the table first.")
            return
        group = "parameters" if grid is self.parameters else "features"
        if delete:
            self._remove(group, grid.currentRow())
        else:
            self.edit(group, grid.currentRow())

    def delete_selected(self):
        self._remove(*self._selection())

    def _remove(self, group, index):
        if (
            group
            not in (
                "features",
                "parameters",
                "materials",
                "ports",
                "planes",
                "profiles",
                "boundaries",
            )
            or index is None
        ):
            self.log_message(
                "Select a construction step, parameter, custom material or port first."
            )
            return
        records = getattr(self.project, group)
        remaining = records[:index] + records[index + 1 :]
        self.change(replace(self.project, **{group: remaining}), "Removed " + records[index].name)

    def choose_material(self, name):
        self.active_material = name if name in model.material_names(self.project) else ""
        self.settings.set_material(self.project, self.active_material)
        self.nav.set_active_material(self.active_material)
        self._enable()

    def _active_material_index(self):
        return next(
            (i for i, m in enumerate(self.project.materials) if m.name == self.active_material),
            None,
        )

    def _active_material_action(self, delete):
        index = self._active_material_index()
        if index is not None:
            if delete:
                self._remove("materials", index)
            else:
                self.edit("materials", index)

    def _materials(self):
        self._overview()
        self.settings.show_page(self.settings.material_page)

    def _default_page(self):
        if self.ribbon.tabText(self.ribbon.currentIndex()) == "Materials":
            return self.settings.material_page
        return self.settings.overview

    def _overview(self):
        if self.pending:
            return
        self._dismiss_editor()
        self._clear_face()
        self.settings.show_page(self._default_page())
        self.views.setCurrentIndex(_MODEL)
        self._enable()

    def _inspect_node(self, item, column=0):
        if self.pending or self.runner.busy or not item:
            return
        group, index = item.group, item.index
        if item.material:
            self._overview()
            self.choose_material(item.material)
        elif group == "parameters" and index is None:
            self._overview()
            self.lists.setCurrentIndex(0)
        elif group == "results":
            if index:
                self.edit(group, index)
            elif self.viewer:
                self.views.setCurrentIndex(_RESULT)
        elif group and group != "materials":
            self.edit(group, index)
        else:
            self._overview()

    def _pick_feature(self, name):
        if self.pending:
            return
        self.nav.pick(name)
        if not self.runner.busy:
            if name:
                self._inspect_node(self.nav.parts[name])
            else:
                self._overview()

    def _clear_face(self):
        self.actions_by_key["faces"].setChecked(False)
        self.viewport.set_face_mode(False)
        self.selected_face = ("", "")

    def _pick_port(self, enabled):
        self._preview_timer.stop()
        self.views.setCurrentIndex(_MODEL)
        if enabled:
            if self.editor.lumped:
                self.viewport.set_lumped_pick(True)
                self.log_message(
                    "Select the two facing conductor surfaces or use the Lower and Upper lists."
                )
            else:
                self.viewport.set_port_pick(True)
                self.log_message("Select the rectangular or circular end of the guide filling.")
        else:
            self.viewport.set_face_mode(False)
            self._preview_timer.start(0)

    def _calculate_modes(self):
        if self.runner.busy:
            return
        if not isinstance(self.editor, PortEditor) or self.editor.lumped:
            index = next(i for i, p in enumerate(self.project.ports) if p.kind == "Waveguide")
            self.edit("ports", index)
        panel = self.editor
        panel.pick.setChecked(False)
        self._preview_timer.stop()
        try:
            port = panel.make()
            candidate = editors.update_item(self.project, "ports", panel.index, port)
            params = model.parameter_values(candidate.parameters)
            frequency = model.resolve_expression(panel.frequency.text().strip(), params) * 1e9
            if frequency <= 0:
                raise ValueError("Use a positive port preview frequency in GHz.")
            if candidate != self.project:
                panel.preview(port)
            self._release_modes()
            expected = self.mesh_panel.active if candidate == self.project else None
            self.runner.start(
                candidate, port=port.name, frequency=frequency, expected_mesh=expected
            )
        except ValueError as exc:
            panel.error.setText(str(exc))
            panel.error.show()
            return
        self._mode_job = candidate
        panel.error.hide()
        self.log_message(
            f"Computing {port.name} modes at {frequency / 1e9:.6g} GHz on the port cross-section…"
        )
        self._enable()

    def _display_modes(self, result):
        modes = result.port_modes
        viewer = ResultViewer(modes, title=f"{result.port} modes")
        # In short workbench windows, scroll controls rather than squeezing
        # the field plot between its toolbar and the numerical summary.
        viewer._window.setMinimumHeight(405)
        port = next(p for p in self._mode_job.ports if p.name == result.port)
        viewer._mode.setValue(viewer._mode.minimum() + port.mode - 1)
        self.mode_viewer, self.mode_result, self.mode_project = viewer, result, self._mode_job
        viewer._mode.valueChanged.connect(self._mode_button)
        viewer._embed(self.mode_area)
        self.views.setTabVisible(_MODES, True)
        self.views.setCurrentIndex(_MODES)
        if modes.metadata.get("port_microstrip"):
            self.log_message(
                f"{result.port} · Microstrip. Check that the field is concentrated at the strip. "
                "Increase the aperture to check sensitivity to the open edges."
            )
        elif modes.metadata.get("port_has_backing") is False:
            self.log_message(
                f"{result.port} · Open end. To drive this port, recess the filling inside "
                "the conductor so metal covers this end of the guide."
            )
        if all(mode.metadata.get("classification") == "evanescent" for mode in modes):
            self.log_message(
                f"{result.port} · All {len(modes)} preview modes are evanescent at "
                f"{modes.frequency / 1e9:.6g} GHz. A driven port needs a propagating mode."
            )
            return
        self.log_message(
            f"{result.port} · {len(modes)} modes. Select a mode and field component to inspect."
        )

    def _mode_button(self):
        active = (
            self.views.currentIndex() == _MODES
            and self.mode_viewer is not None
            and isinstance(self.editor, PortEditor)
            and not self.editor.lumped
            and self.editor.read("name") == self.mode_result.port
        )
        self.use_mode.setVisible(active)
        if active:
            control = self.mode_viewer._mode
            number = control.value() - control.minimum() + 1
            self.use_mode.setText(f"Use mode {number}")
            self.use_mode.setEnabled(not self.runner.busy and number <= self.project.settings.modes)

    def _use_mode(self):
        control = self.mode_viewer._mode
        number = control.value() - control.minimum() + 1
        self.views.setCurrentIndex(_MODEL)
        self.editor.fields["mode"].setCurrentText(str(number))
        self.log_message(f"Selected excitation mode {number}. Apply the port settings to keep it.")

    def _release_modes(self):
        if self.mode_viewer is None:
            return
        if self.views.currentIndex() == _MODES:
            self.views.setCurrentIndex(_MODEL)
        self.views.setTabVisible(_MODES, False)
        self.mode_area.takeWidget()
        self.mode_viewer._dispose()
        self.mode_viewer = self.mode_result = self.mode_project = None

    def _save_modes(self):
        path = self._destination("Save port modes", ".modes.h5", "FEM result (*.h5 *.hdf5)")
        if path is not None:
            self.mode_result.port_modes.save(path)
            self.log_message(f"Saved port modes to {path}.")

    def _face_mode(self):
        if self.actions_by_key["faces"].isChecked():
            self._dismiss_editor()
            self.views.setCurrentIndex(_MODEL)
            self.viewport.set_face_mode(True)
            self.log_message("Click a planar conductor face in Graphics to assign an impedance.")
        else:
            self._clear_face()
        self._enable()

    def _face_picked(self, name, face):
        if isinstance(self.editor, PortEditor) and self.editor.pick.isChecked():
            panel = self.editor
            try:
                if panel.accept_face(name, face):
                    self._preview_timer.stop()
                    panel.submit(True)
                else:
                    self.viewport.highlight_face(name, face)
            except ValueError as exc:
                panel.error.setText(str(exc))
                panel.error.show()
            return
        self._clear_face()
        if self.runner.busy or self.pending:
            return
        if isinstance(self.resolved.shapes.get(name), fem.shapes.Sheet):
            self.nav.pick(name)
            self.edit("features", self.nav.parts[name].index)
            self.log_message("The sheet material applies to both faces.")
            return
        self.selected_face = name, face
        self.nav.pick(name)
        self.viewport.highlight_face(name, face)
        material = next(f.material for f in self.project.features if f.name == name)
        if material not in {
            *model.impedance_material_names(self.project),
            "PEC",
        } or face not in model.boundary_faces(self.resolved.shapes[name]):
            self.log_message(f"{name} · {face}. Choose a supported planar face on a conductor.")
        else:
            index = next(
                (
                    i
                    for i, b in enumerate(self.project.boundaries)
                    if (b.solid, b.face) == (name, face)
                ),
                None,
            )
            self.edit("boundaries", index)

    def edit(self, group, index=None, kind=None):
        if self.pending:
            return
        if group == "results":
            self._attempt(
                partial(self.open_result, index) if index else partial(self.open_file, True)
            )
            return
        if self.runner.busy:
            self.log_message("Finish or stop the active job before editing.")
            return
        if group == "mesh":
            self._mesh_page(index)
        elif group == "geometry":
            self._overview()
        elif group == "study":
            self._study()
        elif group == "ports" and index is None and kind is None:
            self._ports_page()
        else:
            self._attempt(lambda: self._edit_settings(group, index, kind))

    def _start_drawing(self, kind):
        self._dismiss_editor()
        self.views.setCurrentIndex(_MODEL)
        points = "opposite corners" if kind == "Brick" else "the centre and a point on the rim"
        self.pick_hint.setText(
            f"{kind}   /   Click {points} on the XY grid. Hold Shift to snap. Esc cancels."
        )
        self.drawing = kind
        self._enable()
        try:
            self.viewport.begin_pick(kind)
        except Exception:
            self._cancel_drawing()
            raise

    def _cancel_drawing(self):
        self.drawing = None
        self.viewport.abort_pick()
        self._enable()

    def _picked(self, base):
        if self.drawing:
            kind = self.drawing
            self._cancel_drawing()
            self._attempt(lambda: self._edit_settings("features", None, kind, base))

    def _dismiss_editor(self):
        if isinstance(self.editor, PortEditor):
            self.editor.pick.setChecked(False)
            self.viewport.clear_port()
        self.viewport.clear_domain()
        self.viewport.clear_profile()
        self._preview_timer.stop()
        self.pending = False
        self._previewed = False
        if self.editor:
            self.settings.show_page(self._default_page())
            self.editor.deleteLater()
            self.editor = None

    def _cancel_editor(self):
        restore = self._previewed
        port = isinstance(self.editor, PortEditor)
        if self.mode_project != self.project:
            self._release_modes()
        self._dismiss_editor()
        self._clear_face()
        if restore:
            self.viewport.set_model(self.project, self.resolved)
            for name in self.hidden:
                self.viewport.set_visible(name, False)
            if self.mesh:
                self._load_mesh(self.mesh)
            self.views.setCurrentIndex(self._before_edit)
            item = self.nav.tree.currentItem()
            self.viewport.select(item.name if item else "")
        if port:
            self._ports_page()
        self._enable()

    def _field_changed(self):
        if isinstance(self.editor, PortEditor):
            self._release_modes()
        self.pending = True
        self._enable()
        if self.editor.preview:
            self._preview_timer.start(350)

    def _preview_edit(self):
        if self.editor and self.editor.preview:
            if isinstance(self.editor, PortEditor) and self.editor.pick.isChecked():
                return
            self.editor.submit(True)

    def _edit_settings(self, group, index, kind, base=None):
        self._dismiss_editor()
        if group != "boundaries":
            self._clear_face()
        original = self.project
        self._before_edit = self.views.currentIndex()

        def show_reference(project, resolved, value):
            self.views.setCurrentIndex(_MODEL)
            if isinstance(panel, editors.PmlEditor):
                panel.display(resolved)
                self.viewport.show_domain()
            elif isinstance(panel, PortEditor):
                panel.pick.setChecked(False)
                panel.display(resolved, value)
                self.viewport.show_port(value.name)
            elif group == "boundaries":
                self.viewport.highlight_face(value.solid, value.face)
            elif group in ("planes", "profiles"):
                profile = resolved.profiles[value.name] if group == "profiles" else None
                plane = (
                    next(p for p in project.planes if p.name == value.plane)
                    if profile is not None
                    else value
                )
                offset = model.resolve_expression(plane.offset, resolved.parameters) * 1e-3
                self.viewport.show_profile(profile, plane.axis, offset)

        def candidate(value):
            if group in ("solver", "domain"):
                return value
            return editors.update_item(original, group, index, value)

        def preview(value):
            project = candidate(value)
            resolved = model.validate(project)
            self.viewport.set_model(project, resolved)
            self._previewed = self.pending = True
            show_reference(project, resolved, value)
            if group == "features":
                self.viewport.preview_feature(value.name, editors.reference_point(value, resolved))
            self._enable()

        selected = self.nav.tree.currentItem()
        name = selected.name if selected else ""
        if group == "features" and index is not None:
            kind = original.features[index].kind
        if group == "planes":
            panel = construction.plane_editor(self.settings, original, index, preview)
        elif group == "profiles":
            panel = construction.profile_editor(
                self.settings,
                original,
                index,
                kind,
                self.active_material,
                self.active_plane,
                preview,
            )
        elif group == "boundaries":
            selection = self.selected_face if self.selected_face[0] else (name, "")
            panel = construction.boundary_editor(
                self.settings, original, self.resolved, index, selection, preview
            )
        elif group == "features" and kind == "Sheet":
            panel = construction.sheet_editor(
                self.settings,
                original,
                index,
                self.active_profile,
                self.active_material,
                preview,
                name,
            )
        elif group == "features" and kind in ("Extrude", "Layer"):
            panel = construction.layer_editor(
                self.settings,
                original,
                index,
                self.active_profile,
                self.active_material,
                name,
                kind == "Layer",
                preview,
            )
        elif group == "features":
            panel = editors.feature_editor(
                self.settings,
                original,
                self.resolved,
                kind,
                index,
                name,
                preview,
                self.active_material,
                drawn=base is not None,
            )
            if base is not None:
                work_area = self.resolved.physical_domain or self.resolved.domain
                low, high = work_area[4:]
                top = (low + (high - low) / 3) * 1000
                bottom = (
                    f"{low * 1000:.12g}" if self.resolved.physical_domain else original.domain[4]
                )
                for i, value in enumerate((*base, bottom, f"{top:.12g}")):
                    panel.fields[str(i)].setText(value)
        elif group == "domain":
            panel = editors.PmlEditor(self.settings, original, self.resolved, preview)
        elif group == "ports":
            panel = PortEditor(self.settings, original, self.resolved, index, kind, name, preview)
            panel.pick_requested.connect(self._pick_port)
            panel.modes_requested.connect(lambda: self._attempt(self._calculate_modes))
            if not panel.lumped:
                panel.frequency.textEdited.connect(self._release_modes)
        elif group == "solver":
            panel = editors.setup_editor(self.settings, original)
            if kind == "Sweep":
                panel.fields["range"].setCurrentIndex(1)
        else:
            panel = editors.item_editor(self.settings, original, group, index, preview)

        def commit(value):
            change = "Created " if index is None and hasattr(value, "name") else "Updated "
            target = candidate(value)
            if target == original:
                self._cancel_editor()
                return
            self.change(target, change + getattr(value, "name", group))
            if group == "materials":
                self.choose_material(value.name)
            elif group == "planes":
                self.active_plane = value.name
                show_reference(self.project, self.resolved, value)
            elif group == "profiles":
                self.active_plane, self.active_profile = value.plane, value.name
                self.choose_material(value.material)
                show_reference(self.project, self.resolved, value)
            elif group == "features":
                if index is None and value.kind in (*editors.PRIMITIVES, "Brick", "Sheet"):
                    self.choose_material(value.material)
                if value.profile:
                    self.active_profile = value.profile
                self.nav.pick(value.name)
            elif group == "parameters":
                self.lists.setCurrentIndex(0)
            elif group == "solver":
                self._study()
            elif group == "ports":
                self._ports_page()

        self.editor = panel
        panel.commit = commit
        panel.cancelled.connect(self._cancel_editor)
        panel.watch()
        panel.changed.connect(self._field_changed)
        self.settings.show_page(panel)
        self.pending = index is None and group in (
            "features",
            "parameters",
            "materials",
            "ports",
            "planes",
            "profiles",
            "boundaries",
        )
        if kind == "Sweep" and not original.settings.sweep_stop:
            self.pending = True
        self._enable()
        if isinstance(panel, editors.PmlEditor):
            show_reference(original, self.resolved, original)
        elif group in ("planes", "profiles", "boundaries", "ports") and index is not None:
            value = getattr(original, group)[index]
            if group == "planes":
                self.active_plane = value.name
            if group == "profiles":
                self.active_plane, self.active_profile = value.plane, value.name
            show_reference(original, self.resolved, value)
        elif (
            group in ("features", "planes", "profiles", "boundaries", "ports")
            and index is None
            and kind not in editors.BOOLEANS
        ):
            self._preview_edit()
        if "name" in panel.fields:
            panel.fields["name"].setFocus()
            panel.fields["name"].selectAll()

    def _discard(self):
        if self.project == self.saved:
            return True
        b = W.QMessageBox.StandardButton
        answer = W.QMessageBox.question(
            self,
            "Unsaved project",
            "Save project changes first?",
            b.Save | b.Discard | b.Cancel,
            b.Save,
        )
        return answer == b.Discard or (answer == b.Save and self.save())

    def new(self, example=None):
        if not self._discard():
            return
        if example in (None, "antenna"):
            self._install(model.Project(), "Untitled antenna")
            self.log_message(
                "Choose a material and place an object. The PML and far-field monitor follow the model. "
                "Choose Physics → PML to inspect them."
            )
        elif example == "patch":
            self._install(patch_project(), "Microstrip-fed patch")
            self.log_message(
                "Patch and Feed line are impedance sheets on FR-4. Select Feed under Ports "
                "and calculate port modes to inspect the microstrip at the board edge."
            )
        elif example == "lumped_patch":
            self._install(lumped_patch_project(), "Lumped-fed patch")
        elif example == "dipole":
            self._install(dipole_project(), "Round-wire dipole")
            self.log_message(
                "Select Feed under Ports to inspect the cylindrical 50 Ω gap between the arms. "
                "Change radius or gap in Parameters to resize the feed. "
                "After computing, compare the XY and XZ directivity cuts."
            )
        elif example == "guide":
            self._install(model.antenna_project(), "Two-port waveguide")
        elif example == "radiator":
            self._install(circular_project(open_end=True), "Open-ended waveguide")
            self.log_message(
                "Select Feed to preview the circular modes. The opposite end is open. "
                "After computing, choose Directivity in Results to view the radiation pattern."
            )
        elif example == "circular":
            self._install(circular_project(), "Circular waveguide")
            self.log_message(
                "Select Input under Ports, then Calculate port modes. The vacuum bore ends inside "
                "the PEC cylinder so both driven ports have a conducting backing."
            )
        else:
            raise ValueError(f"Unknown antenna example {example!r}.")

    def open_file(self, results_only=False):
        pattern = (
            "FEM results (*.h5 *.hdf5)"
            if results_only
            else "FEM projects and results (*.json *.h5 *.hdf5)"
        )
        path, _ = W.QFileDialog.getOpenFileName(
            self, "Open FEM results" if results_only else "Open project or result", "", pattern
        )
        if path:
            self.open_path(Path(path))

    def open_path(self, path):
        path = Path(path).absolute()
        if path.suffix.lower() in (".h5", ".hdf5"):
            self._attempt(lambda: self.open_result(path))
        elif not self.runner.busy:

            def load():
                if self._discard():
                    self._install(model.load_project(path), path.name, path)

            self._attempt(load)

    def _destination(self, title, suffix, types):
        base = self.path or Path(self.template_name.lower().replace(" ", "_"))
        proposed = base.with_name(base.name.removesuffix(".json").removesuffix(".fem") + suffix)
        dialog = W.QFileDialog(self, title, str(proposed), types)
        dialog.setAcceptMode(W.QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix(suffix.lstrip("."))
        try:
            if dialog.exec():
                return Path(dialog.selectedFiles()[0])
        finally:
            dialog.deleteLater()
        return None

    def save(self, as_new=False):
        try:
            path = self.path
            if as_new or not path:
                path = self._destination("Save project", ".fem.json", "FEM project (*.json)")
            if not path:
                return False
            if path.suffix.lower() != ".json":
                raise ValueError("Choose a project filename ending in .json.")
            model.save_project(self.project, path)
            self.path = path
            self.saved = self.project
            self._title()
            self.log_message(f"Saved {path}.")
            return True
        except Exception as exc:
            self._error(str(exc))
            return False

    def export(self):
        path = self._destination("Export simulation", ".py", "Python script (*.py)")
        if path:
            if path.suffix.lower() != ".py":
                raise ValueError("Choose a Python filename ending in .py.")
            path.write_text(model.python_source(self.project), encoding="utf-8")
            self.log_message(f"Exported {path}. Run with --view to inspect results.")

    def _mesh_nodes(self):
        self.nav.sync_meshes(self.mesh_panel.options, self.mesh_panel.active, self.project.settings)

    def _mesh_page(self, index=None):
        self._dismiss_editor()
        self.settings.show_page(self.mesh_panel)
        if index is not None and index != self.mesh_panel.table.currentRow():
            self.mesh_panel.table.setCurrentCell(index, 0)
            self._enable()
            return
        if self.mesh_panel.preview:
            self._inspect_mesh()
        elif self.mesh:
            self._show_mesh(self.mesh)
        else:
            self.views.setCurrentIndex(_MODEL)
        self._enable()

    def _ports_page(self):
        self._dismiss_editor()
        self._clear_face()
        self.settings.show_ports(self.project)
        self.views.setCurrentIndex(_MODEL)
        self._enable()

    def _study(self):
        self._dismiss_editor()
        self.settings.show_study(self.project)
        if self.mesh_panel.active:
            self._show_mesh(self.mesh_panel.active)
        elif self.views.currentIndex() != _RESULT:
            self.views.setCurrentIndex(_MODEL)
        self._enable()

    def _load_mesh(self, result):
        self._mesh_limits = tuple(
            zip(result.points.min(axis=0) * 1000, result.points.max(axis=0) * 1000, strict=True)
        )
        self.viewport.set_mesh(
            result.points,
            result.elements,
            result.tags,
            background=result.background,
            metal=result.metal,
            geometry=result.geometry,
        )
        self.mesh = result

    def _show_mesh(self, result):
        if self.mesh is not result:
            self._load_mesh(result)
        self._enable()
        if self.views.currentIndex() in (_MESH, _SECTION):
            self._view(self.views.currentIndex())
        else:
            self.views.setCurrentIndex(_MESH)

    def _inspect_mesh(self):
        if self.mesh_panel.preview:
            self._attempt(lambda: self._show_mesh(self.mesh_panel.preview))
        else:
            self.mesh = None
            self.views.setCurrentIndex(_MODEL)
            self._enable()

    def _with_mesh(self, size, order, geometry_order, refinements):
        settings = replace(self.project.settings, size=size, order=order, geometry_order=geometry_order, refinements=refinements)
        return replace(self.project, settings=settings)

    def _choose_backend(self, backend):
        def select():
            settings = replace(self.project.settings, backend=backend)
            self.change(
                replace(self.project, settings=settings),
                f"Solver backend · {LABELS.get(backend, backend)}",
            )
            if self.mesh_panel.active:
                self._show_mesh(self.mesh_panel.active)

        self._attempt(select)

    def _choose_mesh(self, size, order, geometry_order, refinements):
        def select():
            choice = self._with_mesh(size, order, geometry_order, refinements)
            self.change(choice, f"Study mesh selected · {mesh_size_label(size)} · P{order} Q{geometry_order}")
            if self.mesh_panel.active:
                self._show_mesh(self.mesh_panel.active)

        self._attempt(select)

    def _build_mesh(self, size, order, geometry_order, refinements):
        def build():
            self._job_project = self._with_mesh(size, order, geometry_order, refinements)
            model.validate(self._job_project)
            self.log_message(f"Building tetrahedra · {mesh_size_label(size)} · P{order} Q{geometry_order}…")
            self.runner.start(self._job_project)
            self._enable()

        self._attempt(build)

    def run(self, solve):
        if self.runner.busy or self.pending:
            return
        if not solve:
            self._mesh_page()
            self.mesh_panel.build_button.click()
            return
        if not self.project.ports:
            raise ValueError(
                "Add a waveguide or lumped port on the Physics tab before starting the antenna solver."
            )
        model.require_backend(self.project.settings)
        self._study()
        path = self._destination("Save simulation result", ".h5", "FEM result (*.h5 *.hdf5)")
        if path is None:
            return
        active = self.mesh_panel.active
        self.log_message(
            "Checking study mesh and solving…" if active else "Building mesh and solving…"
        )
        self.runner.start(self.project, path, expected_mesh=active)
        self._enable()

    def _idle(self, text):
        self._enable()
        self.log_message(text)

    def _failed(self, text):
        self._idle("Job failed.")
        self._error(text)

    def _finished(self, result):
        self._idle("Job completed.")
        self._attempt(lambda: self._display_job(result))

    def _display_job(self, result):
        if result.port_modes is not None:
            self._display_modes(result)
        elif result.output:
            self._load_mesh(result)
            self.final_mesh = result
            self.open_result(result.output, self.project)
        else:
            initial = self.mesh_panel.active is None
            if initial:
                self.change(self._job_project, "Selected first study mesh")
            self.mesh_panel.add(self._job_project, result, activate=initial)
            self._mesh_nodes()
            self.settings.show_page(self.mesh_panel)
            self._show_mesh(result)
            if self.mesh_panel.active is not result:
                self.log_message(
                    "Preview only. Select Use for study to change the mesh used for computation."
                )

    def _release_result(self):
        if self.viewer:
            self.views.setCurrentIndex(_MODEL)
            self.results_area.takeWidget()
            self.viewer._dispose()
            self.viewer = None
            self.viewing_path = self.result_project = None

    def _show_result(self, key):
        self.views.setCurrentIndex(_RESULT)
        if key == "network":
            self.viewer._component.setCurrentText("S-parameters")
        else:
            self.viewer._show_pattern(polar=key == "polar")

    def _results_page(self):
        self._dismiss_editor()
        self.settings.show_page(self.settings.results_page)
        self._results_info()
        if self.viewer:
            self.views.setCurrentIndex(_RESULT)
        self._enable()

    def _results_info(self):
        viewer = self.viewer
        self.settings.set_result(
            self.viewing_path,
            viewer._current_case() if viewer else None,
            viewer is not None and viewer._component.findText("Directivity") >= 0,
        )

    def open_result(self, path, project=None):
        path = Path(path).absolute()
        result = fem.load(path)
        if not isinstance(result, (fem.AntennaResult, fem.AntennaSweep)) and not (
            isinstance(result, fem.ModeSet) and "port_mesh" in result.metadata
        ):
            raise ValueError(
                "This workbench opens antenna results and port modes. "
                f'Use fem view "{path}" for this archive.'
            )
        viewer = ResultViewer(result, title=path.name)
        self._dismiss_editor()
        self._release_result()
        self.viewer = viewer
        if project is None:
            self.final_mesh = None
        self.viewing_path = path
        self.result_project = project
        viewer._embed(self.results_area)
        viewer._case.currentIndexChanged.connect(self._results_info)
        if path not in self.results:
            self.results.append(path)
        self.nav.refresh(self.project, self.resolved, self.hidden, self.results)
        self._mesh_nodes()
        self.ribbon.setCurrentIndex(list(_RIBBONS).index("Results"))
        # A previously selected tab (or a job in progress) skips the ribbon callback.
        if self.views.currentIndex() != _RESULT:
            self._results_page()
        self.log_message(f"Viewing {path}.")

    def closeEvent(self, event):
        if self.pending:
            answer = W.QMessageBox.question(
                self,
                "Unapplied settings",
                "Discard the uncommitted settings and continue closing?",
                W.QMessageBox.StandardButton.Discard | W.QMessageBox.StandardButton.Cancel,
                W.QMessageBox.StandardButton.Cancel,
            )
            if answer != W.QMessageBox.StandardButton.Discard:
                event.ignore()
                return
        if not self._commit_input():
            event.ignore()
            return
        if (
            self.runner.busy
            and W.QMessageBox.question(
                self,
                "Job running",
                "Stop the job and close the workbench?",
                W.QMessageBox.StandardButton.Yes | W.QMessageBox.StandardButton.No,
                W.QMessageBox.StandardButton.No,
            )
            != W.QMessageBox.StandardButton.Yes
        ):
            event.ignore()
            return
        if not self._discard():
            event.ignore()
            return
        self.runner.close()
        self._release_modes()
        self._release_result()
        self.viewport.close()
        super().closeEvent(event)
