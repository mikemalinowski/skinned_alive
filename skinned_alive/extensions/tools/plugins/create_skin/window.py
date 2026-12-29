"""
The window which chooses what Create Skin does, and shows how far it is.
"""
import functools
import weakref
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from skinned_alive import preferences
from skinned_alive.ui.widgets.supporting import theme
from . import settings

# -- The settings which each method uses
METHOD_SETTINGS = {
    "geodesic_voxel": ("resolution", "alpha"),
    "linear_distance": ("falloff",),
    "copy_from_mesh": ("source", "max_distance", "skip_back_faces"),
}


# ----------------------------------------------------------------------------------------------------------------------
class CreateSkinWindow(QtWidgets.QDialog):
    """
    Stays open beside the viewport, so that other bones can be selected and the skin solved
    again.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool: Any, parent: QtWidgets.QWidget | None = None):
        """
        Creates the window.

        Args:
            tool: The CreateSkinTool.
            parent: The parent widget.

        """
        super().__init__(parent)
        self.setWindowTitle("Create Skin")
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setPalette(theme.dark_palette())
        self.setMinimumWidth(340)
        self._tool = tool
        self._meshes: list = []
        self._sources: list = []

        self.mesh_box = _combo_box(name="Mesh")
        self.joints_label = QtWidgets.QLabel(self)
        self.method_box = _combo_box(name="Method")
        for method, label in settings.METHODS.items():
            self.method_box.addItem(label, method)
        self.method_box.setCurrentIndex(
            self.method_box.findData(preferences.get_preference(preference_id=settings.METHOD)),
        )

        # -- {name: (what it is called, its widget)}, of which only those the method uses
        # -- are shown
        self.settings = {
            "resolution": ("Resolution", _number_box(settings.RESOLUTION, "Resolution", 32, 512)),
            "alpha": ("Alpha", _number_box(settings.ALPHA, "Alpha", 0.0, 1.0)),
            "falloff": ("Falloff", _number_box(settings.FALLOFF, "Falloff", 0.5, 8.0)),
            "source": ("Copy from", _combo_box(name="Copy from")),
            "max_distance": ("Max distance", _number_box(settings.MAX_DISTANCE, "Max distance", 0.0, 1e6)),
            "skip_back_faces": ("", QtWidgets.QCheckBox("Skip back faces")),
        }
        self.settings["max_distance"][1].setSpecialValueText("No limit")
        self.settings["alpha"][1].setToolTip("Higher takes less from distant bones")
        self.settings["falloff"][1].setToolTip("Higher is stiffer")
        self.settings["skip_back_faces"][1].setChecked(
            preferences.get_preference(preference_id=settings.SKIP_BACK_FACES),
        )

        self.form = QtWidgets.QFormLayout()
        self.form.addRow("Mesh", self.mesh_box)
        self.form.addRow("Bones", self.joints_label)
        self.form.addRow("Method", self.method_box)
        for label, widget in self.settings.values():
            self.form.addRow(label, widget)

        self.problem_label = QtWidgets.QLabel(self)
        self.problem_label.setWordWrap(True)
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.create_button = QtWidgets.QPushButton("Create Skin", self)
        self.again_button = QtWidgets.QPushButton("Solve Again", self)
        self.cancel_button = QtWidgets.QPushButton("Cancel", self)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch()
        for button in (self.create_button, self.again_button, self.cancel_button):
            button.setAutoDefault(False)
            buttons.addWidget(button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(self.form)
        layout.addWidget(self.problem_label)
        layout.addWidget(self.progress_bar)
        layout.addLayout(buttons)

        self.mesh_box.currentIndexChanged.connect(self.update_state)
        self.method_box.currentIndexChanged.connect(self._on_method_changed)
        self.settings["source"][1].currentIndexChanged.connect(self._on_source_changed)
        self.settings["skip_back_faces"][1].toggled.connect(
            functools.partial(preferences.set_preference, settings.SKIP_BACK_FACES),
        )
        self.settings["alpha"][1].valueChanged.connect(lambda *args: tool.follow_alpha())
        self.create_button.clicked.connect(lambda *args: tool.solve(mesh=self.mesh()))
        self.again_button.clicked.connect(tool.solve_again)
        self.cancel_button.clicked.connect(tool.cancel)

        self._watch(tool=tool)
        self.refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def mesh(self) -> Any:
        """
        Gives the chosen mesh.

        Returns:
            The mesh item, or None when there are none.

        """
        index = self.mesh_box.currentIndex()
        return self._meshes[index]() if 0 <= index < len(self._meshes) else None

    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """
        Lists the meshes again. What was chosen stays chosen while it is still there.

        """
        meshes = self._tool.meshes()
        self._meshes = self._fill(box=self.mesh_box, meshes=meshes, chosen=self.mesh())
        self._sources = self._fill(
            box=self.settings["source"][1],
            meshes=meshes,
            chosen=self._tool.source(),
        )
        self._on_source_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def update_state(self, *args: Any) -> None:
        """
        Shows what suits the method, and what can be done now.

        Args:
            *args: Whatever a signal passes, which is not used.

        """
        is_solving = self._tool.is_solving()
        used = METHOD_SETTINGS[self.method_box.currentData()]
        for name, (_, widget) in self.settings.items():
            self.form.setRowVisible(widget, name in used)
            widget.setEnabled(not is_solving or name == "alpha")
        self.mesh_box.setEnabled(not is_solving)
        self.method_box.setEnabled(not is_solving)

        count = len(self._tool.joints())
        is_selected = bool(self._tool.application().selection().items("bones"))
        text = f"{count} selected" if is_selected else f"Every bone ({count})"
        self.joints_label.setText("Those of the mesh it copies from" if "source" in used else text)

        problem = "" if is_solving else self._tool.problem(mesh=self.mesh())
        self.problem_label.setText(problem)
        self.problem_label.setVisible(bool(problem))
        self.progress_bar.setVisible(is_solving)
        self.progress_bar.setValue(int(self._tool.progress() * 100))
        self.create_button.setEnabled(not is_solving and not problem)
        self.again_button.setEnabled(not is_solving and self._tool.can_solve_again())
        self.cancel_button.setVisible(is_solving)

    # -- Events
    # ------------------------------------------------------------------------------------------------------------------
    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        """
        Looks at the scene again when the user comes back to the window.

        Args:
            event: The event.

        """
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.ActivationChange and self.isActiveWindow() and not self._tool.is_solving():
            self.refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        """
        Stops solving as the window closes.

        Args:
            event: The event.

        """
        super().closeEvent(event)
        self._tool.window_closed()

    # ------------------------------------------------------------------------------------------------------------------
    def reject(self) -> None:
        """
        Closes the window with escape, in the same way as its close button.

        """
        self.close()

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _watch(self, tool: Any) -> None:
        """
        Follows the tool and what is selected, until the window is gone.

        Args:
            tool: The tool.

        """
        application = tool.application()

        def on_scene_changed(*args: Any) -> None:
            """
            Follows the selection of the new scene.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            application.selection().changed.connect(self.update_state)
            self.refresh()

        def stop(*args: Any) -> None:
            """
            Stops following anything.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            tool.changed.disconnect(update)
            application.scene_changed.disconnect(on_scene_changed)
            application.selection().changed.disconnect(update)

        # -- The same object each time, as a bound method is a new one whenever it is read
        update = self.update_state
        tool.changed.connect(update)
        application.selection().changed.connect(update)
        application.scene_changed.connect(on_scene_changed)
        self.destroyed.connect(stop)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _fill(box: QtWidgets.QComboBox, meshes: list, chosen: Any) -> list:
        """
        Lists meshes in a box.

        Args:
            box: The box.
            meshes: The mesh items.
            chosen: The one to choose, or the first when it is not among them.

        Returns:
            A weak reference to each.

        """
        with QtCore.QSignalBlocker(box):
            box.clear()
            for mesh in meshes:
                box.addItem(mesh.name() or "Unnamed mesh")
            box.setCurrentIndex(meshes.index(chosen) if chosen in meshes else min(len(meshes), 1) - 1)
        return [
            weakref.ref(mesh)
            for mesh in meshes
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _on_method_changed(self, *args: Any) -> None:
        """
        Stores the method.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        preferences.set_preference(preference_id=settings.METHOD, value=self.method_box.currentData())
        self.update_state()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_source_changed(self, *args: Any) -> None:
        """
        Tells the tool which mesh to copy from.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        index = self.settings["source"][1].currentIndex()
        self._tool.set_source(mesh=self._sources[index]() if 0 <= index < len(self._sources) else None)
        self.update_state()


# ----------------------------------------------------------------------------------------------------------------------
def _combo_box(name: str) -> QtWidgets.QComboBox:
    """
    Makes a list to choose from.

    Args:
        name: What it is called.

    Returns:
        The box.

    """
    box = QtWidgets.QComboBox()
    box.setAccessibleName(name)
    return box


# ----------------------------------------------------------------------------------------------------------------------
def _number_box(preference_id: str, name: str, low: float, high: float) -> QtWidgets.QAbstractSpinBox:
    """
    Makes a box which changes a number.

    Args:
        preference_id: The preference it is stored in.
        name: What it is called.
        low: The lowest it can be. When this is whole, so is the number.
        high: The highest it can be.

    Returns:
        The box.

    """
    if isinstance(low, int):
        box = QtWidgets.QSpinBox()
    else:
        box = QtWidgets.QDoubleSpinBox()
        box.setSingleStep(0.05 if high <= 1.0 else 0.5)
    box.setRange(low, high)
    box.setAccessibleName(name)

    # -- Only once a typed number is finished
    box.setKeyboardTracking(False)
    box.setValue(preferences.get_preference(preference_id=preference_id))
    box.valueChanged.connect(functools.partial(preferences.set_preference, preference_id))
    return box
