"""
The widget for the textures of a material. The material trait gives it from ui().

This never imports the trait: it is given it.
"""
import functools
import weakref
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- The domain which gives the colour
DOMAIN = "selection"

# -- The maps of a material, as they are in the names of the methods of the trait
MAPS = ("diffuse", "normal", "specular")


# ----------------------------------------------------------------------------------------------------------------------
class MaterialTexturesWidget(QtWidgets.QWidget):
    """
    Shows the file path of each texture of a material. A path can be typed, or chosen
    with the folder button beside it.

    The material is held weakly.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, material: Any, parent: QtWidgets.QWidget | None = None):
        """
        Shows the textures a material has now, and follows its changes.

        Args:
            material: The material trait.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._material_reference = weakref.ref(material)
        self._path_fields: dict[str, QtWidgets.QLineEdit] = {}
        self._browse_buttons: dict[str, library.FlatIconButton] = {}

        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        for map_name in MAPS:
            field = QtWidgets.QLineEdit(self)
            field.setPlaceholderText("No texture")
            field.editingFinished.connect(functools.partial(self._on_path_entered, map_name))
            self._path_fields[map_name] = field

            button = library.FlatIconButton(
                icon_path=resources.icon("folder"),
                tool_tip=f"Choose the {map_name} texture",
                hover_colour=theme.domain_colour([DOMAIN]),
                parent=self,
            )
            button.clicked.connect(functools.partial(self._on_browse, map_name))
            self._browse_buttons[map_name] = button

            row = QtWidgets.QHBoxLayout()
            row.setSpacing(4)
            row.addWidget(field, 1)
            row.addWidget(button)
            layout.addRow(map_name.capitalize(), row)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        # -- Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so this is a function which holds what it needs
        self._texture_signals: list[Any] = []
        changed, texture_signals, on_changed = material.changed, self._texture_signals, self._on_changed
        changed.connect(on_changed)
        self.destroyed.connect(
            lambda *args: _disconnect(signals=[changed, *texture_signals], slot=on_changed),
        )

        self._refresh()

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows the paths the textures have now.

        """
        self._refresh_timer.stop()
        material = self._material_reference()
        if material is None:
            return

        textures = {
            map_name: getattr(material, f"{map_name}_texture")()
            for map_name in MAPS
        }
        for map_name, texture in textures.items():
            field, path = self._path_fields[map_name], texture.filepath()
            field.setToolTip(path)

            # -- Setting it moves the cursor, which may be in the middle of it
            if field.text() != path:
                field.setText(path)

        # -- A list kept from the start, as it is also what is disconnected at the
        # -- end. One texture can be used for more than one map.
        _disconnect(signals=self._texture_signals, slot=self._on_changed)
        self._texture_signals[:] = [
            texture.trait("texture").changed
            for texture in dict.fromkeys(textures.values())
        ]
        for signal in self._texture_signals:
            signal.connect(self._on_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_changed(self, *args: Any) -> None:
        """
        Refreshes when the material or one of its textures has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_path_entered(self, map_name: str) -> None:
        """
        Changes the path of a texture to what was typed.

        Args:
            map_name: Which map it is, from MAPS.

        """
        # -- Windows puts quotes round a path which is copied from the Explorer
        path = self._path_fields[map_name].text().strip().strip('"')
        self._set_path(map_name=map_name, path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_browse(self, map_name: str, *args: Any) -> None:
        """
        Asks for an image file, and gives its path to a texture.

        Args:
            map_name: Which map it is, from MAPS.
            *args: Whatever the signal passes, which is not used.

        """
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            QtWidgets.QApplication.activeWindow(),
            f"Choose the {map_name.capitalize()} Texture",
            self._path_fields[map_name].text(),
            _file_filter(),
        )
        if path:
            self._set_path(map_name=map_name, path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def _set_path(self, map_name: str, path: str) -> None:
        """
        Changes the path of a texture, which is one undo step. It does nothing if it is
        the path there is.

        Args:
            map_name: Which map it is, from MAPS.
            path: The path, or an empty string for none.

        """
        material = self._material_reference()
        if material is not None:
            getattr(material, f"set_{map_name}_texture")(texture=path)

        # -- When it is the path there was nothing says that it changed, and the field may
        # -- have other text in it
        self._refresh()


# ----------------------------------------------------------------------------------------------------------------------
def _file_filter() -> str:
    """
    Gives the types of file to offer, which are those the viewport can read.

    Returns:
        The text for a file dialog.

    """
    patterns = " ".join(
        f"*.{bytes(image_format).decode()}"
        for image_format in QtGui.QImageReader.supportedImageFormats()
    )
    return f"Images ({patterns});;All Files (*)"


# ----------------------------------------------------------------------------------------------------------------------
def _disconnect(signals: list[Any], slot: Any) -> None:
    """
    Disconnects a slot from some signals.

    Args:
        signals: The signals.
        slot: The slot.

    """
    for signal in signals:
        signal.disconnect(slot)
