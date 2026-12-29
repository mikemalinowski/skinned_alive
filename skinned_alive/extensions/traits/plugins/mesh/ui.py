"""
The widget for the materials of a mesh. The mesh trait gives it from ui().

This never imports the trait: it is given it.
"""
import functools
import sys
import weakref
from typing import Any

from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- The domain which gives the colour
DOMAIN = "selection"


# ----------------------------------------------------------------------------------------------------------------------
class MeshMaterialsWidget(QtWidgets.QWidget):
    """
    Lists the material in each slot of a mesh, in the order of the slots. Clicking a
    row, or its arrow, selects the material. It is as tall as its rows need.

    The mesh is held weakly.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, mesh: Any, parent: QtWidgets.QWidget | None = None):
        """
        Shows the materials a mesh has now, and follows its changes.

        Args:
            mesh: The mesh trait.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._mesh_reference = weakref.ref(mesh)
        self._colour = theme.domain_colour([DOMAIN])

        # -- The name of the material in each slot, as the rows show them now, or
        # -- None for an empty one
        self._shown_names: list[str | None] | None = None

        # -- Faces refer to slots by index, so no slot can be moved or removed. That
        # -- pins every row, and leaves nothing for the buttons below them to do.
        self._list = library.StackList(
            pinned_bottom=sys.maxsize,
            create_widgets=self._create_row_widgets,
            fits_rows=True,
            colour=self._colour,
            parent=self,
        )
        self._list.take_buttons()
        self._list.activated.connect(self._on_select)

        heading = QtWidgets.QLabel("Materials", self)
        self._message = QtWidgets.QLabel("There are no materials", self)
        for label in (heading, self._message):
            label.setContentsMargins(8, 4, 8, 4)
            label.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(heading)
        layout.addWidget(self._list)
        layout.addWidget(self._message)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        # -- Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so this is a function which holds what it needs
        scene = mesh.item().scene()
        signals = [mesh.changed, scene.item_added, scene.item_removed]
        self._name_signals: list[Any] = []
        name_signals, on_changed = self._name_signals, self._on_changed
        for signal in signals:
            signal.connect(on_changed)
        self.destroyed.connect(
            lambda *args: _disconnect(signals=[*signals, *name_signals], slot=on_changed),
        )

        self._refresh()

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _materials(self) -> list[skinned_alive.Item | None]:
        """
        Gives the material in each slot.

        Returns:
            The material items, with None for a slot which is empty or whose material
            has been deleted.

        """
        mesh = self._mesh_reference()
        if mesh is None:
            return []

        # -- The undo history keeps a deleted material alive, so the mesh still
        # -- gives it
        return [
            material if material is not None and _is_in_scene(item=material) else None
            for material in mesh.materials()
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows the materials the mesh has now.

        """
        self._refresh_timer.stop()
        materials = self._materials()

        # -- A list kept from the start, as it is also what is disconnected at
        # -- the end
        _disconnect(signals=self._name_signals, slot=self._on_changed)
        self._name_signals[:] = [
            material.trait(constants.DEFAULT_TRAIT).name_changed
            for material in dict.fromkeys(materials)
            if material is not None
        ]
        for signal in self._name_signals:
            signal.connect(self._on_changed)

        # -- The mesh also says it changed each time it is deformed, such as all
        # -- through a brush stroke, when the rows are still right
        names = [
            material.trait(constants.DEFAULT_TRAIT).name() or "Unnamed material" if material is not None else None
            for material in materials
        ]
        if names == self._shown_names:
            return
        self._shown_names = names

        # -- Rows are known by their slot, as one material can be in many
        slots = {
            str(slot): name
            for slot, name in enumerate(names)
        }
        self._list.set_rows(
            names=list(slots),
            labels={
                slot: name or "Empty slot"
                for slot, name in slots.items()
            },
            icons={
                slot: resources.icon("material")
                for slot, name in slots.items()
                if name
            },
            tool_tips={
                slot: f"Slot {slot}. Click to select this material." if name else f"Slot {slot} has no material."
                for slot, name in slots.items()
            },
        )
        for slot, name in slots.items():
            for button in self._list.row_widgets(name=slot):
                button.setEnabled(name is not None)
        self._message.setVisible(not slots)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row_widgets(self, slot: str) -> list[QtWidgets.QWidget]:
        """
        Makes the arrow of a row.

        Args:
            slot: The slot, which is what the list knows the row by.

        Returns:
            The widgets for the end of its row.

        """
        button = library.FlatIconButton(
            icon_path=resources.icon("chevron_right"),
            tool_tip="Select this material",
            hover_colour=self._colour,
        )
        button.clicked.connect(functools.partial(self._on_select, slot))
        return [button]

    # ------------------------------------------------------------------------------------------------------------------
    def _on_changed(self, *args: Any) -> None:
        """
        Refreshes when the mesh, the scene or the name of a material has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_select(self, slot: str, *args: Any) -> None:
        """
        Selects the material in a slot, so that its own traits can be seen.

        Args:
            slot: The slot, which is what the list knows the row by.
            *args: Whatever the signal passes, which is not used.

        """
        # -- The slots may have changed since the rows were shown
        materials = self._materials()
        material = materials[int(slot)] if int(slot) < len(materials) else None
        if material is not None:
            material.scene().selection().select_items(items=[material])


# ----------------------------------------------------------------------------------------------------------------------
def _is_in_scene(item: skinned_alive.Item) -> bool:
    """
    Says whether an item is in its scene, which it is not once it is deleted.

    Args:
        item: The item.

    Returns:
        True if it is there.

    """
    return item.scene().find_item(guid=item.guid()) is item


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
