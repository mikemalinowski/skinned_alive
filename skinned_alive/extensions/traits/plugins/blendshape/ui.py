"""
The widget for the targets of one blendshape. The blendshape trait gives it from
ui().

This never imports the trait: it is given the blendshape.
"""
import weakref
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- The domain which gives the colour
DOMAIN = "skinning"

# -- The size of the amount on each row
AMOUNT_SIZE = QtCore.QSize(48, 18)


# ----------------------------------------------------------------------------------------------------------------------
class BlendshapeTargetsWidget(QtWidgets.QWidget):
    """
    Lists the targets, each with its amount to drag. They can be added from other
    meshes, removed, renamed and moved. It is as tall as its targets need, and
    says so when the blendshape comes after a skin.

    The blendshape is held weakly.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, blendshape: Any, parent: QtWidgets.QWidget | None = None):
        """
        Shows the targets a blendshape has now, and follows its changes.

        Args:
            blendshape: The blendshape trait.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._blendshape_reference = weakref.ref(blendshape)
        self._colour = theme.domain_colour([DOMAIN])

        # -- The target the buttons work on, which only this widget knows of
        self._active: str | None = None

        # -- What each amount being edited was before, as {target name: amount}
        self._amounts_before: dict[str, float] = {}

        self._list = library.StackList(
            create_widgets=self._create_row_widgets,
            fits_rows=True,
            colour=self._colour,
            parent=self,
        )
        self._list.add_requested.connect(self._on_add_requested)
        self._list.remove_requested.connect(self._on_remove)
        self._list.renamed.connect(self._on_renamed)
        self._list.moved.connect(self._on_moved)
        self._list.activated.connect(self._on_activated)

        # -- Why the blendshape refused something, until the next change
        self._message = QtWidgets.QLabel(self)

        # -- Says that it comes after a skin, for as long as it does
        self._order_warning = QtWidgets.QLabel(self)
        for label in (self._message, self._order_warning):
            label.setWordWrap(True)
            label.setContentsMargins(8, 4, 8, 4)
            label.setStyleSheet(f"color: {self._colour.name()};")
            label.hide()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._order_warning)
        layout.addWidget(self._list)
        layout.addWidget(self._message)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        # -- What says that something shown has changed. A list kept from the start,
        # -- as Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so what disconnects them is a function which holds this.
        self._signals: list[Any] = []
        signals, on_changed = self._signals, self._on_changed
        self.destroyed.connect(lambda *args: _disconnect(signals=signals, slot=on_changed))

        self._refresh()

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows what the blendshape holds now.

        """
        self._refresh_timer.stop()
        blendshape = self._blendshape_reference()
        if blendshape is None:
            return

        targets = blendshape.targets()
        if self._active not in targets:
            self._active = next(iter(targets), None)
        self._list.set_rows(
            names=targets,
            active=self._active,
        )
        for target_name in targets:
            self._show_amount(blendshape=blendshape, target_name=target_name)

        skins = blendshape.skins_evaluated_before()
        self._order_warning.setText(
            "This is evaluated after a skin, so its targets will look wrong once the mesh is posed. "
            "Move it above the skin in the deformer stack.",
        )
        self._order_warning.setVisible(bool(skins))
        self._follow_signals(blendshape=blendshape)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_amount(self, blendshape: Any, target_name: str) -> None:
        """
        Shows the amount of one target.

        Args:
            blendshape: The blendshape trait.
            target_name: The name of the target.

        """
        button = self._amount_button(target_name=target_name)
        amount = blendshape.get_target_amount(target_name=target_name)
        is_driven = blendshape.amount_parameter(target_name=target_name).is_driven()

        # -- It goes from 0 to 1, or as far as the amount if a script or a file has
        # -- set one outside that. The range stays as it is during a drag.
        with QtCore.QSignalBlocker(button):
            if not button.dragging():
                button.set_min_value(min(0.0, amount))
                button.set_max_value(max(1.0, amount))
            button.set_value(amount)
        button.setEnabled(not is_driven)
        button.set_tool_tip("Something else drives this amount" if is_driven else "")

    # ------------------------------------------------------------------------------------------------------------------
    def _follow_signals(self, blendshape: Any) -> None:
        """
        Listens to the blendshape, and to the stack it is in now for its place
        there.

        Args:
            blendshape: The blendshape trait.

        """
        _disconnect(signals=self._signals, slot=self._on_changed)
        self._signals[:] = [
            blendshape.changed,
            blendshape.item().trait("deformer").changed,
        ]
        stack = blendshape.item().trait("hierarchical").parent()
        if stack is not None and stack.has_trait("deformer_stack"):
            self._signals.append(stack.trait("deformer_stack").changed)

        # -- An amount says when it gets or loses a driver, which may not change it
        self._signals.extend(
            [
                blendshape.amount_parameter(target_name=target_name).connection_changed
                for target_name in blendshape.targets()
            ],
        )
        for signal in self._signals:
            signal.connect(self._on_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_changed(self, *args: Any) -> None:
        """
        Refreshes when anything which is shown has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row_widgets(self, name: str) -> list[QtWidgets.QWidget]:
        """
        Makes the amount of a target.

        Args:
            name: The name of the target.

        Returns:
            The widgets for the end of its row.

        """
        button = library.NumberButton(
            label=f"Amount of {name}",
            value=0.0,
            min_value=0.0,
            max_value=1.0,
            reset_value=0.0,
            decimals=2,
            colour=self._colour,
        )
        button.setFixedSize(AMOUNT_SIZE)
        button.value_changed.connect(lambda amount: self._on_amount_previewed(target_name=name, amount=amount))
        button.drag_finished.connect(lambda amount: self._on_amount_committed(target_name=name, amount=amount))
        button.value_reset.connect(lambda amount: self._on_amount_committed(target_name=name, amount=amount))
        return [button]

    # ------------------------------------------------------------------------------------------------------------------
    def _amount_button(self, target_name: str) -> library.NumberButton:
        """
        Finds the amount of a target in the list.

        Args:
            target_name: The name of the target.

        Returns:
            The button.

        """
        return self._list.row_widgets(target_name)[0]

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _edit(self, change: Callable[[Any], None]) -> None:
        """
        Makes a change which the user asked for, and shows the outcome. If the
        blendshape refuses it, says why.

        Args:
            change: Makes the change. It is given the blendshape.

        """
        blendshape = self._blendshape_reference()
        if blendshape is None:
            return

        message = ""
        try:
            change(blendshape)
        except ValueError as error:
            message = str(error)

        self._message.setText(message)
        self._message.setVisible(bool(message))
        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def create_add_menu(self) -> QtWidgets.QMenu:
        """
        Lists the meshes whose shape could be a target, which are those with as
        many vertices as the one this deforms.

        Returns:
            The menu, which deletes itself when it closes.

        """
        menu = QtWidgets.QMenu(self)
        menu.setAttribute(QtCore.Qt.WA_DeleteOnClose)

        # -- A menu is a window, which does not take the palette of its parent
        menu.setPalette(theme.dark_palette())

        blendshape = self._blendshape_reference()
        deformed_mesh = blendshape.item().mesh() if blendshape is not None else None
        if deformed_mesh is not None:
            for mesh in deformed_mesh.scene().all_with_trait("mesh"):
                if mesh is deformed_mesh or mesh.vertex_count() != deformed_mesh.vertex_count():
                    continue
                action = menu.addAction(f"Shape of {mesh.name() or 'a mesh with no name'}")
                action.triggered.connect(lambda *args, guid=mesh.guid(): self._on_add(mesh_guid=guid))

        if menu.isEmpty():
            menu.addAction("There are no other meshes with the same number of vertices").setEnabled(False)
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add_requested(self) -> None:
        """
        Asks which mesh has the shape of the new target.

        """
        self.create_add_menu().popup(QtGui.QCursor.pos())

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add(self, mesh_guid: str) -> None:
        """
        Adds a target with the shape of a mesh, and makes it the active one.

        Args:
            mesh_guid: The guid of the mesh.

        """
        def add(blendshape: Any) -> None:
            """
            Adds the target, with a number after its name if that is taken.

            Args:
                blendshape: The blendshape trait.

            """
            mesh = blendshape.item().scene().find_item(guid=mesh_guid)
            if mesh is None:
                return
            name = first_name = mesh.name() or "target"
            number = 2
            while blendshape.has_target(target_name=name):
                name = f"{first_name} {number}"
                number += 1
            self._active = blendshape.add_target_from_mesh(mesh=mesh, target_name=name)

        self._edit(change=add)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove(self, name: str) -> None:
        """
        Removes a target.

        Args:
            name: The name of the target.

        """
        self._edit(change=lambda blendshape: blendshape.remove_target(target_name=name))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_renamed(self, name: str, new_name: str) -> None:
        """
        Renames a target, if the blendshape allows the name.

        Args:
            name: The name of the target.
            new_name: The name which was typed.

        """
        def rename(blendshape: Any) -> None:
            """
            Renames the target, which stays active if it was.

            Args:
                blendshape: The blendshape trait.

            """
            blendshape.rename_target(target_name=name, new_name=new_name)
            if self._active == name:
                self._active = new_name

        self._edit(change=rename)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_moved(self, name: str, index: int) -> None:
        """
        Moves a target.

        Args:
            name: The name of the target.
            index: Where to move it, counted from the top.

        """
        order = [
            target_name
            for target_name in self._list.rows()
            if target_name != name
        ]
        order.insert(index, name)
        self._edit(change=lambda blendshape: blendshape.set_target_order(target_names=order))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_activated(self, name: str) -> None:
        """
        Makes a target the one the buttons work on.

        Args:
            name: The name of the target.

        """
        self._active = name
        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_amount_previewed(self, target_name: str, amount: float) -> None:
        """
        Shows an amount while it is being changed, without recording it.

        Args:
            target_name: The name of the target.
            amount: The amount so far.

        """
        # -- A script may have removed it during the drag, or begun to drive it
        blendshape = self._blendshape_reference()
        if not _can_set_amount(blendshape=blendshape, target_name=target_name):
            return

        self._amounts_before.setdefault(target_name, blendshape.get_target_amount(target_name=target_name))
        with skinned_alive.undo_suspended():
            blendshape.set_target_amount(target_name=target_name, amount=amount)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_amount_committed(self, target_name: str, amount: float) -> None:
        """
        Records a whole edit of an amount as one step. The edit has already
        changed it, so put it back first, for undo to go to before the edit.

        Args:
            target_name: The name of the target.
            amount: The amount it should have.

        """
        before = self._amounts_before.pop(target_name, None)
        blendshape = self._blendshape_reference()
        if before is None or not _can_set_amount(blendshape=blendshape, target_name=target_name):
            return

        with skinned_alive.undo_suspended():
            blendshape.set_target_amount(target_name=target_name, amount=before)
        blendshape.set_target_amount(target_name=target_name, amount=amount)


# ----------------------------------------------------------------------------------------------------------------------
def _can_set_amount(blendshape: Any, target_name: str) -> bool:
    """
    Says whether the amount of a target can be set.

    Args:
        blendshape: The blendshape trait, or None if it is gone.
        target_name: The name of the target, which may be gone.

    Returns:
        True if it is there and nothing drives it.

    """
    if blendshape is None or not blendshape.has_target(target_name=target_name):
        return False
    return not blendshape.amount_parameter(target_name=target_name).is_driven()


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
