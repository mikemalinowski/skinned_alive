"""
The widget for the layers of one skin. The skin trait gives it from ui(), so
whatever shows a skin can show its layers without knowing how they work.

This never imports the skin trait: it is given the skin.
"""
import weakref
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.extensions.traits.plugins.skin.layer_factory import skin_layer_factory
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import pixmaps, theme

# -- What a new layer is called, before the user types a name
NEW_LAYER_NAME = "Layer"

# -- The domain which gives the colour
DOMAIN = "skinning"

# -- The size of the mark on a layer with a painted mask
MASK_MARK_SIZE = QtCore.QSize(14, 14)


# ----------------------------------------------------------------------------------------------------------------------
class SkinLayersWidget(QtWidgets.QWidget):
    """
    Lists the layers with the highest at the top and the base layer at the
    bottom. They can be added, removed, renamed, moved and made active, and
    their alphas changed. It is as tall as its layers need.

    The skin is held weakly.
    """

    # -- Emitted with the name of a layer clicked with ctrl held, once it is
    # -- active here. Whoever shows several skins makes the layer of that name
    # -- active on the others. It is emitted inside an undo chunk, so what is
    # -- done in answer is part of the same step.
    activated_everywhere = QtCore.Signal(str)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, skin: Any, parent: QtWidgets.QWidget | None = None):
        """
        Shows the layers a skin has now, and follows its changes.

        Args:
            skin: The skin trait.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._skin_reference = weakref.ref(skin)
        self._base_layer: str = skin.base_layer

        self._colour = theme.domain_colour([DOMAIN])
        self._list = library.StackList(
            pinned_bottom=1,
            create_widgets=self._create_row_widgets,
            create_menu=self._create_row_menu,
            fits_rows=True,
            colour=self._colour,
            parent=self,
        )
        self._list.add_requested.connect(self._on_add_requested)
        self._list.remove_requested.connect(self._on_remove)
        self._list.renamed.connect(self._on_renamed)
        self._list.moved.connect(self._on_moved)
        self._list.activated.connect(self._on_activated)
        self._list.ctrl_clicked.connect(self._on_ctrl_clicked)

        # -- The types a new layer can have, shown by the add button
        self._type_menu = QtWidgets.QMenu(self)
        self._type_menu.setPalette(theme.dark_palette())
        for layer_type in skin.layer_types():
            action = self._type_menu.addAction(f"{layer_type.capitalize()} layer")
            action.setData(layer_type)
        self._type_menu.triggered.connect(self._on_type_chosen)

        # -- Why the skin refused something, until the next change
        self._message = QtWidgets.QLabel(self)
        self._message.setWordWrap(True)
        self._message.setContentsMargins(8, 4, 8, 4)
        self._message.setStyleSheet(f"color: {self._colour.name()};")
        self._message.hide()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._list)
        layout.addWidget(self._message)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)

        # -- One change to the skin can emit many signals, so refresh once they
        # -- are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        # -- Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so this is a function which holds what it needs
        changed, on_changed = skin.changed, self._on_skin_changed
        changed.connect(on_changed)
        self.destroyed.connect(lambda *args: changed.disconnect(on_changed))

        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def take_buttons(self) -> list[QtWidgets.QWidget]:
        """
        Gives the buttons to add a layer and to remove the active one, for
        whoever shows this to put in a heading. Until this is called they are
        below the layers, with those to move a layer.

        Returns:
            The add button and the remove button.

        """
        return self._list.take_buttons()

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows what the skin holds now.

        """
        self._refresh_timer.stop()
        skin = self._skin_reference()
        if skin is None:
            return

        # -- The skin has its lowest layer first, and the list its highest
        layers = skin.layers()
        self._list.set_rows(
            names=layers[::-1],
            active=skin.active_layer(),
            tool_tips={
                layer_name: f"{skin.get_layer_type(layer_name).capitalize()} layer"
                for layer_name in layers
            },
            icons={
                layer_name: skin_layer_factory().request(skin.get_layer_type(layer_name)).icon
                for layer_name in layers
            },
        )
        for layer_name in layers[1:]:
            button = self._alpha_button(layer_name=layer_name)
            button.set_value(skin.get_layer_alpha(layer_name))
            self._list.row_widgets(layer_name)[0].setVisible(skin.has_painted_mask(layer_name=layer_name))

            # -- An alpha which something else drives can not be set
            button.setEnabled(not skin.parameter(f"layer.{layer_name}.alpha").is_driven())

    # ------------------------------------------------------------------------------------------------------------------
    def _on_skin_changed(self, *args: Any) -> None:
        """
        Refreshes when anything about the skin has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row_widgets(self, name: str) -> list[QtWidgets.QWidget]:
        """
        Makes the mark for a painted mask, which only shows when there is one, and
        the alpha of a layer.

        Args:
            name: The name of the layer.

        Returns:
            The widgets for the end of its row. The base layer has none, as it
            is always used in full.

        """
        if name == self._base_layer:
            return []

        button = library.AlphaButton(
            value=self._skin_reference().get_layer_alpha(name),
            colour=self._colour,
        )
        button.previewed.connect(lambda alpha: self._on_alpha_previewed(layer_name=name, alpha=alpha))
        button.committed.connect(
            lambda before, after: self._on_alpha_committed(
                layer_name=name,
                before=before,
                after=after,
            ),
        )

        mask_mark = QtWidgets.QLabel()
        mask_mark.setPixmap(
            pixmaps.tinted_pixmap(
                path=resources.icon("mask"),
                size=MASK_MARK_SIZE,
                colour=self._colour,
                device_pixel_ratio=self.devicePixelRatioF(),
            ),
        )
        mask_mark.setToolTip("The mask of this layer hides some of it")
        mask_mark.hide()
        return [
            mask_mark,
            button,
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row_menu(self, name: str) -> library.ContextMenu:
        """
        Makes the menu for a right-click on a layer.

        Args:
            name: The name of the layer.

        Returns:
            The menu, whose entries can not be chosen when they would do nothing.

        """
        skin = self._skin_reference()
        reason = "the base layer has no mask" if name == self._base_layer else ""
        is_painted = skin is not None and skin.has_layer(name) and skin.has_painted_mask(layer_name=name)

        menu = library.ContextMenu()
        menu.add_item(
            label="Reset Mask",
            callback=lambda: self._edit(change=lambda skin: skin.reset_layer_mask(layer_name=name)),
            disabled_reason=reason or ("" if is_painted else "nothing is hidden"),
        )
        menu.add_item(
            label="Invert Mask",
            callback=lambda: self._edit(change=lambda skin: skin.invert_layer_mask(layer_name=name)),
            disabled_reason=reason,
        )
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    def _alpha_button(self, layer_name: str) -> library.AlphaButton:
        """
        Finds the alpha of a layer in the list.

        Args:
            layer_name: The name of the layer, which can not be the base layer.

        Returns:
            The button.

        """
        return self._list.row_widgets(layer_name)[-1]

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _edit(self, change: Callable[[Any], None]) -> bool:
        """
        Makes a change which the user asked for, and shows the outcome. If the
        skin refuses it, says why.

        Args:
            change: Makes the change. It is given the skin.

        Returns:
            True if the change was made.

        """
        skin = self._skin_reference()
        if skin is None:
            return False

        message = ""
        try:
            change(skin)
        except ValueError as error:
            message = str(error)

        self._message.setText(message)
        self._message.setVisible(bool(message))
        self._refresh()
        return not message

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add_requested(self) -> None:
        """
        Asks which type of layer to add, when there is more than one.

        """
        actions = self._type_menu.actions()
        if len(actions) == 1:
            self._on_type_chosen(action=actions[0])
        else:
            self._type_menu.popup(QtGui.QCursor.pos())

    # ------------------------------------------------------------------------------------------------------------------
    def _on_type_chosen(self, action: QtGui.QAction) -> None:
        """
        Adds a layer at the top and makes it active, then lets the user name it.

        Args:
            action: The entry of the menu which holds the type.

        """
        skin = self._skin_reference()
        if skin is None:
            return

        number = 1
        while skin.has_layer(f"{NEW_LAYER_NAME} {number}"):
            number += 1
        name = f"{NEW_LAYER_NAME} {number}"

        with skinned_alive.undo_chunk("Add skin layer"):
            skin.add_layer(
                layer_name=name,
                layer_type=action.data(),
            )
            skin.set_active_layer(name)

        self._message.hide()
        self._refresh()
        self._list.edit_name(name=name)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove(self, name: str) -> None:
        """
        Removes a layer.

        Args:
            name: The name of the layer.

        """
        self._edit(change=lambda skin: skin.remove_layer(name))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_renamed(self, name: str, new_name: str) -> None:
        """
        Renames a layer, if the skin allows the name.

        Args:
            name: The name of the layer.
            new_name: The name which was typed.

        """
        # -- The row is a new one, so tell it what a muted alpha goes back to
        restore_value = self._alpha_button(layer_name=name).restore_value()
        if self._edit(change=lambda skin: skin.rename_layer(name, new_name)):
            self._alpha_button(layer_name=new_name).set_restore_value(value=restore_value)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_moved(self, name: str, index: int) -> None:
        """
        Moves a layer.

        Args:
            name: The name of the layer.
            index: Where to move it, counted from the top.

        """
        from_top = [
            layer_name
            for layer_name in self._list.rows()
            if layer_name not in (name, self._base_layer)
        ]
        from_top.insert(index, name)
        self._edit(change=lambda skin: skin.set_layer_order(from_top[::-1]))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_activated(self, name: str) -> None:
        """
        Makes a layer active.

        Args:
            name: The name of the layer.

        """
        self._edit(change=lambda skin: skin.set_active_layer(name))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_ctrl_clicked(self, name: str) -> None:
        """
        Makes a layer active, and asks for the same on any other skins shown.

        Args:
            name: The name of the layer.

        """
        with skinned_alive.undo_chunk("Set active skin layer"):
            self._on_activated(name=name)
            self.activated_everywhere.emit(name)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_alpha_previewed(self, layer_name: str, alpha: float) -> None:
        """
        Shows an alpha while it is being dragged, without recording it.

        Args:
            layer_name: The name of the layer.
            alpha: The alpha so far.

        """
        # -- A script may have removed it during the drag
        skin = self._skin_reference()
        if skin is None or not skin.has_layer(layer_name):
            return

        with skinned_alive.undo_suspended():
            skin.set_layer_alpha(layer_name, alpha)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_alpha_committed(self, layer_name: str, before: float, after: float) -> None:
        """
        Records a whole edit of an alpha as one step. A drag has already changed
        it, so put it back first, for undo to go to before the drag.

        Args:
            layer_name: The name of the layer.
            before: The alpha before the edit.
            after: The alpha it should have.

        """
        self._on_alpha_previewed(
            layer_name=layer_name,
            alpha=before,
        )
        skin = self._skin_reference()
        if skin is not None and skin.has_layer(layer_name):
            skin.set_layer_alpha(layer_name, after)
