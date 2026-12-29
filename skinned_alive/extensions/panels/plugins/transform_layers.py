"""
The Transform Layers panel, which shows the layers every transform in the scene
has. They belong to the transform stack, of which a scene has one at most. The
panel shows what the stack holds, and asks it for every change.
"""
import weakref
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.extensions.traits.base import trait_factory
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- What a new layer is called, before the user types a name
NEW_LAYER_NAME = "Layer"

# -- What the base layer is shown as
BASE_LAYER_LABEL = "Bind Transform"


# ----------------------------------------------------------------------------------------------------------------------
class TransformLayersPanel(skinned_alive.Panel):
    """
    Lists the layers with the highest at the top and the base layer at the
    bottom. They can be added, removed, renamed, moved, reset and made active,
    and their alphas changed.
    """

    identifier = "transform_layers"
    label = "Transform Layers"
    icon = resources.icon("stack")
    menu_path = "Window/Panels/Transform Layers"
    expose_to_domains = ["transformation"]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application, parent=None):
        """
        Builds the list, and what is shown in its place when the scene has no
        transform stack.

        Args:
            application: The App whose scene to show.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )
        self._colour = theme.domain_colour(self.expose_to_domains)
        self._base_layer: str = trait_factory().request("transform").base_layer

        # -- The signals of the scene and the stack being listened to. The panel
        # -- does not hold on to either of those.
        self._scene_signals: list[Any] = []
        self._stack_signal: Any = None
        self._stack_reference: weakref.ref | None = None

        self._list = library.StackList(
            pinned_bottom=1,
            create_widgets=self._create_row_widgets,
            create_menu=self._create_row_menu,
            colour=self._colour,
            parent=self,
        )
        self._list.add_requested.connect(self._on_add)
        self._list.remove_requested.connect(self._on_remove)
        self._list.renamed.connect(self._on_renamed)
        self._list.moved.connect(self._on_moved)
        self._list.activated.connect(self._on_activated)

        # -- Why the stack refused something or left some of it, until the next change
        self._message = QtWidgets.QLabel(self)
        self._message.setWordWrap(True)
        self._message.setContentsMargins(8, 4, 8, 4)
        self._message.setStyleSheet(f"color: {self._colour.name()};")
        self._message.hide()

        layers_page = QtWidgets.QWidget(self)
        layers_layout = QtWidgets.QVBoxLayout(layers_page)
        layers_layout.setContentsMargins(0, 0, 0, 0)
        layers_layout.setSpacing(0)
        layers_layout.addWidget(self._list, 1)
        layers_layout.addWidget(self._message)

        self._create_button = QtWidgets.QPushButton("Create transform stack", self)
        self._create_button.clicked.connect(self._on_create_stack)
        explanation = QtWidgets.QLabel("This scene has no transform stack.", self)
        explanation.setAlignment(QtCore.Qt.AlignCenter)
        explanation.setWordWrap(True)

        empty_page = QtWidgets.QWidget(self)
        empty_layout = QtWidgets.QVBoxLayout(empty_page)
        empty_layout.addStretch(1)
        empty_layout.addWidget(explanation)
        empty_layout.addWidget(self._create_button, 0, QtCore.Qt.AlignCenter)
        empty_layout.addStretch(1)

        self._pages = QtWidgets.QStackedWidget(self)
        self._pages.addWidget(empty_page)
        self._pages.addWidget(layers_page)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._pages)

        # -- One change to the stack emits many signals, so refresh once they are
        # -- over. A file being merged is also only loaded by then.
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        self.listen(signal=application.scene_changed, slot=self._set_scene)
        self._set_scene(scene=application.scene())

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _set_scene(self, scene: skinned_alive.Scene) -> None:
        """
        Shows another scene.

        Args:
            scene: The scene.

        """
        for signal in self._scene_signals:
            self.stop_listening(signal=signal, slot=self._on_item_changed)

        self._scene_signals = [scene.item_added, scene.item_removed]
        for signal in self._scene_signals:
            self.listen(signal=signal, slot=self._on_item_changed)

        self._message.hide()
        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _stack(self) -> skinned_alive.Item | None:
        """
        Gives the transform stack being shown.

        Returns:
            The item, or None if the scene has none.

        """
        return self._stack_reference() if self._stack_reference is not None else None

    # ------------------------------------------------------------------------------------------------------------------
    def _set_stack(self, stack: skinned_alive.Item | None) -> None:
        """
        Shows another transform stack.

        Args:
            stack: The item, or None if the scene has none.

        """
        if stack is self._stack():
            return

        if self._stack_signal is not None:
            self.stop_listening(signal=self._stack_signal, slot=self._on_stack_changed)
            self._stack_signal = None

        # -- The rows of the stack before are not kept, even with the same names
        self._list.set_rows(names=[])
        self._stack_reference = weakref.ref(stack) if stack is not None else None
        if stack is not None:
            self._stack_signal = stack.trait("transform_stack").changed
            self.listen(signal=self._stack_signal, slot=self._on_stack_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows what the scene holds now.

        """
        self._refresh_timer.stop()
        stacks = self.application().scene().items_with_traits("transform_stack")
        stack = stacks[0] if stacks else None
        self._set_stack(stack=stack)
        self._pages.setCurrentIndex(0 if stack is None else 1)
        if stack is None:
            return

        # -- The stack has its lowest layer first, and the list its highest
        layers = stack.layers()
        self._list.set_rows(
            names=[*reversed(layers), self._base_layer],
            active=stack.active_layer() or self._base_layer,
            labels={self._base_layer: BASE_LAYER_LABEL},
        )
        for layer_name in layers:
            button = self._alpha_button(layer_name=layer_name)
            button.set_value(stack.get_layer_alpha(layer_name))

            # -- An alpha which something else drives can not be set
            alpha = stack.trait("transform_stack").parameter(f"layer.{layer_name}.alpha")
            button.setEnabled(not alpha.is_driven())

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row_widgets(self, name: str) -> list[QtWidgets.QWidget]:
        """
        Makes the alpha of a layer.

        Args:
            name: The name of the layer.

        Returns:
            The widgets for the end of its row. The base layer has none, as it
            is always used in full.

        """
        if name == self._base_layer:
            return []

        button = library.AlphaButton(
            value=self._stack().get_layer_alpha(name),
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
        return [button]

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row_menu(self, name: str) -> library.ContextMenu | None:
        """
        Makes the menu for a right-click on a layer.

        Args:
            name: The name of the layer.

        Returns:
            The menu. The base layer has none, as resetting it would lose the
            bind pose.

        """
        if name == self._base_layer:
            return None

        menu = library.ContextMenu()
        menu.add_item(
            label="Reset Transforms",
            callback=lambda: self._on_reset(name=name),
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
        return self._list.row_widgets(layer_name)[0]

    # ------------------------------------------------------------------------------------------------------------------
    def _edit(self, change: Callable[[], None]) -> bool:
        """
        Makes a change which the user asked for, and shows the outcome. If the
        stack refuses it, says why.

        Args:
            change: Makes the change.

        Returns:
            True if the change was made.

        """
        message = ""
        try:
            change()
        except ValueError as error:
            message = str(error)

        self._message.setText(message)
        self._message.setVisible(bool(message))
        self._refresh()
        return not message

    # -- What the scene says
    # ------------------------------------------------------------------------------------------------------------------
    def _on_item_changed(self, item: skinned_alive.Item) -> None:
        """
        Refreshes when a transform stack joins or leaves the scene. Any other
        item is passed over, as there can be thousands.

        Args:
            item: The item.

        """
        if item.has_trait("transform_stack"):
            self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_stack_changed(self, *args) -> None:
        """
        Refreshes when anything about the stack has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_create_stack(self) -> None:
        """
        Adds a transform stack to the scene.

        """
        with skinned_alive.undo_chunk("Create transform stack"):
            stack = self.application().scene().add_item("transform_stack")
            stack.set_name("transform_stack")
        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add(self) -> None:
        """
        Adds a layer at the top and makes it active, then lets the user name it.

        """
        # -- A transform can have layers of its own, which must not be taken over
        transforms = self._stack().transforms()
        number = 1
        while self._stack_uses(f"{NEW_LAYER_NAME} {number}", transforms=transforms):
            number += 1
        name = f"{NEW_LAYER_NAME} {number}"

        with skinned_alive.undo_chunk("Add transform layer"):
            self._stack().add_layer(name)
            self._stack().set_active_layer(name)

        self._message.hide()
        self._refresh()
        self._list.edit_name(name=name)

    # ------------------------------------------------------------------------------------------------------------------
    def _stack_uses(self, layer_name: str, transforms: list[skinned_alive.Item]) -> bool:
        """
        Says whether the stack or any transform has a layer of this name.

        Args:
            layer_name: The name.
            transforms: The transforms of the scene.

        Returns:
            True if it is taken.

        """
        return layer_name in self._stack().layers() or any(
            transform.has_layer(layer_name)
            for transform in transforms
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove(self, name: str) -> None:
        """
        Removes a layer.

        Args:
            name: The name of the layer.

        """
        self._edit(change=lambda: self._stack().remove_layer(name))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_reset(self, name: str) -> None:
        """
        Puts every transform back to the identity on a layer, and says if any
        could not be.

        Args:
            name: The name of the layer.

        """
        driven = []
        if self._edit(change=lambda: driven.extend(self._stack().reset_layer(name))) and driven:
            names = skinned_alive.library("transforms").names_text(items=driven)
            self._message.setText(f"Something else drives {names}, so not all of it was reset")
            self._message.show()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_renamed(self, name: str, new_name: str) -> None:
        """
        Renames a layer, if the stack allows the name.

        Args:
            name: The name of the layer.
            new_name: The name which was typed.

        """
        # -- The row is a new one, so tell it what a muted alpha goes back to
        restore_value = self._alpha_button(layer_name=name).restore_value()
        if self._edit(change=lambda: self._stack().rename_layer(name, new_name)):
            self._alpha_button(layer_name=new_name).set_restore_value(value=restore_value)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_moved(self, name: str, index: int) -> None:
        """
        Moves a layer.

        Args:
            name: The name of the layer.
            index: Where to move it, counted from the top.

        """
        from_lowest = len(self._stack().layers()) - 1 - index
        self._edit(change=lambda: self._stack().set_layer_index(name, from_lowest))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_activated(self, name: str) -> None:
        """
        Makes a layer active.

        Args:
            name: The name of the layer. The base layer is the one in use when
                the stack has no active layer.

        """
        layer_name = None if name == self._base_layer else name
        self._edit(change=lambda: self._stack().set_active_layer(layer_name))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_alpha_previewed(self, layer_name: str, alpha: float) -> None:
        """
        Shows an alpha while it is being dragged, without recording it.

        Args:
            layer_name: The name of the layer.
            alpha: The alpha so far.

        """
        # -- A script may have removed it during the drag
        stack = self._stack()
        if stack is None or layer_name not in stack.layers():
            return

        with skinned_alive.undo_suspended():
            stack.set_layer_alpha(layer_name, alpha)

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
        stack = self._stack()
        if stack is not None and layer_name in stack.layers():
            stack.set_layer_alpha(layer_name, after)
