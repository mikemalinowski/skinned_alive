"""
The Skin Layers panel, which shows the layers of several skins at once. Skins can
have different layers, and an edit goes to the active layer of each skin.

The layers themselves are shown by a widget each skin gives, so nothing here
knows how they work.
"""
import weakref
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import pixmaps, theme


# ----------------------------------------------------------------------------------------------------------------------
class GroupHeader(QtWidgets.QWidget):
    """
    The heading of a skin: an arrow, the name of the mesh, and the buttons for
    its layers. A click anywhere but on a button asks for it to be collapsed or
    expanded.
    """

    clicked = QtCore.Signal()

    HEIGHT = 24
    ICON_SIZE = QtCore.QSize(14, 14)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, colour: QtGui.QColor, parent: QtWidgets.QWidget | None = None):
        """
        Lays out the heading, expanded and with no name.

        Args:
            colour: The colour of the active layer's name.
            parent: The parent widget.

        """
        super().__init__(parent)
        self.setFixedHeight(self.HEIGHT)

        self._arrow = QtWidgets.QLabel(self)

        # -- A long name gives way to the buttons
        self._title = QtWidgets.QLabel(self)
        self._title.setStyleSheet(f"color: {theme.TEXT_STRONG.name()};")
        self._title.setMinimumWidth(0)
        self._title.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored,
            QtWidgets.QSizePolicy.Preferred,
        )

        # -- What is active, for while the layers can not be seen
        self._active_label = QtWidgets.QLabel(self)
        self._active_label.setStyleSheet(f"color: {colour.name()};")

        self._layout = QtWidgets.QHBoxLayout(self)
        self._layout.setContentsMargins(5, 0, 5, 0)
        self._layout.setSpacing(2)
        self._layout.addWidget(self._arrow)
        self._layout.addSpacing(3)
        self._layout.addWidget(self._title, 1)
        self._layout.addWidget(self._active_label)
        self.set_collapsed(collapsed=False)

    # ------------------------------------------------------------------------------------------------------------------
    def add_buttons(self, buttons: list[QtWidgets.QWidget]) -> None:
        """
        Puts buttons at the end.

        Args:
            buttons: The buttons, from left to right.

        """
        for button in buttons:
            self._layout.addWidget(button)

    # ------------------------------------------------------------------------------------------------------------------
    def title(self) -> str:
        """
        Gives the name shown.

        Returns:
            The text.

        """
        return self._title.text()

    # ------------------------------------------------------------------------------------------------------------------
    def set_text(self, title: str, active_layer: str) -> None:
        """
        Sets what the heading says.

        Args:
            title: The name to show.
            active_layer: The name of the active layer, which is only seen while
                the group is collapsed.

        """
        self._title.setText(title)
        self._title.setToolTip(title)
        self._active_label.setText(active_layer)

    # ------------------------------------------------------------------------------------------------------------------
    def set_collapsed(self, collapsed: bool) -> None:
        """
        Turns the arrow, and shows the active layer while collapsed.

        Args:
            collapsed: True when the layers are hidden.

        """
        self._arrow.setPixmap(self._pixmap(icon="chevron_right" if collapsed else "chevron_down"))
        self._active_label.setVisible(collapsed)

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Takes the press, so that its release comes here too.

        Args:
            event: The mouse event.

        """
        event.setAccepted(event.button() == QtCore.Qt.LeftButton)

    # ------------------------------------------------------------------------------------------------------------------
    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Counts as a click when it is on the heading.

        Args:
            event: The mouse event.

        """
        if event.button() == QtCore.Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def enterEvent(self, event: QtGui.QEnterEvent) -> None:  # noqa: N802
        """
        Draws it lighter while the pointer is over it.

        Args:
            event: The enter event.

        """
        super().enterEvent(event)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def leaveEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        """
        Draws it as usual again.

        Args:
            event: The leave event.

        """
        super().leaveEvent(event)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Fills the band.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), theme.SECTION_HOVER if self.underMouse() else theme.SECTION)
        painter.end()

    # ------------------------------------------------------------------------------------------------------------------
    def _pixmap(self, icon: str) -> QtGui.QPixmap:
        """
        Draws one of the icons.

        Args:
            icon: The name of the icon.

        Returns:
            The pixmap.

        """
        return pixmaps.tinted_pixmap(
            path=resources.icon(icon),
            size=self.ICON_SIZE,
            colour=theme.TEXT_DIM,
            device_pixel_ratio=self.devicePixelRatioF(),
        )


# ----------------------------------------------------------------------------------------------------------------------
class SkinGroup(QtWidgets.QWidget):
    """
    One skin of the panel: a heading with the name of its mesh, and its layers
    below, which can be collapsed.
    """

    # -- As for the widget of the skin, the name of a layer to make active on
    # -- every skin shown
    activated_everywhere = QtCore.Signal(str)

    # -- Emitted when the user or a button collapsed or expanded it
    collapse_toggled = QtCore.Signal(bool)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        skin: Any,
        colour: QtGui.QColor,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Asks the skin for its widget.

        Args:
            skin: The skin trait, which is held weakly.
            colour: The colour of the panel.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._skin_reference = weakref.ref(skin)
        self._collapsed = False

        self.layers_widget = skin.ui()
        self.layers_widget.activated_everywhere.connect(self.activated_everywhere)

        add_button, remove_button = self.layers_widget.take_buttons()
        self.header = GroupHeader(
            colour=colour,
            parent=self,
        )
        self.header.add_buttons([add_button, remove_button])
        self.header.clicked.connect(self._on_header_clicked)

        # -- A new layer is named in its row, which has to be seen for that
        add_button.clicked.connect(lambda: self.set_collapsed(collapsed=False))

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.layers_widget)

    # ------------------------------------------------------------------------------------------------------------------
    def skin(self) -> Any:
        """
        Gives the skin this shows.

        Returns:
            The skin trait, or None if it no longer exists.

        """
        return self._skin_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def title(self) -> str:
        """
        Gives the text of the heading.

        Returns:
            The text.

        """
        return self.header.title()

    # ------------------------------------------------------------------------------------------------------------------
    def is_collapsed(self) -> bool:
        """
        Says whether the layers are hidden.

        Returns:
            True if they are.

        """
        return self._collapsed

    # ------------------------------------------------------------------------------------------------------------------
    def set_collapsed(self, collapsed: bool) -> None:
        """
        Hides or shows the layers.

        Args:
            collapsed: True to hide them.

        """
        if collapsed == self._collapsed:
            return
        self._collapsed = collapsed
        self.header.set_collapsed(collapsed=collapsed)
        self.layers_widget.setVisible(not collapsed)
        self.collapse_toggled.emit(collapsed)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_header_clicked(self) -> None:
        """
        Collapses the group, or expands it again.

        """
        self.set_collapsed(collapsed=not self._collapsed)


# ----------------------------------------------------------------------------------------------------------------------
class AddLayerPopup(QtWidgets.QFrame):
    """
    Asks for the name and the type of a layer to add to every mesh shown. It
    closes when the user clicks elsewhere or presses escape.
    """

    # -- The name and the type
    add_requested = QtCore.Signal(str, str)

    WIDTH = 250

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        layer_types: list[str],
        meshes_without: Callable[[str], int],
        colour: QtGui.QColor,
        parent: QtWidgets.QWidget,
    ):
        """
        Lays out the popup, with the first type chosen.

        Args:
            layer_types: The types there are to choose from.
            meshes_without: Called with a name, for how many meshes do not have
                a layer of that name.
            colour: The colour of the type which is chosen.
            parent: The parent widget.

        """
        super().__init__(parent, QtCore.Qt.Popup)
        self._meshes_without = meshes_without

        # -- A window does not take the palette of its parent
        self.setPalette(theme.dark_palette())

        # -- Clicking the button which opened it closes it, and no more
        self.setAttribute(QtCore.Qt.WA_NoMouseReplay)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setFixedWidth(self.WIDTH)

        self._name_field = QtWidgets.QLineEdit(self)
        self._name_field.setPlaceholderText("Name of the layer")
        self._name_field.textChanged.connect(self._on_name_changed)
        self._name_field.returnPressed.connect(self._submit)

        self._type_group = QtWidgets.QButtonGroup(self)
        type_row = QtWidgets.QHBoxLayout()
        type_row.setSpacing(0)
        chosen = theme.mixed(colour=colour, background=theme.ROW, amount=0.35).name()
        style = (
            f"QPushButton {{ background: {theme.FIELD.name()}; color: {theme.TEXT.name()}; "
            f"border: 1px solid {theme.LINE.name()}; padding: 4px; }} QPushButton:checked {{ background: {chosen}; }}"
        )
        for layer_type in layer_types:
            button = QtWidgets.QPushButton(layer_type.capitalize(), self)
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setProperty("layer_type", layer_type)
            button.setStyleSheet(style)
            self._type_group.addButton(button)
            type_row.addWidget(button, 1)
        self._type_group.buttons()[0].setChecked(True)

        self._note = QtWidgets.QLabel(self)
        self._note.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")
        self._add_button = QtWidgets.QPushButton("Add", self)
        self._add_button.clicked.connect(self._submit)

        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.addWidget(self._note, 1)
        bottom_row.addWidget(self._add_button)

        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addRow("Name", self._name_field)
        layout.addRow("Type", type_row)
        layout.addRow(bottom_row)
        self._on_name_changed()
        self._name_field.setFocus()

    # ------------------------------------------------------------------------------------------------------------------
    def _name(self) -> str:
        """
        Gives the name typed so far.

        Returns:
            The name, without spaces round it.

        """
        return self._name_field.text().strip()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_name_changed(self, *args: Any) -> None:
        """
        Says how many meshes would get the layer.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        name = self._name()
        count = self._meshes_without(name)
        self._note.setText(
            f"Goes on {count} mesh{'' if count == 1 else 'es'}" if count else "Every mesh has this already"
        )
        self._add_button.setEnabled(bool(name and count))

    # ------------------------------------------------------------------------------------------------------------------
    def _submit(self) -> None:
        """
        Asks for the layer and closes, if there is anything to add.

        """
        if not self._add_button.isEnabled():
            return
        name = self._name()
        layer_type = self._type_group.checkedButton().property("layer_type")
        self.close()
        self.add_requested.emit(name, layer_type)


# ----------------------------------------------------------------------------------------------------------------------
class SkinLayersPanel(skinned_alive.Panel):
    """
    Shows the skins of the selected vertices, or every skin when none are
    selected. The header says "mixed" when their active layers have different
    names, as an edit across them then goes to different layers.

    The buttons at the top add and remove a layer on every skin shown.
    """

    identifier = "skin_layers"
    label = "Skin Layers"
    icon = resources.icon("stack")
    menu_path = "Window/Panels/Skin Layers"
    expose_to_domains = ["skinning"]
    required_libraries = ["skinning"]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application, parent=None):
        """
        Builds the groups for the scene of the application.

        Args:
            application: The App whose scene to show.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )
        # -- From the top, and only made or removed when the skins shown change
        self._groups: list[SkinGroup] = []
        self._colour = theme.domain_colour(self.expose_to_domains)

        # -- Kept here, as a group goes away while its skin is not in scope
        self._collapsed_skins: weakref.WeakSet = weakref.WeakSet()

        # -- Only there once the header has asked for it
        self._mixed_label: QtWidgets.QLabel | None = None
        self._mixed = False

        self._add_button = self._create_button(
            icon="plus",
            tool_tip="Add a layer to every mesh shown",
        )
        self._add_button.clicked.connect(self._on_add_clicked)
        self._remove_button = self._create_button(
            icon="minus",
            tool_tip="Remove a layer from every mesh shown",
        )
        self._remove_menu = QtWidgets.QMenu(self)
        self._remove_menu.setPalette(theme.dark_palette())
        self._remove_menu.aboutToShow.connect(self._populate_remove_menu)
        self._remove_menu.triggered.connect(self._on_remove_chosen)
        self._remove_button.clicked.connect(self._on_remove_clicked)

        # -- In line with the buttons of the meshes, as they do the same for all
        heading = QtWidgets.QLabel("All meshes", self)
        heading.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")

        top_row = QtWidgets.QHBoxLayout()
        top_row.setContentsMargins(24, 2, 5, 2)
        top_row.setSpacing(2)
        top_row.addWidget(heading, 1)
        top_row.addWidget(self._add_button)
        top_row.addWidget(self._remove_button)

        self._empty_label = QtWidgets.QLabel("This scene has no skins.", self)
        self._empty_label.setAlignment(QtCore.Qt.AlignCenter)
        self._empty_label.setContentsMargins(8, 18, 8, 18)

        container = QtWidgets.QWidget(self)
        self._group_layout = QtWidgets.QVBoxLayout(container)
        self._group_layout.setContentsMargins(0, 0, 0, 0)
        self._group_layout.setSpacing(1)
        self._group_layout.addStretch(1)

        scroll_area = QtWidgets.QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll_area.setWidget(container)
        scroll_area.verticalScrollBar().setStyleSheet(theme.SCROLL_BAR_STYLE)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(top_row)
        layout.addWidget(self._empty_label)
        layout.addWidget(scroll_area, 1)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def header_widgets(self) -> list[QtWidgets.QWidget]:
        """
        Gives the note which says that the active layers differ.

        Returns:
            The label, which is hidden while they are the same.

        """
        self._mixed_label = QtWidgets.QLabel("mixed")
        self._mixed_label.setStyleSheet(f"color: {self._colour.name()};")
        self._mixed_label.setToolTip("The skins shown have different active layers")
        self._mixed_label.setVisible(self._mixed)
        return [self._mixed_label]

    # ------------------------------------------------------------------------------------------------------------------
    def groups(self) -> list[SkinGroup]:
        """
        Gives what is shown for each skin.

        Returns:
            The groups, from the top.

        """
        return list(self._groups)

    # ------------------------------------------------------------------------------------------------------------------
    def is_mixed(self) -> bool:
        """
        Says whether the skins shown have different active layers.

        Returns:
            True if they do.

        """
        return self._mixed

    # ------------------------------------------------------------------------------------------------------------------
    def _create_button(self, icon: str, tool_tip: str) -> library.FlatIconButton:
        """
        Makes one of the buttons at the top.

        Args:
            icon: The name of its icon.
            tool_tip: What it does.

        Returns:
            The button.

        """
        return library.FlatIconButton(
            icon_path=resources.icon(icon),
            tool_tip=tool_tip,
            hover_colour=self._colour,
            parent=self,
        )

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows the skins in scope, and what they hold now.

        """
        self._refresh_timer.stop()
        scene = self.application().scene()
        found = skinned_alive.library("skinning").skins_in_selection(
            selection=scene.selection(),
            everything_when_empty=True,
        )
        skins = [
            skin
            for skin, _ in found
        ]
        self._set_skins(skins=skins)
        self._update_titles()
        self._follow_scene(scene=scene)

        self._empty_label.setVisible(not skins)
        self._add_button.setEnabled(bool(skins))
        self._remove_button.setEnabled(
            bool(skinned_alive.library("skinning").removable_layers(skins=skins)),
        )
        self.set_subtitle(f"{len(skins)} skin{'' if len(skins) == 1 else 's'}" if skins else "")

        active_layers = {
            skin.active_layer()
            for skin in skins
        }
        self._mixed = len(active_layers) > 1
        if self._mixed_label is not None:
            self._mixed_label.setVisible(self._mixed)

    # ------------------------------------------------------------------------------------------------------------------
    def _set_skins(self, skins: list[Any]) -> None:
        """
        Shows a group for each skin. Those which are there already are kept, so
        that this can happen while the user is dragging something in one.

        Args:
            skins: The skin traits, from the top.

        """
        existing = {
            group.skin(): group
            for group in self._groups
        }
        self._groups = [
            existing.pop(skin, None) or self._create_group(skin=skin)
            for skin in skins
        ]
        for group in existing.values():
            self._group_layout.removeWidget(group)
            group.hide()
            group.deleteLater()

        # -- Only move what is out of place, so that nothing loses the focus
        for index, group in enumerate(self._groups):
            if self._group_layout.indexOf(group) != index:
                self._group_layout.removeWidget(group)
                self._group_layout.insertWidget(index, group)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_group(self, skin: Any) -> SkinGroup:
        """
        Makes the group for a skin.

        Args:
            skin: The skin trait.

        Returns:
            The group.

        """
        group = SkinGroup(
            skin=skin,
            colour=self._colour,
            parent=self,
        )
        group.set_collapsed(collapsed=skin in self._collapsed_skins)
        group.collapse_toggled.connect(lambda collapsed: self._on_collapse_toggled(group=group, collapsed=collapsed))
        group.activated_everywhere.connect(self._on_activated_everywhere)
        return group

    # ------------------------------------------------------------------------------------------------------------------
    def _update_titles(self) -> None:
        """
        Names each group after its mesh, and after the skin as well where a mesh
        has more than one.

        """
        meshes = [
            group.skin().item().trait("deformer").mesh()
            for group in self._groups
        ]
        for group, mesh in zip(self._groups, meshes):
            title = mesh.name()
            if meshes.count(mesh) > 1:
                title = f"{title} \u00b7 {group.skin().item().name()}"
            group.header.set_text(
                title=title,
                active_layer=group.skin().active_layer(),
            )

    # -- What the scene says
    # ------------------------------------------------------------------------------------------------------------------
    def _follow_scene(self, scene: skinned_alive.Scene) -> None:
        """
        Listens to everything which changes what is shown.

        Args:
            scene: The scene.

        """
        self.follow(
            signals=[scene.item_added, scene.item_removed],
            slot=self._on_item_changed,
        )
        self.follow(
            signals=[scene.selection().changed],
            slot=self._on_selection_changed,
        )

        # -- Skins which are not shown count too, as they may be set to a mesh
        signals = [self.application().scene_changed]
        for item in scene.all_with_trait("skin"):
            signals += [
                item.trait("skin").changed,
                item.trait("deformer").changed,
                item.trait(constants.DEFAULT_TRAIT).name_changed,
            ]
            mesh = item.trait("deformer").mesh()
            if mesh is not None:
                signals.append(mesh.trait(constants.DEFAULT_TRAIT).name_changed)
        self.follow(
            signals=signals,
            slot=self._on_changed,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_changed(self, *args: Any) -> None:
        """
        Refreshes when something shown has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_item_changed(self, item: skinned_alive.Item) -> None:
        """
        Refreshes when a skin joins or leaves the scene. Any other item is
        passed over, as there can be thousands.

        Args:
            item: The item.

        """
        if item.has_trait("skin"):
            self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_selection_changed(self, type_identifier: str) -> None:
        """
        Refreshes when other vertices are selected.

        Args:
            type_identifier: The type of the selection which changed.

        """
        if type_identifier == "vertices":
            self._refresh_timer.start()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_activated_everywhere(self, layer_name: str) -> None:
        """
        Makes a layer active on every skin shown which has one of that name.

        Args:
            layer_name: The name of the layer.

        """
        with skinned_alive.undo_chunk("Set active skin layer"):
            for group in self._groups:
                skin = group.skin()
                if skin is not None and skin.has_layer(layer_name):
                    skin.set_active_layer(layer_name)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_collapse_toggled(self, group: SkinGroup, collapsed: bool) -> None:
        """
        Remembers which skins are collapsed.

        Args:
            group: The group which was collapsed or expanded.
            collapsed: True if it was collapsed.

        """
        skin = group.skin()
        if skin is None:
            return
        if collapsed:
            self._collapsed_skins.add(skin)
        else:
            self._collapsed_skins.discard(skin)

    # ------------------------------------------------------------------------------------------------------------------
    def _skins(self) -> list[Any]:
        """
        Gives the skins shown.

        Returns:
            The skin traits, from the top.

        """
        return [
            group.skin()
            for group in self._groups
            if group.skin() is not None
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _mesh_count(skins: list[Any]) -> int:
        """
        Counts the meshes of some skins, as a mesh can have more than one.

        Args:
            skins: The skin traits.

        Returns:
            The number of meshes.

        """
        return len({
            skin.item().trait("deformer").mesh()
            for skin in skins
        })

    # ------------------------------------------------------------------------------------------------------------------
    def _meshes_without(self, layer_name: str) -> int:
        """
        Counts the meshes shown which a new layer would be added to.

        Args:
            layer_name: The name of the layer.

        Returns:
            The number of meshes.

        """
        return self._mesh_count(
            skins=[
                skin
                for skin in self._skins()
                if not skin.has_layer(layer_name)
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add_clicked(self) -> None:
        """
        Asks for the name and the type of a layer to add.

        """
        # -- What is shown may have changed since the last refresh
        self._refresh()
        skins = self._skins()
        if not skins:
            return

        popup = AddLayerPopup(
            layer_types=skins[0].layer_types(),
            meshes_without=self._meshes_without,
            colour=self._colour,
            parent=self,
        )
        popup.add_requested.connect(self._on_add_requested)

        # -- Below the button and over the panel, not past its right side
        left = max(self.width() - popup.WIDTH, 0)
        top = self._add_button.geometry().bottom() + 3
        popup.move(self.mapToGlobal(QtCore.QPoint(left, top)))
        popup.show()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove_clicked(self) -> None:
        """
        Shows the layers which can be removed.

        """
        self._remove_menu.popup(
            self._remove_button.mapToGlobal(QtCore.QPoint(0, self._remove_button.height() + 2)),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_add_requested(self, layer_name: str, layer_type: str) -> None:
        """
        Adds a layer to every skin shown which has none of that name.

        Args:
            layer_name: The name of the layer.
            layer_type: The type of the layer.

        """
        skinned_alive.library("skinning").add_layer(
            skins=self._skins(),
            layer_name=layer_name,
            layer_type=layer_type,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _populate_remove_menu(self) -> None:
        """
        Lists the name of every layer shown once, with how many meshes have it.

        """
        self._refresh()
        self._remove_menu.clear()
        layers = skinned_alive.library("skinning").removable_layers(skins=self._skins())
        for layer_name, skins in layers.items():
            count = self._mesh_count(skins=skins)

            # -- Qt underlines what follows a single "&", and puts what follows
            # -- a tab on the right
            label = layer_name.replace("&", "&&")
            action = self._remove_menu.addAction(f"{label}\t{count} mesh{'' if count == 1 else 'es'}")
            action.setData(layer_name)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove_chosen(self, action: QtGui.QAction) -> None:
        """
        Removes a layer from every skin shown.

        Args:
            action: The entry of the menu which holds the name.

        """
        skinned_alive.library("skinning").remove_layer(
            skins=self._skins(),
            layer_name=action.data(),
        )
