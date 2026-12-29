"""
The bar over the viewport, for what is drawn in it and how. It shows the widget
which each drawable gives from Drawable.ui, and knows nothing about what is in
it. Only the button of the grid is its own, as the grid is not a drawable.
"""
import logging

from Qt import QtCore, QtWidgets

from . import library
from .supporting import theme
from ... import preferences, resources, viewport as viewports
from ...viewport.grid import GRID_VISIBLE_SETTING

log = logging.getLogger(__name__)

# -- The preference which holds the display settings, as {key: value}
SETTINGS_PREFERENCE = "ui.viewport_settings"

# -- The preference for whether the camera was orthographic
ORTHOGRAPHIC_PREFERENCE = "ui.viewport_orthographic"

preferences.declare_preference(
    preference_id=SETTINGS_PREFERENCE,
    label="Viewport Settings",
    default_value={
        GRID_VISIBLE_SETTING: True,
        "bone.visible": True,
        "transform.visible": False,
        "mesh.surface": "mesh.weight_bands",
        "mesh.edges": "mesh.polygon_edges",
        "mesh.edges.opacity": 0.52,
        "mesh.vertices": True,
        "mesh.vertices.opacity": 0.4933,
        "mesh.vertex_marks": "mesh.bones_per_vertex",
    },
    ui_type=None,
    owner=__name__,
)


# ----------------------------------------------------------------------------------------------------------------------
class ViewportBar(QtWidgets.QWidget):
    """
    The widgets of the drawables which something in the scene could be drawn
    with. Those which build on the same drawable share a container, so everything
    about meshes is together. The button of the grid is always there, after them.

    The display settings of the viewport, and whether it is orthographic, are
    remembered for the next time a bar is made. Those of a single item are not.
    """

    # -- How long to wait after a change before saving, in milliseconds, as a drag
    # -- makes many
    SAVE_DELAY = 500

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, viewport: viewports.Viewport, parent: QtWidgets.QWidget | None = None):
        """
        Puts the display settings back to what they were, and fills the bar.

        Args:
            viewport: The viewport to change.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._viewport = viewport

        # -- Beside a button the help would cover the others
        self.setProperty("skinned_alive_goes_below", True)
        self._widgets: dict[str, QtWidgets.QWidget] = {}
        self._containers: list[library.BorderedContainer] = []

        self._layout = QtWidgets.QHBoxLayout(self)
        self._layout.setContentsMargins(4, 0, 4, 0)
        self._layout.setSpacing(6)
        self._layout.addStretch(1)

        remembered = preferences.get_preference(preference_id=SETTINGS_PREFERENCE)
        for key, value in remembered.items():
            viewport.display_settings.set(key=key, value=value)

        # -- After the settings are back, so that it starts out right
        self.grid_button = self._create_grid_button()

        # -- A scene which was saved with a view of its own still opens in that
        if preferences.get_preference(preference_id=ORTHOGRAPHIC_PREFERENCE, fallback=False):
            viewport.navigation.set_orthographic(True)

        self._save_timer = QtCore.QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(self.SAVE_DELAY)
        self._save_timer.timeout.connect(self.save)

        # -- The viewport says so while it draws, which is no time to delete and
        # -- make widgets
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)

        # -- Taken once, so that what is disconnected is what was connected
        connections = [
            (viewport.display_settings.changed, self._on_display_settings_changed),
            (viewport.available_drawables_changed, self._on_available_drawables_changed),
        ]
        for signal, slot in connections:
            signal.connect(slot)

        def disconnect(*args) -> None:
            """
            Lets go of the viewport.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            for signal, slot in connections:
                signal.disconnect(slot)

        self.destroyed.connect(disconnect)
        self.refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def widgets(self) -> dict[str, QtWidgets.QWidget]:
        """
        Gives what is shown.

        Returns:
            {drawable identifier: its widget}, from the left.

        """
        return dict(self._widgets)

    # ------------------------------------------------------------------------------------------------------------------
    def containers(self) -> list[library.BorderedContainer]:
        """
        Gives the containers the widgets are in.

        Returns:
            The containers, from the left.

        """
        return list(self._containers)

    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """
        Asks the drawables for their widgets again.

        """
        for container in self._containers:
            self._layout.removeWidget(container)
            container.hide()
            container.deleteLater()
        self._containers = []
        self._widgets = {}

        available = {
            drawable_class.identifier: drawable_class
            for drawable_class in self._viewport.available_drawables()
        }
        groups: dict[str, library.BorderedContainer] = {}
        for identifier, drawable_class in available.items():
            # -- One broken drawable must not take the others with it
            try:
                widget = drawable_class.ui(viewport=self._viewport)
            except Exception:
                log.exception("The drawable '%s' failed to make its widget", identifier)
                continue

            if widget is None:
                continue

            # -- One which brings its own container is not put inside another
            if isinstance(widget, library.BorderedContainer):
                groups[f"{identifier}.ui"] = widget
                self._layout.insertWidget(len(groups) - 1, widget)
                self._widgets[identifier] = widget
                continue

            # -- What it builds on in the end, such as the mesh for its vertices
            root = drawable_class
            while root.required_drawables:
                root = available[root.required_drawables[0]]

            if root.identifier not in groups:
                container = self._create_container()
                groups[root.identifier] = container
                self._layout.insertWidget(len(groups) - 1, container)

            groups[root.identifier].add_widget(widget, label=identifier)
            self._widgets[identifier] = widget
        self._containers = list(groups.values())

    # ------------------------------------------------------------------------------------------------------------------
    def _create_container(self) -> library.BorderedContainer:
        """
        Makes the border which buttons go in.

        Returns:
            The container.

        """
        return library.BorderedContainer(
            border_colour=theme.LINE,
            background_colour=theme.PANEL,
            spacing=2,
            margin=2,
            parent=self,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _create_grid_button(self) -> library.ColourButton:
        """
        Adds the button which shows and hides the grid, in a border at the end.

        Returns:
            The button.

        """
        settings = self._viewport.display_settings

        def is_shown() -> bool:
            """
            Says whether the grid is shown.

            Returns:
                True if it is.

            """
            return bool(settings.get(key=GRID_VISIBLE_SETTING, default=True))

        button = library.ColourButton(
            label="Grid",
            icon_path=resources.icon("grid"),
            colour=theme.VIEWPORT_CONTENT,
            tool_tip="Shows the grid on the ground",
        )
        button.setProperty("skinned_alive_tooltip", "viewport_grid")
        button.setProperty("skinned_alive_colour", theme.VIEWPORT_CONTENT)
        button.setFixedSize(26, 26)
        button.clicked.connect(
            lambda *args: settings.set(key=GRID_VISIBLE_SETTING, value=not is_shown()),
        )
        button.follow(
            is_active=is_shown,
            changed=settings.changed,
        )
        container = self._create_container()
        container.add_widget(button, label="grid")

        # -- Before the stretch. What drawables give goes in front of it.
        self._layout.insertWidget(0, container)
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def save(self) -> None:
        """
        Remembers the display settings of the viewport, and whether it is
        orthographic. Values which can not be saved, such as an item, are left out.

        """
        self._save_timer.stop()
        preferences.set_preference(
            preference_id=SETTINGS_PREFERENCE,
            value={
                key: value
                for key, value in self._viewport.display_settings.values().items()
                if value is None or isinstance(value, (bool, int, float, str))
            },
        )

        # -- A closed viewport has no camera left to ask
        if self._viewport.navigation is not None:
            preferences.set_preference(
                preference_id=ORTHOGRAPHIC_PREFERENCE,
                value=self._viewport.navigation.is_orthographic(),
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_display_settings_changed(self, key: str, item) -> None:
        """
        Saves the settings soon, unless the change was for one item.

        Args:
            key: The key which changed, which is not used.
            item: The item it changed for, or None for the whole viewport.

        """
        if item is None:
            self._save_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_available_drawables_changed(self) -> None:
        """
        Fills the bar again, once the viewport has finished drawing.

        """
        self._refresh_timer.start()
