"""
Selects by clicking or dragging in the viewport.

This is always there, below whichever tool is running. A tool says which mouse
buttons it uses, and a press of any other button still selects, so there is no
need to stop painting to choose another bone.

What a click or drag selects depends on the mouse button:

    left                vertices
    middle              objects, which are bones, plain transforms such as
                        guides, and meshes with no skin

It changes only its own kind, so bones can be selected while vertices are too.
Selecting nothing clears that kind when replacing. A mesh with a skin is not
selected by the middle button, as the skin places it, so a click on one counts
as nothing.

A tool which needs the selected bones, such as a brush, has only bones selected
while it runs, and a click on nothing leaves them.

A click is a press and release of the same button without the pointer moving
far between them. Which vertex a click means comes from the selection type
plugin of "vertices".

A double click selects more than one vertex:

    beside a selected vertex    the edge loop through both. With several beside it,
                                the one nearest the click gives the direction
    anywhere else               the whole surface the vertex is part of

With shift that is added to the selection, and with ctrl the surface is
deselected. "Selected" is as it was before the first of the two clicks, as that
click has already changed it. When every vertex beside it is selected there is no
direction to follow, so that gives the surface too.

Moving further makes it a drag, which selects everything inside a region
drawn on the screen: a lasso by default, or a box when region_mode is "box".
Working out what is inside the region is owned here, by the tool doing the
selecting. Vertices hidden behind a surface are only selected by a drag when
select_through is True. Bones are drawn over everything, so are never hidden.
A bone is inside by its joint, a transform by its middle, and a mesh only with
every one of its points.

Anything with alt held is left to the camera. The modifiers held on release
choose how the selection combines with what is already selected:

    click / drag                replace the selection
    shift+click / drag          add, also with ctrl held
    ctrl+click / drag           deselect
"""
import numpy as np
import pygfx as gfx
import signalling
from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.extensions.tools.base import Tool
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- What the middle button selects. It is not a selection type, as these are
# -- selected in every type which holds whole items, as in the Explorer.
OBJECTS = "objects"

# -- What each mouse button selects, by pygfx button number: 1 is left, 2 is
# -- right and 3 is middle. Right is left free.
KIND_BY_BUTTON = {
    1: "vertices",
    3: OBJECTS,
}

# -- The shapes a drag can select with
REGION_MODE_LASSO = "lasso"
REGION_MODE_BOX = "box"
REGION_MODES = (
    REGION_MODE_LASSO,
    REGION_MODE_BOX,
)

# -- How far, in pixels, the pointer moves before another point is added to a
# -- lasso, so a slow drag does not build a polygon of thousands of points
LASSO_POINT_SPACING = 2.0


# ----------------------------------------------------------------------------------------------------------------------
class SelectTool(Tool):
    """
    Selects what is clicked, or what is inside a region dragged, in every
    viewport. Each mouse button selects its own kind of thing, so vertices and
    objects can be selected at once.
    """
    identifier = "select"
    label = "Select"
    required_libraries = ["skinning", "topology", "transforms"]
    expose_to_domains = ["selection"]
    order = 10

    preferences = [
        # -- How far, in pixels, the pointer may move between press and
        # -- release for it to still count as a click rather than a drag
        skinned_alive.preferences.Preference(
            preference_id="tools.select.click_distance",
            label="Click Distance",
            default_value=4.0,
            ui_type="float",
        ),

        # -- The colour of the lasso or box drawn while dragging
        skinned_alive.preferences.Preference(
            preference_id="tools.select.region_colour",
            label="Selection Region Colour",
            default_value=[1.0, 1.0, 1.0, 1.0],
            ui_type="rgba",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Registers the action which goes back to selecting, and waits for viewports.

        """
        super().__init__(*args, **kwargs)

        # -- The shape a drag selects with
        self._region_mode = REGION_MODE_LASSO

        # -- Whether a drag selects vertices hidden behind a surface
        self._select_through = False

        # -- Emitted with whether only this is running, whenever another tool
        # -- starts or stops, so the ui can keep its button in step
        self.selecting_changed = signalling.Signal()

        # -- Emitted when the region mode or select through changes, so the ui
        # -- can keep its choice buttons in step
        self.options_changed = signalling.Signal()

        self.application().shortcuts.register_shortcut(
            identifier="tool.select.start",
            callable_object=self.start_selecting,
            default_keys=["q"],
            label="Go back to selecting",
        )

        # -- These are held during a click or a drag, and so can not be changed
        for action, key, label in (
            ("add", "shift", "Select more"),
            ("remove", "ctrl", "Deselect"),
        ):
            self.application().shortcuts.declare_key(
                identifier=f"tool.select.{action}",
                key=key,
                label=label,
                action="click or drag",
            )

        self.application().viewport_added.connect(self._on_viewport_added)
        self.application().active_viewport_changed.connect(self._on_running_changed)

    # -- Options
    # ------------------------------------------------------------------------------------------------------------------
    @property
    def region_mode(self):
        """
        Gives the shape a drag selects with.

        Returns:
            "lasso" or "box".

        """
        return self._region_mode

    # ------------------------------------------------------------------------------------------------------------------
    @region_mode.setter
    def region_mode(self, mode):
        """
        Sets the shape a drag selects with. A drag already running keeps the
        shape it started with.

        Args:
            mode: "lasso" or "box". A ValueError is raised for anything else.

        """
        if mode not in REGION_MODES:
            raise ValueError(f"{mode!r} is not a region mode. Region modes are {REGION_MODES}")

        if mode == self._region_mode:
            return

        self._region_mode = mode
        self.options_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def select_through(self):
        """
        Gives whether a drag selects vertices hidden behind a surface.

        Returns:
            True if hidden vertices are selected too.

        """
        return self._select_through

    # ------------------------------------------------------------------------------------------------------------------
    @select_through.setter
    def select_through(self, value):
        """
        Sets whether a drag selects vertices hidden behind a surface.

        Args:
            value: True to select hidden vertices too.

        """
        value = bool(value)
        if value == self._select_through:
            return

        self._select_through = value
        self.options_changed.emit()

    # -- Interactive
    # ------------------------------------------------------------------------------------------------------------------
    def start_selecting(self, viewport=None):
        """
        Goes back to plain selecting, by ending whatever tool is running. This is
        what the select action calls.

        Args:
            viewport: The viewport to select in. When None, the active one.

        """
        viewport = viewport or self.application().active_viewport()
        if viewport is not None:
            viewport.end_interaction()

    # ------------------------------------------------------------------------------------------------------------------
    def activate(self) -> None:
        """
        Ends whatever tool is running in the active viewport.

        """
        self.start_selecting()

    # ------------------------------------------------------------------------------------------------------------------
    def is_selecting(self):
        """
        Says whether every button is selecting, as no other tool is running. While
        one is, the buttons it does not use go on selecting.

        Returns:
            True if no other tool runs in the active viewport.

        """
        viewport = self.application().active_viewport()
        return viewport is not None and not viewport.interaction_running()

    # -- Viewports
    # ------------------------------------------------------------------------------------------------------------------
    def _on_viewport_added(self, viewport) -> None:
        """
        Lets the user select in a new viewport, for as long as it is open.

        Args:
            viewport: The viewport.

        """
        selector = Selector(
            tool=self,
            viewport=viewport,
        )
        viewport.set_underlying_interaction(
            world_objects=[
                selector.outline,
            ],
            handlers={
                "pointer_down": selector.on_pointer_down,
                "pointer_move": selector.on_pointer_move,
                "pointer_up": selector.on_pointer_up,
                "pointer_cancel": selector.cancel,
                "double_click": selector.on_double_click,
                "key_down": selector.on_key_down,
            },
        )
        viewport.interaction_changed.connect(self._on_running_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_running_changed(self, *args) -> None:
        """
        Says that another tool may have started or stopped.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.selecting_changed.emit(self.is_selecting())

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool: a button which goes back to
        selecting, one which chooses the shape of a drag, and one which chooses
        whether a drag selects hidden vertices too.

        Args:
            domain: The domain it is shown in, whose colour it takes, or None
                for the main domain of the tool.

        Returns:
            The QWidget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.BorderedContainer(
            border_colour=theme.mixed(colour=colour, background=theme.PANEL, amount=0.4),
            background_colour=theme.PANEL,
            orientation=QtCore.Qt.Vertical,
            spacing=2,
            margin=2,
            label="Select",
            label_location=QtCore.Qt.AlignLeft,
        )
        container.setProperty("skinned_alive_tooltip", "select")
        button = library.ColourButton(
            label=self.label,
            colour=colour,
            icon_path=resources.icon("domain_selection"),
            tool_tip="Left for vertices, middle for bones, transforms and meshes with no\n"
                     "skin. Click, or drag round them. The middle button works in every tool",
            create_options=self.options_ui,
        )
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.select.start",
        )
        button.setProperty("skinned_alive_tooltip", "select")
        button.setProperty("skinned_alive_shortcuts", ["tool.select.start"])
        button.clicked.connect(self.activate)
        button.follow(
            is_active=self.is_selecting,
            changed=self.selecting_changed,
        )
        container.add_widget(button, label="select")

        region_button = self._create_option_button(
            name="Drag Shape",
            option="region_mode",
            choices={
                REGION_MODE_LASSO: ("Drag a lasso", resources.icon("select_lasso")),
                REGION_MODE_BOX: ("Drag a box", resources.icon("select_box")),
            },
            colour=colour,
        )
        container.add_widget(region_button, label="region")

        through_button = self._create_option_button(
            name="Hidden Vertices",
            option="select_through",
            choices={
                False: ("Drag selects only visible vertices", resources.icon("select_visible")),
                True: ("Drag selects through, hidden vertices too", resources.icon("select_through")),
            },
            colour=colour,
        )
        container.add_widget(through_button, label="through")
        for option_button in (region_button, through_button):
            option_button.setProperty("skinned_alive_tooltip", "select_drag")
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def options_ui(self) -> QtWidgets.QWidget:
        """
        Builds the options of a drag.

        Returns:
            The QWidget.

        """
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QFormLayout(widget)

        region_mode = QtWidgets.QComboBox()
        for mode in REGION_MODES:
            region_mode.addItem(mode.capitalize(), mode)
        region_mode.setCurrentIndex(region_mode.findData(self.region_mode))
        region_mode.currentIndexChanged.connect(
            lambda index: setattr(self, "region_mode", region_mode.itemData(index)),
        )
        layout.addRow("Drag", region_mode)

        select_through = QtWidgets.QCheckBox("Hidden vertices too")
        select_through.setChecked(self.select_through)
        select_through.toggled.connect(lambda checked: setattr(self, "select_through", checked))
        layout.addRow("", select_through)
        return widget

    # ------------------------------------------------------------------------------------------------------------------
    def _create_option_button(
        self,
        name: str,
        option: str,
        choices: dict,
        colour: QtGui.QColor,
    ) -> library.ChoiceButton:
        """
        Builds a button which steps through the choices of an option, and shows
        the one in use however it was chosen.

        Args:
            name: What the button is called.
            option: The name of the property of this tool to change.
            choices: {value: (label, icon path)} for each value of the option.
            colour: The colour of the icons.

        Returns:
            The button.

        """
        button = _OptionButton(
            choices=list(choices),
            choice_icons=[
                icon
                for _, icon in choices.values()
            ],
            choice_labels=[
                label
                for label, _ in choices.values()
            ],
            colour=colour,
        )
        button.set_flat(True)
        button.setAccessibleName(name)

        # -- The keys stay with the viewport after a click
        button.setFocusPolicy(QtCore.Qt.NoFocus)

        button.active_choice_changed.connect(lambda value: setattr(self, option, value))
        button.follow(
            changed=self.options_changed,
            get_choice=lambda: getattr(self, option),
        )
        return button

    # -- Helpers
    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _inside_polygon(cls, points, polygon):
        """
        Says which points are inside a polygon, by counting how many of its edges
        a ray from each point crosses: an odd count is inside.

        Args:
            points: An (n, 2) array of positions.
            polygon: An (m, 2) array of the polygon's corners, in order. It is
                closed from the last corner back to the first.

        Returns:
            An (n,) array of bools.

        """
        if len(polygon) < 3:
            return np.zeros(len(points), dtype=bool)

        # -- Each edge runs from corner j to corner i
        xi = polygon[:, 0]
        yi = polygon[:, 1]
        xj = np.roll(xi, 1)
        yj = np.roll(yi, 1)

        px = points[:, 0][:, None]
        py = points[:, 1][:, None]

        # -- Edges which span the point's height, and where they cross it
        spans = (yi > py) != (yj > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing_x = xi + (py - yi) * (xj - xi) / (yj - yi)

        crosses = spans & (px < crossing_x)
        return np.count_nonzero(crosses, axis=1) % 2 == 1

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _transform_points_homogeneous(cls, points, matrix):
        """
        Multiplies points by a 4x4 matrix, as column vectors with a w of 1.

        Args:
            points: An (n, 3) array of positions.
            matrix: The 4x4 matrix.

        Returns:
            An (n, 4) array of the transformed positions, before dividing by w.

        """
        homogeneous = np.column_stack(
            (
                points,
                np.ones(len(points)),
            ),
        )
        return homogeneous @ np.asarray(matrix, dtype=np.float64).T

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _transform_points(cls, points, matrix):
        """
        Multiplies points by an affine 4x4 matrix, such as a world matrix.

        Args:
            points: An (n, 3) array of positions.
            matrix: The 4x4 matrix.

        Returns:
            An (n, 3) array of the transformed positions.

        """
        return cls._transform_points_homogeneous(
            points=points,
            matrix=matrix,
        )[:, :3]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _edge_keys(cls, mesh_data):
        """
        Gives the edges of a mesh as a set of single numbers, one per vertex pair,
        so whether two vertices share an edge is quick to check.

        Args:
            mesh_data: The MeshData.

        Returns:
            A set of first * vertex_count + second, where first < second.

        """
        vertex_count = len(mesh_data.positions)
        edges = np.sort(skinned_alive.lib.types.mesh.polygon_edges(mesh_data=mesh_data), axis=1)
        return set((edges[:, 0] * vertex_count + edges[:, 1]).tolist())

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _distance(cls, first, second):
        """
        Gives the distance between two screen positions.

        Args:
            first: The first (x, y) position.
            second: The second (x, y) position.

        Returns:
            The distance in pixels.

        """
        return ((second[0] - first[0]) ** 2 + (second[1] - first[1]) ** 2) ** 0.5

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _click_distance(cls):
        """
        Gives how far the pointer may move for a press and release to still be a
        click.

        Returns:
            The distance in pixels.

        """
        return preferences.get_preference(preference_id="tools.select.click_distance")

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _alt_held(cls, modifiers):
        """
        Says whether alt is among the keys held, which leaves the pointer to the
        camera.

        Args:
            modifiers: The pygfx event's modifiers, such as ("Alt",).

        Returns:
            True if alt is held.

        """
        held = {
            modifier.lower()
            for modifier in modifiers or ()
        }
        return "alt" in held

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _modifier_from(cls, modifiers):
        """
        Works out how a click or drag combines with the selection from the keys
        held.

        Args:
            modifiers: The pygfx event's modifiers, such as ("Shift", "Control").

        Returns:
            The SelectionModifier.

        """
        held = {
            modifier.lower()
            for modifier in modifiers or ()
        }

        # -- First, so that nothing is ever deselected while shift is held
        if "shift" in held:
            return skinned_alive.SelectionModifier.ADD
        if held & {"control", "ctrl"}:
            return skinned_alive.SelectionModifier.REMOVE
        return skinned_alive.SelectionModifier.REPLACE


# ----------------------------------------------------------------------------------------------------------------------
class _OptionButton(library.ChoiceButton):
    """
    A ChoiceButton whose body and icon are the size of those of a ColourButton,
    which it is shown below.
    """
    DEFAULT_SIZE = 29
    ICON_MARGIN = 6


# ----------------------------------------------------------------------------------------------------------------------
class Selector:
    """
    Selecting in one viewport: the button being held, where it was pressed and
    the path the pointer has taken since, so a release can be told apart as a
    click or a drag. The viewport gives it whatever the running tool does not
    use. There is no base class and no factory.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool, viewport):
        """
        Nothing is selected until a click or drag.

        Args:
            tool: The select tool.
            viewport: The viewport being selected in.

        """
        self.tool = tool
        self.viewport = viewport

        # -- Only set between a press and its release. One button at a time.
        self.button = None
        self.press_position = None

        # -- The screen positions the pointer has passed through, and whether
        # -- it has moved far enough to be a drag
        self.path = []
        self.dragging = False

        # -- Whether the press is the second of a double click, and the vertices
        # -- which were selected before the last click, or None if there was none
        self.is_double = False
        self.before_click = None

        # -- The lasso or box drawn while dragging, hidden otherwise
        self.outline = gfx.Line(
            gfx.Geometry(
                positions=np.zeros(
                    (2, 3),
                    dtype=np.float32,
                ),
            ),
            gfx.LineMaterial(
                thickness=1.5,
                color=preferences.get_preference(preference_id="tools.select.region_colour"),
                depth_test=False,
            ),
        )
        self.outline.render_order = skinned_alive.viewport.layers.ANNOTATION
        self.outline.visible = False

    # -- Events
    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_down(self, event):
        """
        Remembers where a button which selects was pressed, unless alt is held,
        which leaves it to the camera.

        Args:
            event: The pygfx pointer event.

        Returns:
            True if the press is used.

        """
        if event.button not in KIND_BY_BUTTON:
            return False

        if self.button is not None or self.tool._alt_held(modifiers=event.modifiers):
            return False

        self.button = event.button
        self.press_position = (event.x, event.y)
        self.path = [
            (event.x, event.y),
        ]
        self.dragging = False
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def on_double_click(self, button):
        """
        Notes that the press just taken is the second of a double click. What it
        selects waits for the release, as for any click.

        Args:
            button: The button.

        """
        self.is_double = button == self.button

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_move(self, event):
        """
        Follows the pointer while a button is held. Once it has moved further
        than a click allows, it becomes a drag and the region is drawn.

        Args:
            event: The pygfx pointer event.

        """
        if self.button is None:
            return

        if not self.dragging:
            if self.tool._distance(first=self.press_position, second=(event.x, event.y)) <= self.tool._click_distance():
                return
            self.dragging = True

        # -- Only add points once they are a little apart
        if self.tool._distance(first=self.path[-1], second=(event.x, event.y)) >= LASSO_POINT_SPACING:
            self.path.append((event.x, event.y))

        self._update_outline(pointer_position=(event.x, event.y))

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_up(self, event):
        """
        Selects what was clicked, or what is inside the region dragged, as the
        kind of the button released.

        Args:
            event: The pygfx pointer event.

        """
        if event.button != self.button:
            return

        # -- Read the state, then forget it, so the next press starts afresh
        press_position = self.press_position
        dragging = self.dragging
        is_double = self.is_double
        before_click, self.before_click = self.before_click, None
        path = self.path + [
            (event.x, event.y),
        ]

        self.cancel()

        kind = KIND_BY_BUTTON[event.button]
        modifier = self.tool._modifier_from(modifiers=event.modifiers)

        if dragging:
            self.select_in_region(
                path=path,
                kind=kind,
                modifier=modifier,
            )
            return

        # -- A release far from the press with no moves in between is
        # -- neither a click nor a drag
        if self.tool._distance(first=press_position, second=(event.x, event.y)) > self.tool._click_distance():
            return

        if kind != OBJECTS:
            selected = self.tool.application().selection().get(kind)
            if is_double:
                self.select_around(
                    x=event.x,
                    y=event.y,
                    modifier=modifier,
                    before=selected if before_click is None else before_click,
                )
                return
            self.before_click = selected

        self.select_at(
            x=event.x,
            y=event.y,
            kind=kind,
            modifier=modifier,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self):
        """
        Forgets the button being held, selecting nothing.

        """
        self.button = None
        self.press_position = None
        self.path = []
        self.dragging = False
        self.is_double = False
        self.outline.visible = False
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def on_key_down(self, key):
        """
        Cancels a drag with escape. Only called while a button is held.

        Args:
            key: The key in canonical form.

        Returns:
            True if the key was used, which takes the mouse from this.

        """
        return key == "escape"

    # -- Selecting
    # ------------------------------------------------------------------------------------------------------------------
    def select_at(self, x, y, kind, modifier):
        """
        Selects what is at a point in the viewport. Clicking nothing, or
        something of another kind, clears the given kind when replacing, and
        changes nothing otherwise. The other kind is never touched.

        Args:
            x: The x position in the canvas, in logical pixels.
            y: The y position in the canvas, in logical pixels.
            kind: What to select, "vertices" or OBJECTS.
            modifier: How to combine what is clicked with the selection.

        Returns:
            True if the selection was given something to select.

        """
        selection = self.tool.application().selection()

        pick_info = self.viewport.renderer.get_pick_info((x, y))
        drawable = self.viewport.drawable_for_world_object(world_object=pick_info.get("world_object"))

        item = drawable.item() if drawable is not None else None

        picked = False
        if kind == OBJECTS:
            picked = item is not None and self._is_object(item=item)
            if picked:
                selection.select_items(items=[item], modifier=modifier)

        elif item is not None:
            picked = selection.select_from_pick(
                type_identifier=kind,
                item=item,
                pick_info=pick_info,
                drawable=drawable,
                modifier=modifier,
            )

        if not picked and modifier is skinned_alive.SelectionModifier.REPLACE:
            self._clear(kind=kind)

        self.viewport.request_draw()
        return picked

    # ------------------------------------------------------------------------------------------------------------------
    def select_around(self, x, y, modifier, before):
        """
        Selects what a double click means: the edge loop through the vertex there and
        a selected one beside it, or else the whole surface it is part of. On nothing
        it is the same as a click.

        Args:
            x: The x position in the canvas, in logical pixels.
            y: The y position in the canvas, in logical pixels.
            modifier: How to combine it with the selection. Toggling adds, and
                removing is always of the surface.
            before: The {mesh item: vertex ids} which were selected before the first
                of the two clicks.

        Returns:
            True if there was a vertex there.

        """
        selection = self.tool.application().selection()
        pick_info = self.viewport.renderer.get_pick_info((x, y))
        drawable = self.viewport.drawable_for_world_object(world_object=pick_info.get("world_object"))
        item = drawable.item() if drawable is not None else None
        picked = None if item is None else selection.components_from_pick(
            type_identifier="vertices",
            item=item,
            pick_info=pick_info,
            drawable=drawable,
        )
        if picked is None:
            return self.select_at(
                x=x,
                y=y,
                kind="vertices",
                modifier=modifier,
            )

        vertex = int(picked[0])
        mesh = item.trait("mesh")
        topology = skinned_alive.library("topology")
        is_removing = modifier is skinned_alive.SelectionModifier.REMOVE
        neighbour = None if is_removing else self._selected_neighbour(
            item=item,
            vertex=vertex,
            position=(x, y),
            selected=before.get(item, ()),
        )
        if neighbour is None:
            found = topology.surface(mesh=mesh, vertex=vertex)
        else:
            found = topology.edge_loop(mesh=mesh, first=neighbour, second=vertex)

        # -- What is hidden is never selected without the user seeing it
        found = found[mesh.vertex_visibility()[found]]

        # -- Worked out from the selection before the first click, so that what that
        # -- click did is forgotten
        entries = {} if modifier is skinned_alive.SelectionModifier.REPLACE else dict(before)
        combine = np.setdiff1d if is_removing else np.union1d
        entries[item] = combine(entries.get(item, np.zeros(0, dtype=np.int64)), found)
        selection.select(type_identifier="vertices", entries=entries)
        self.viewport.request_draw()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _selected_neighbour(self, item, vertex, position, selected):
        """
        Finds which selected vertex beside another gives the direction of a loop.

        Args:
            item: The mesh item.
            vertex: The vertex.
            position: Where the click was, in logical pixels.
            selected: The selected vertices of the mesh.

        Returns:
            The one nearest the click, or None when none of them are selected, or all
            of them are, which is no direction.

        """
        neighbours = skinned_alive.library("topology").neighbours(mesh=item.trait("mesh"), vertex=vertex)
        candidates = np.intersect1d(neighbours, selected).astype(np.int64)
        if not len(candidates) or len(candidates) == len(neighbours):
            return None

        mesh_drawable = self.viewport.drawable(item=item, identifier="mesh")
        if len(candidates) == 1 or mesh_drawable is None or mesh_drawable.mesh_data() is None:
            return int(candidates[0])

        screen_positions, in_view = self._mesh_on_screen(mesh_drawable=mesh_drawable)
        distances = np.linalg.norm(screen_positions[candidates] - position, axis=1)
        return int(candidates[np.argmin(np.where(in_view[candidates], distances, np.inf))])

    # ------------------------------------------------------------------------------------------------------------------
    def select_in_region(self, path, kind, modifier):
        """
        Selects everything of the given kind inside the region the pointer
        dragged out: the lasso through the path, or the box from its first
        point to its last. Selecting nothing clears that kind when replacing,
        and changes nothing otherwise.

        Args:
            path: The screen positions the pointer passed through, in logical
                pixels, from the press to the release.
            kind: What to select, "vertices" or OBJECTS.
            modifier: How to combine what is inside with the selection.

        Returns:
            True if the selection was given something to select.

        """
        selection = self.tool.application().selection()

        inside_region = self._region_test(path=path)
        if kind == OBJECTS:
            entries = self._objects_in_region(inside_region=inside_region)
            if entries:
                selection.select_items(items=entries, modifier=modifier)

        else:
            entries = self._vertices_in_region(inside_region=inside_region)
            if entries:
                selection.select(
                    type_identifier=kind,
                    entries=entries,
                    modifier=modifier,
                )

        if not entries and modifier is skinned_alive.SelectionModifier.REPLACE:
            self._clear(kind=kind)

        self.viewport.request_draw()
        return bool(entries)

    # ------------------------------------------------------------------------------------------------------------------
    def _clear(self, kind):
        """
        Selects nothing of a kind, unless the running tool needs the bones.

        Args:
            kind: What to clear, "vertices" or OBJECTS.

        """
        selection = self.tool.application().selection()
        if kind != OBJECTS:
            selection.clear(type_identifier=kind)
        elif not self.viewport.keeps_bones():
            selection.select_items(items=[])

    # ------------------------------------------------------------------------------------------------------------------
    def _is_object(self, item):
        """
        Says whether the middle button can select an item. While a tool needs the
        bones, only bones can be, as selecting anything else would clear them.

        Args:
            item: The item.

        Returns:
            True if it is a bone, a plain transform or a mesh with no skin.

        """
        if item.has_trait("bone"):
            return True
        if self.viewport.keeps_bones():
            return False
        if item.has_traits(["mesh", "transform"]):
            return not skinned_alive.library("skinning").skins_on_mesh(mesh=item)
        return skinned_alive.library("transforms").is_plain(item=item)

    # -- Regions
    # ------------------------------------------------------------------------------------------------------------------
    def _region_test(self, path):
        """
        Gives a function which says which screen positions are inside the
        region, in the shape of the tool's region mode.

        Args:
            path: The screen positions the pointer passed through.

        Returns:
            A callable taking an (n, 2) array of screen positions and giving
            an (n,) array of bools.

        """
        path = np.asarray(path, dtype=np.float64)

        if self.tool.region_mode == REGION_MODE_BOX:
            corner_min = np.minimum(path[0], path[-1])
            corner_max = np.maximum(path[0], path[-1])

            def inside_box(screen_positions):
                """
                Says which positions are inside the box.

                Args:
                    screen_positions: An (n, 2) array of screen positions.

                Returns:
                    An (n,) array of bools.

                """
                return np.all((screen_positions >= corner_min) & (screen_positions <= corner_max), axis=1)

            return inside_box

        def inside_lasso(screen_positions):
            """
            Says which positions are inside the lasso.

            Args:
                screen_positions: An (n, 2) array of screen positions.

            Returns:
                An (n,) array of bools.

            """
            return self.tool._inside_polygon(
                points=screen_positions,
                polygon=path,
            )

        return inside_lasso

    # ------------------------------------------------------------------------------------------------------------------
    def _vertices_in_region(self, inside_region):
        """
        Finds the vertices of every mesh which are inside the region, as they
        are drawn, after their deformers. Those which are not visible on their
        mesh are left out. Unless the tool selects through, so are vertices hidden
        behind a surface.

        Args:
            inside_region: The region test from _region_test.

        Returns:
            An {item: vertex ids} dict, holding only meshes with vertices
            inside.

        """
        scene = self.tool.application().scene()

        # -- {item: (mesh drawable, vertex ids, screen positions of every vertex)}
        candidates = {}
        for item in scene.items_with_traits(["mesh"]):
            mesh_drawable = self.viewport.drawable(item=item, identifier="mesh")
            if mesh_drawable is None or mesh_drawable.mesh_data() is None:
                continue

            screen_positions, in_view = self._mesh_on_screen(mesh_drawable=mesh_drawable)
            visibility = mesh_drawable.vertex_visibility()
            if visibility is not None:
                in_view = in_view & visibility
            vertex_ids = np.flatnonzero(in_view & inside_region(screen_positions))
            if len(vertex_ids):
                candidates[item] = (mesh_drawable, vertex_ids, screen_positions)

        if not candidates:
            return {}

        if not self.tool.select_through:
            return self._visible_vertices(candidates=candidates)

        return {
            item: vertex_ids
            for item, (_, vertex_ids, _) in candidates.items()
        }

    # ------------------------------------------------------------------------------------------------------------------
    def _mesh_on_screen(self, mesh_drawable):
        """
        Projects every vertex of a mesh onto the screen, as it is drawn.

        Args:
            mesh_drawable: The drawable of the mesh.

        Returns:
            What _to_screen gives.

        """
        # -- The deformed positions in mesh space, placed in world space with the
        # -- matrix the mesh was drawn with
        positions = np.asarray(
            mesh_drawable.mesh_data().positions,
            dtype=np.float64,
        ).reshape(-1, 3)
        world_matrix = skinned_alive.viewport.conversion.to_gfx_matrix(matrix=mesh_drawable.world_matrix())
        return self._to_screen(
            world_positions=self.tool._transform_points(
                points=positions,
                matrix=world_matrix,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _objects_in_region(self, inside_region):
        """
        Finds the bones whose joint is inside the region, the plain transforms
        whose middle is, and the meshes with no skin which are inside whole.
        Nothing here is behind a surface, as bones and transforms are drawn over
        everything. What is not drawn is left out.

        Args:
            inside_region: The region test from _region_test.

        Returns:
            The items inside, as a list.

        """
        scene = self.tool.application().scene()
        found = [
            item
            for item in scene.items_with_traits(["transform"])
            if item.trait(constants.DEFAULT_TRAIT).is_drawable() and self._is_object(item=item)
        ]
        points = [
            item
            for item in found
            if item.has_trait("bone") or self._shows_transform(item=item)
        ]
        inside = set()
        if points:
            screen_positions, in_view = self._to_screen(
                world_positions=np.array(
                    [
                        item.trait("transform").world_matrix().translation.raw()
                        for item in points
                    ],
                    dtype=np.float64,
                ),
            )
            inside = {
                item
                for item, is_inside in zip(points, in_view & inside_region(screen_positions))
                if is_inside
            }

        for item in found:
            mesh_drawable = self.viewport.drawable(item=item, identifier="mesh")
            if mesh_drawable is None or mesh_drawable.mesh_data() is None:
                continue
            screen_positions, in_view = self._mesh_on_screen(mesh_drawable=mesh_drawable)
            is_inside = in_view & inside_region(screen_positions)

            # -- Only what can be seen of it has to be inside
            visibility = mesh_drawable.vertex_visibility()
            if visibility is not None:
                is_inside = is_inside[visibility]
            if len(is_inside) and is_inside.all():
                inside.add(item)

        return [
            item
            for item in found
            if item in inside
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _shows_transform(self, item):
        """
        Says whether the axes of a plain transform are drawn, as the user can hide
        those of every one.

        Args:
            item: The item.

        Returns:
            True if they are.

        """
        drawable = self.viewport.drawable(item=item, identifier="transform")
        return drawable is not None and any(
            world_object.visible
            for world_object in drawable.world_objects
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _visible_vertices(self, candidates):
        """
        Keeps only the candidate vertices which are not hidden behind a
        surface. The scene is drawn again with only the mesh surfaces, and
        each vertex is picked where it sits on the screen: it is visible when
        nothing is there, or the pick lands on its own mesh at the vertex or a
        vertex it shares an edge with. A pick on anything else means
        something is in front of it.

        Args:
            candidates: {item: (mesh drawable, vertex ids, screen positions of
                every vertex)} from _vertices_in_region.

        Returns:
            An {item: vertex ids} dict, holding only meshes with visible
            vertices inside.

        """
        # -- Hide everything but the mesh surfaces, such as the vertex points
        # -- and bones, or what a tool draws, which would otherwise be picked
        # -- over them
        hidden = []
        for world_object in (*self.viewport.drawn.children, *self.viewport.interaction_drawn.children):
            drawable = self.viewport.drawable_for_world_object(world_object=world_object)
            if drawable is not None and drawable.identifier == "mesh":
                continue
            if world_object.visible:
                world_object.visible = False
                hidden.append(world_object)

        entries = {}
        try:
            # -- Drawn into the renderer's own buffers, not to the screen
            self.viewport.renderer.render(
                self.viewport.gfx_scene,
                self.viewport.camera,
                flush=False,
            )

            for item, (mesh_drawable, vertex_ids, screen_positions) in candidates.items():
                edges = self.tool._edge_keys(mesh_data=mesh_drawable.mesh_data())
                vertex_count = len(screen_positions)

                visible_ids = [
                    vertex_id
                    for vertex_id in vertex_ids
                    if self._vertex_visible(
                        item=item,
                        vertex_id=int(vertex_id),
                        screen_position=screen_positions[vertex_id],
                        edges=edges,
                        vertex_count=vertex_count,
                    )
                ]
                if visible_ids:
                    entries[item] = np.asarray(visible_ids, dtype=np.int64)

        finally:
            # -- Put back what was hidden, and draw the scene as it was
            for world_object in hidden:
                world_object.visible = True
            self.viewport.request_draw()

        return entries

    # ------------------------------------------------------------------------------------------------------------------
    def _vertex_visible(self, item, vertex_id, screen_position, edges, vertex_count):
        """
        Says whether one vertex is visible, from a pick where it sits on the
        screen. Only correct straight after _visible_vertices draws the mesh
        surfaces alone.

        Args:
            item: The mesh item the vertex belongs to.
            vertex_id: The vertex to check.
            screen_position: Where the vertex is on the screen.
            edges: The mesh's edges, from _edge_keys.
            vertex_count: The number of vertices in the mesh.

        Returns:
            True if nothing is in front of the vertex.

        """
        pick_info = self.viewport.renderer.get_pick_info((float(screen_position[0]), float(screen_position[1])))
        drawable = self.viewport.drawable_for_world_object(world_object=pick_info.get("world_object"))

        # -- Nothing there, so nothing is in front of it, as for a vertex on
        # -- the outline of its mesh
        if drawable is None:
            return True

        # -- Another mesh is in front of it
        if drawable.item() is not item or drawable.identifier != "mesh":
            return False

        # -- Its own mesh: visible if the surface there is at the vertex or
        # -- beside it, rather than a part of the mesh in front of it
        picked_id = drawable.vertex_from_pick(pick_info=pick_info)
        if picked_id is None:
            return False

        if picked_id == vertex_id:
            return True

        first, second = sorted((vertex_id, picked_id))
        return first * vertex_count + second in edges

    # -- Screen space
    # ------------------------------------------------------------------------------------------------------------------
    def _to_screen(self, world_positions):
        """
        Projects world positions onto the viewport's screen.

        Args:
            world_positions: An (n, 3) array of world positions.

        Returns:
            An (n, 2) array of screen positions in logical pixels, and an (n,)
            array of bools saying which are in front of the camera and
            between its near and far planes.

        """
        clip = self.tool._transform_points_homogeneous(
            points=world_positions,
            matrix=self.viewport.camera.camera_matrix,
        )

        w = clip[:, 3]
        in_front = w > 1e-9
        safe_w = np.where(in_front, w, 1.0)
        ndc = clip[:, :3] / safe_w[:, None]
        in_view = in_front & (ndc[:, 2] >= 0.0) & (ndc[:, 2] <= 1.0)

        width, height = self.viewport.renderer.logical_size
        screen_positions = np.column_stack(
            (
                (ndc[:, 0] + 1.0) * 0.5 * width,
                (1.0 - ndc[:, 1]) * 0.5 * height,
            ),
        )
        return screen_positions, in_view

    # ------------------------------------------------------------------------------------------------------------------
    def _from_screen(self, screen_positions):
        """
        Places screen positions in the world, just in front of the camera, so
        that something drawn there appears at those positions on the screen.

        Args:
            screen_positions: An (n, 2) array of screen positions in logical
                pixels.

        Returns:
            An (n, 3) float32 array of world positions.

        """
        width, height = self.viewport.renderer.logical_size
        screen_positions = np.asarray(screen_positions, dtype=np.float64)

        # -- Halfway into the depth range is always between the near and far
        # -- planes. The outline is drawn without depth testing, so how deep
        # -- it is does not matter otherwise.
        ndc = np.column_stack(
            (
                screen_positions[:, 0] / width * 2.0 - 1.0,
                1.0 - screen_positions[:, 1] / height * 2.0,
                np.full(len(screen_positions), 0.5),
            ),
        )
        world = self.tool._transform_points_homogeneous(
            points=ndc,
            matrix=np.linalg.inv(self.viewport.camera.camera_matrix),
        )
        return (world[:, :3] / world[:, 3:4]).astype(np.float32)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_outline(self, pointer_position):
        """
        Draws the region being dragged: the lasso through the path, closed
        back to its start, or the box from the press to the pointer.

        Args:
            pointer_position: Where the pointer is now.

        """
        if self.tool.region_mode == REGION_MODE_BOX:
            (x0, y0), (x1, y1) = self.press_position, pointer_position
            outline_points = [
                (x0, y0),
                (x1, y0),
                (x1, y1),
                (x0, y1),
                (x0, y0),
            ]

        else:
            outline_points = self.path + [
                pointer_position,
                self.path[0],
            ]

        self.outline.material.color = preferences.get_preference(preference_id="tools.select.region_colour")
        self.outline.geometry = gfx.Geometry(positions=self._from_screen(screen_positions=outline_points))
        self.outline.visible = True
        self.viewport.request_draw()
