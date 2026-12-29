"""
What the Move, Rotate and Scale tools share: which selection type they work
on, where the pivot sits and which way its axes point, the gizmo, and turning
a drag on a handle into one undoable change.

Each tool only says which gizmo it draws and what a drag on each of its
handles means, as a change in the pivot's own axes:

    class MoveTool(TransformToolMixin, skinned_alive.Tool):
        identifier = "move"
        gizmo_class = MoveGizmo

        def drag_delta(self, context):
            return translation along the handle, as a 4x4 matrix

The base class turns that into a change in the world, around the pivot, and
applies it to what was selected when the drag started. A drag is previewed
outside the undo history and recorded as one step when the button is let go.
Esc cancels a drag, or stops the tool when there is no drag.

The shared settings live in preferences, so the three tools always agree and
keep them between sessions:

    tools.transform.selection_type      "objects", which are bones, transforms and
                                        meshes with no skin, or "vertices"
    tools.transform.space               "world", "local", "parent" or "layer"
    tools.transform.pivot               "center", "first", "last" or "individual", where
                                        each object turns and scales around itself
    tools.transform.child_compensation  whether what is directly below a moved item
                                        stays where it is in the world

In the tools column they are one widget, which the first of them makes for all. The
numbers at the top of it are in boxes.py, and go through the same Edit as a drag.

TransformToolMixin is not a Tool itself. The tool factory picks up every Tool
it can see in the plugin files, including ones imported from elsewhere, so a
shared Tool base class would be offered as a tool of its own.
"""
import dataclasses
import functools
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import signalling
from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.extensions.tools.plugins.transform import boxes
from skinned_alive.extensions.tools.plugins.transform import gizmos
from skinned_alive.extensions.tools.plugins.transform import targets
from skinned_alive.extensions.tools.plugins.transform.pivot import (
    PivotPosition,
    PivotSpace,
    own_frame,
    pivot_frame,
    rotation_of,
)
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# -- {space: (what its button is called, its icon, what it does)}
SPACE_BUTTONS = {
    PivotSpace.WORLD: ("World Space", "space_global", "The handles point along the axes of the world"),
    PivotSpace.LOCAL: ("Local Space", "space_object", "The handles point along the axes of what is selected"),
    PivotSpace.PARENT: ("Parent Space", "space_parent", "The handles point along the axes of its parent"),
    PivotSpace.LAYER: (
        "Layer Space",
        "space_layer",
        "The handles point along the axes of the transform layer below the active one",
    ),
}

# -- The same for where the pivot is. The others are only in the right-click options.
PIVOT_BUTTONS = {
    PivotPosition.CENTER: (
        "Center of Selection",
        "pivot_center",
        "Everything selected turns and scales around the middle of the selection",
    ),
    PivotPosition.INDIVIDUAL: (
        "Individual Objects",
        "pivot_individual",
        "Each selected object turns and scales around its own transform",
    ),
}

# -- The preferences the three tools share, and their defaults
SHARED_PREFERENCES = [
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.selection_type",
        label="Selection Type",
        default_value=targets.OBJECTS,
        ui_type="item",
        options=list(targets.TARGETS_BY_SELECTION_TYPE),
    ),
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.space",
        label="Space",
        default_value=PivotSpace.LAYER.value,
        ui_type="item",
        options=[
            space.value
            for space in PivotSpace
        ],
    ),
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.pivot",
        label="Pivot",
        default_value=PivotPosition.INDIVIDUAL.value,
        ui_type="item",
        options=[
            position.value
            for position in PivotPosition
        ],
    ),
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.child_compensation",
        label="Child Compensation",
        default_value=False,
        ui_type="bool",
    ),

    # -- The gizmo's size on the screen, in pixels
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.gizmo_size",
        label="Gizmo Size",
        default_value=110.0,
        ui_type="float",
    ),

    # -- One colour for each part of the gizmo. gizmos.py reads them by
    # -- building the id from the part.
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.gizmo_x_colour",
        label="Gizmo X Colour",
        default_value=[0.886, 0.325, 0.294, 1.0],
        ui_type="rgba",
    ),
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.gizmo_y_colour",
        label="Gizmo Y Colour",
        default_value=[0.424, 0.753, 0.29, 1.0],
        ui_type="rgba",
    ),
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.gizmo_z_colour",
        label="Gizmo Z Colour",
        default_value=[0.29, 0.545, 0.886, 1.0],
        ui_type="rgba",
    ),
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.gizmo_view_colour",
        label="Gizmo View Colour",
        default_value=[0.847, 0.847, 0.847, 1.0],
        ui_type="rgba",
    ),
    skinned_alive.preferences.Preference(
        preference_id="tools.transform.gizmo_highlight_colour",
        label="Gizmo Highlight Colour",
        default_value=[1.0, 0.824, 0.247, 1.0],
        ui_type="rgba",
    ),
]


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Ray:
    """
    A line from a point out in one direction.
    """
    origin: np.ndarray
    direction: np.ndarray


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class DragContext:
    """
    Everything a tool needs to work out what a drag on a handle has done so
    far. Positions and directions are in the pivot's own space, where the
    pivot is at the origin and its axes are x, y and z.
    """

    # -- The handle being dragged, such as "x" or "xy"
    handle: str

    # -- The ray under the pointer when the drag started, and now
    start_ray: Ray
    ray: Ray

    # -- The pointer on the screen when the drag started, and now, and the
    # -- pivot on the screen, all in logical pixels
    start_pointer: np.ndarray
    pointer: np.ndarray
    pivot_on_screen: np.ndarray

    # -- The direction the camera looks
    view_direction: np.ndarray

    # -- True while ctrl is held, to snap to the tool's steps
    snap: bool

    # -- Kept for the whole drag, for a tool to keep its own working in, such
    # -- as an angle built up over the drag
    state: dict

    # -- Which way right, up and back towards the viewer are on the screen, as the
    # -- columns of a rotation
    camera_axes: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(3))

    # -- How long one unit of the gizmo is on the screen, in logical pixels
    gizmo_pixels: float = 100.0


# ----------------------------------------------------------------------------------------------------------------------
class Edit:
    """
    One change to what was selected when it began, given by begin_edit. It is previewed
    as often as needed, outside of the undo history, and is then kept or cancelled.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        target: Any,
        capture: targets.Capture,
        frame_of: Callable[[targets.Reference], np.ndarray] | None = None,
    ):
        """
        Changes nothing yet.

        Args:
            target: What can change the capture, from targets.py.
            capture: The Capture.
            frame_of: Gives the pivot of one item, when each has its own. The change is
                then one around the pivot of capture.last_uncarried, and each item gets
                the same one around its own.

        """
        self.capture = capture
        self._target = target

        # -- {item: what takes a change around the pivot given to one around its own}, or
        # -- None when they share the pivot
        self._to_own_pivots = None
        if frame_of is not None:
            shared_inverse = np.linalg.inv(frame_of(capture.last_uncarried))
            self._to_own_pivots = {
                item: frame_of(reference) @ shared_inverse
                for item, reference in target.references(capture=capture).items()
            }

        # -- The change in the world so far, or None before the first
        self._world_delta: np.ndarray | None = None

    # ------------------------------------------------------------------------------------------------------------------
    def preview(self, world_delta: np.ndarray) -> None:
        """
        Shows a change, in place of the one before.

        Args:
            world_delta: The 4x4 change in the world, from how things were at the start.

        """
        self._world_delta = world_delta
        with skinned_alive.undo_suspended():
            self._apply()

    # ------------------------------------------------------------------------------------------------------------------
    def commit(self, label: str) -> None:
        """
        Records the last change as one undo step: put back what was there without
        recording it, then make the change with recording on, so undo goes straight
        back to the start.

        Args:
            label: What the undo step is called.

        """
        if self._world_delta is None:
            return
        with skinned_alive.undo_suspended():
            self._target.restore(capture=self.capture)
        with skinned_alive.undo_chunk(label):
            self._apply()

    # ------------------------------------------------------------------------------------------------------------------
    def _apply(self) -> None:
        """
        Makes the last change, around the pivot of each item if they have their own.

        """
        if self._to_own_pivots is None:
            self._target.apply(capture=self.capture, world_delta=self._world_delta)
            return
        self._target.apply_to_each(
            capture=self.capture,
            world_deltas={
                item: to_own @ self._world_delta @ np.linalg.inv(to_own)
                for item, to_own in self._to_own_pivots.items()
            },
        )

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """
        Puts back what was there, recording nothing.

        """
        if self._world_delta is not None:
            with skinned_alive.undo_suspended():
                self._target.restore(capture=self.capture)


# ----------------------------------------------------------------------------------------------------------------------
class TransformToolMixin:
    """
    The shared behaviour of the Move, Rotate and Scale tools. Mix it in before
    skinned_alive.Tool, and give the class:

        identifier, label           as for any tool
        icon                        the path of its icon
        gizmo_class                 the Gizmo subclass to draw
        default_keys                the keys which start and stop it, until the user
                                    chooses others
        uses_pivot                  False if it makes no difference where the pivot is
        drag_delta()                what a drag on a handle does
    """
    label = ""
    icon: str | None = None
    expose_to_domains = ["transformation"]
    gizmo_class = gizmos.Gizmo
    default_keys: tuple[str, ...] = ()
    uses_pivot = True

    preferences = list(SHARED_PREFERENCES)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Registers the shortcut which starts and stops the tool.

        Args:
            *args: Passed on to Tool.
            **kwargs: Passed on to Tool.

        """
        super().__init__(*args, **kwargs)

        # -- The session running, if any
        self._session = None

        # -- Emitted with True when the tool starts and False when it stops
        self.running_changed = signalling.Signal()

        self.application().shortcuts.register_shortcut(
            identifier=f"tool.{self.identifier}.toggle",
            callable_object=self.toggle,
            default_keys=self.default_keys,
            label=f"Start or stop {self.label}",
        )

    # -- For subclasses
    # ------------------------------------------------------------------------------------------------------------------
    def drag_delta(self, context: DragContext) -> np.ndarray | None:
        """
        Works out the change a drag has made so far, from its start.

        Args:
            context: The handle, the rays and the pointer positions.

        Returns:
            The change as a 4x4 matrix in the pivot's own space, or None to
            leave things as they were at the last move, such as when the
            pointer cannot be followed along the handle.

        """
        return None

    # -- Options
    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def selection_types(cls) -> list[str]:
        """
        Gives the selection types the tools can work on.

        Returns:
            The selection type identifiers.

        """
        return list(targets.TARGETS_BY_SELECTION_TYPE)

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def selection_type(self) -> str:
        """
        Gives what the tools work on.

        Returns:
            "objects" or "vertices". A stored value which is neither, such as one
            from before objects were all of bones, transforms and meshes, gives
            "objects".

        """
        type_identifier = preferences.get_preference(preference_id="tools.transform.selection_type")
        return type_identifier if type_identifier in targets.TARGETS_BY_SELECTION_TYPE else targets.OBJECTS

    # ------------------------------------------------------------------------------------------------------------------
    @selection_type.setter
    def selection_type(self, type_identifier: str) -> None:
        """
        Sets the selection type the tools work on.

        Args:
            type_identifier: One of selection_types(). A ValueError is raised
                for anything else.

        """
        if type_identifier not in targets.TARGETS_BY_SELECTION_TYPE:
            raise ValueError(f"{type_identifier!r} is not one of {self.selection_types()}")

        preferences.set_preference(
            preference_id="tools.transform.selection_type",
            value=type_identifier,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def space(self) -> PivotSpace:
        """
        Gives which way the pivot's axes point.

        Returns:
            The PivotSpace. A stored value which is not one gives WORLD.

        """
        try:
            return PivotSpace(preferences.get_preference(preference_id="tools.transform.space"))
        except ValueError:
            return PivotSpace.WORLD

    # ------------------------------------------------------------------------------------------------------------------
    @space.setter
    def space(self, space: PivotSpace | str) -> None:
        """
        Sets which way the pivot's axes point.

        Args:
            space: A PivotSpace, or its value such as "local".

        """
        preferences.set_preference(
            preference_id="tools.transform.space",
            value=PivotSpace(space).value,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def pivot_position(self) -> PivotPosition:
        """
        Gives where the pivot sits.

        Returns:
            The PivotPosition. A stored value which is not one gives CENTER.

        """
        try:
            return PivotPosition(preferences.get_preference(preference_id="tools.transform.pivot"))
        except ValueError:
            return PivotPosition.CENTER

    # ------------------------------------------------------------------------------------------------------------------
    @pivot_position.setter
    def pivot_position(self, position: PivotPosition | str) -> None:
        """
        Sets where the pivot sits.

        Args:
            position: A PivotPosition, or its value such as "first".

        """
        preferences.set_preference(
            preference_id="tools.transform.pivot",
            value=PivotPosition(position).value,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def child_compensation(self) -> bool:
        """
        Says whether what is directly below a moved item stays where it is.

        Returns:
            True if it does.

        """
        return bool(preferences.get_preference(preference_id="tools.transform.child_compensation"))

    # ------------------------------------------------------------------------------------------------------------------
    @child_compensation.setter
    def child_compensation(self, is_on: bool) -> None:
        """
        Sets whether what is directly below a moved item stays where it is.

        Args:
            is_on: True to keep it in place.

        """
        preferences.set_preference(
            preference_id="tools.transform.child_compensation",
            value=bool(is_on),
        )

    # -- The selection and the pivot
    # ------------------------------------------------------------------------------------------------------------------
    def capture(self, include_carried: bool = False) -> tuple[Any, targets.Capture | None]:
        """
        Captures the selection of the tools' selection type as it is now.

        Args:
            include_carried: Whether an object below another selected one is changed on
                its own as well. Vertices are never below one another.

        Returns:
            The targets object which can change it, and the Capture, which is
            None when nothing the tools can work on is selected.

        """
        target = targets.TARGETS_BY_SELECTION_TYPE[self.selection_type]()
        options = {"include_carried": True} if include_carried else {}
        capture = target.capture(
            selection=self.application().selection(),
            keep_children=self.child_compensation,
            **options,
        )
        return target, capture

    # ------------------------------------------------------------------------------------------------------------------
    def pivot_frame(self, capture: targets.Capture | None = None) -> np.ndarray | None:
        """
        Gives the pivot as a 4x4 matrix with no scale, from the tools' space
        and pivot position.

        Args:
            capture: What to work it out from. When None, the selection as it
                is now.

        Returns:
            The matrix, or None when there is nothing to transform.

        """
        if capture is None:
            _, capture = self.capture()

        return pivot_frame(
            capture=capture,
            space=self.space,
            position=self.pivot_position,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def begin_edit(
        self,
        uses_pivot: bool | None = None,
        space: PivotSpace | None = None,
        at_layer: bool = False,
    ) -> "Edit | None":
        """
        Gets ready to change what is selected, from a drag of the gizmo or a number.
        The user is told of anything which can not be moved.

        Args:
            uses_pivot: False for a move, which is the same for everything wherever the
                pivot is. When None, what the tool says.
            space: Whose axes the change is along, for when each item has a pivot of its
                own. When None, those of the tools' space.
            at_layer: Whether those pivots are at the active layer of each item, see
                own_frame.

        Returns:
            The Edit, or None if there is nothing to change.

        """
        if uses_pivot is None:
            uses_pivot = self.uses_pivot
        is_individual = (
            uses_pivot
            and self.pivot_position is PivotPosition.INDIVIDUAL
            and self.selection_type == targets.OBJECTS
        )
        target, capture = self.capture(include_carried=is_individual)
        if capture is None:
            return None

        for problem in target.problems(capture=capture):
            self.send_message(text=problem, kind=skinned_alive.MessageKind.REFUSAL)
        if not target.has_anything_to_move(capture=capture):
            return None

        frame_of = None
        if is_individual:
            frame_of = functools.partial(own_frame, space=space or self.space, at_layer=at_layer)
        return Edit(target=target, capture=capture, frame_of=frame_of)

    # -- Interactive
    # ------------------------------------------------------------------------------------------------------------------
    def start(self, viewport=None) -> None:
        """
        Starts the tool in a viewport: the gizmo is drawn at the pivot, and
        dragging its handles transforms the selection. Clicks and drags off
        the gizmo go on selecting. It runs until stop(), Esc,
        or until another interaction starts.

        Args:
            viewport: The viewport to work in. When None, the active one.

        """
        viewport = viewport or self.application().active_viewport()
        if viewport is None:
            return

        session = _TransformSession(
            tool=self,
            viewport=viewport,
        )

        viewport.begin_interaction(
            world_objects=session.world_objects(),
            handlers={
                "pointer_down": session.on_pointer_down,
                "pointer_move": session.on_pointer_move,
                "pointer_up": session.on_pointer_up,
                "key_down": session.on_key_down,
            },
            on_end=session.on_end,
            takes_camera=False,
            buttons=[1],
        )

        # -- Connected only once the interaction is running, as starting it
        # -- ends any other, which may be another transform tool
        viewport.before_draw.connect(session.on_before_draw)
        self._session = session
        self.running_changed.emit(True)
        session.say_what_is_skinned()

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self, viewport=None) -> None:
        """
        Stops the tool, if it is running. A drag under way is cancelled.

        Args:
            viewport: The viewport it is running in. When None, the one the
                session is running in.

        """
        if self._session is None:
            return

        viewport = viewport or self._session.viewport
        viewport.end_interaction()

    # ------------------------------------------------------------------------------------------------------------------
    def toggle(self) -> None:
        """
        Stops the tool if it is running, and otherwise starts it. This is what
        the shortcut calls.

        """
        if self.is_running():
            self.stop()
        else:
            self.start()

    # ------------------------------------------------------------------------------------------------------------------
    def activate(self) -> None:
        """
        Starts the tool in the active viewport, unless it is already running.

        """
        if not self.is_running():
            self.start()

    # ------------------------------------------------------------------------------------------------------------------
    def is_running(self) -> bool:
        """
        Says whether the tool is running.

        Returns:
            True if it is running.

        """
        return self._session is not None

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget | None:
        """
        Builds the widget for every transform tool of a domain: the numbers of what is
        selected, a border with a button which starts and stops each tool, and one with
        the options they share. The first of the tools gives it, and the others give
        nothing.

        Args:
            domain: The domain it is shown in, whose colour it takes, or None
                for the main domain of the tool.

        Returns:
            The QWidget, or None if another tool gives it.

        """
        identifier = domain.identifier if domain else self.expose_to_domains[0]
        tools = sorted(
            (
                tool
                for tool in self.application().tools()
                if isinstance(tool, TransformToolMixin) and identifier in tool.expose_to_domains
            ),
            key=lambda tool: (tool.expose_to_domains[0] != identifier, tool.order, tool.identifier),
        )

        # -- With no domain it is not in the column, so there has to be a widget
        if domain is not None and tools[0] is not self:
            return None

        colour = theme.domain_colour([identifier])
        buttons = library.tool_container(label="Tools", colour=colour, depth=2)
        for tool in tools:
            buttons.add_widget(tool.button(colour=colour), label=tool.identifier)

        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(boxes.ValueBoxes(tool=self, colour=colour), 0, QtCore.Qt.AlignLeft)
        layout.addWidget(buttons, 0, QtCore.Qt.AlignLeft)
        layout.addWidget(self._options_container(colour=colour), 0, QtCore.Qt.AlignLeft)
        return widget

    # ------------------------------------------------------------------------------------------------------------------
    def button(self, colour: QtGui.QColor) -> library.ColourButton:
        """
        Builds the button which starts and stops this tool. A right-click on it shows
        the options which have no button of their own.

        Args:
            colour: The colour of the icon.

        Returns:
            The button.

        """
        button = library.ColourButton(
            label=self.label,
            colour=colour,
            icon_path=self.icon,
            create_options=self.options_ui,
        )
        shortcut_identifier = f"tool.{self.identifier}.toggle"
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier=shortcut_identifier,
        )
        button.setProperty("skinned_alive_tooltip", self.identifier)
        button.setProperty("skinned_alive_shortcuts", [shortcut_identifier])
        button.clicked.connect(self.toggle)
        button.follow(
            is_active=self.is_running,
            changed=self.running_changed,
        )
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def _options_container(self, colour: QtGui.QColor) -> library.BorderedContainer:
        """
        Builds the border with the spaces, of which one is always down, where the pivot
        is, and child compensation. They follow the preferences.

        Args:
            colour: The colour of the icons.

        Returns:
            The container.

        """
        container = library.tool_container(label="Options", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "transform_options")
        for space, (label, icon, tool_tip) in SPACE_BUTTONS.items():
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(functools.partial(self._set_space, space))
            button.follow(
                is_active=functools.partial(self._is_space, space),
                changed=preferences.Preferences.changed,
            )
            container.add_widget(button, label=space.value)

        for position, (label, icon, tool_tip) in PIVOT_BUTTONS.items():
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(functools.partial(self._set_pivot_position, position))
            button.follow(
                is_active=functools.partial(self._is_pivot_position, position),
                changed=preferences.Preferences.changed,
            )
            container.add_widget(button, label=position.value)

        container.add_widget(
            library.switch_setting(
                preference_id="tools.transform.child_compensation",
                label="Child Compensation",
                colour=colour,
                icon_path=resources.icon("child_compensation"),
                tool_tip="Keeps what is directly below in its place in the world",
            ),
            label="child_compensation",
        )
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def _set_space(self, space: PivotSpace, *args: Any) -> None:
        """
        Sets the space, for a button.

        Args:
            space: The space.
            *args: Whatever the signal passes, which is not used.

        """
        self.space = space

    # ------------------------------------------------------------------------------------------------------------------
    def _is_space(self, space: PivotSpace) -> bool:
        """
        Says whether a space is the one in use, for a button.

        Args:
            space: The space.

        Returns:
            True if it is.

        """
        return self.space is space

    # ------------------------------------------------------------------------------------------------------------------
    def _set_pivot_position(self, position: PivotPosition, *args: Any) -> None:
        """
        Sets where the pivot is, for a button.

        Args:
            position: Where.
            *args: Whatever the signal passes, which is not used.

        """
        self.pivot_position = position

    # ------------------------------------------------------------------------------------------------------------------
    def _is_pivot_position(self, position: PivotPosition) -> bool:
        """
        Says whether the pivot is somewhere, for a button.

        Args:
            position: Where.

        Returns:
            True if it is.

        """
        return self.pivot_position is position

    # ------------------------------------------------------------------------------------------------------------------
    def options_ui(self) -> QtWidgets.QWidget:
        """
        Builds the options which have no button of their own, which are the same
        ones for every transform tool. It shows them as they are now, and does not
        follow changes made elsewhere.

        Returns:
            The QWidget.

        """
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QFormLayout(widget)
        for label, attribute, choices in (
            ("Works on", "selection_type", self.selection_types()),
            ("Pivot", "pivot_position", PivotPosition),
        ):
            layout.addRow(label, self._create_option(attribute=attribute, choices=choices))
        return widget

    # ------------------------------------------------------------------------------------------------------------------
    def _create_option(self, attribute: str, choices: Iterable) -> QtWidgets.QComboBox:
        """
        Makes the list for one of the options.

        Args:
            attribute: The name of the property it sets.
            choices: What the property can be set to, as text or as enum members.

        Returns:
            The list.

        """
        combo_box = QtWidgets.QComboBox()
        for choice in choices:
            value = getattr(choice, "value", choice)
            combo_box.addItem(value.replace("_", " ").capitalize(), value)

        current = getattr(self, attribute)
        combo_box.setCurrentIndex(combo_box.findData(getattr(current, "value", current)))
        combo_box.currentIndexChanged.connect(
            lambda index: setattr(self, attribute, combo_box.itemData(index)),
        )
        return combo_box


# ----------------------------------------------------------------------------------------------------------------------
class _TransformSession:
    """
    The state of one run of a transform tool: its gizmo, and the drag under
    way, if any. It is private to this plugin, so there is no base class and no
    factory.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool, viewport):
        """
        Builds the gizmo.

        Args:
            tool: The transform tool which started the session.
            viewport: The viewport it runs in.

        """
        self.tool = tool
        self.viewport = viewport
        self.gizmo = tool.gizmo_class(viewport=viewport)

        # -- Only set while a handle is being dragged
        self.drag = None

        # -- The skinned meshes which the user was last told can not be moved
        self._skinned = []
        self._selection = tool.application().selection()
        self._selection.changed.connect(self.say_what_is_skinned)

        # -- The options are shared, so any of the tools or the preferences can change
        # -- them
        preferences.Preferences.changed.connect(self.on_preferences_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def world_objects(self) -> list:
        """
        Gives what the session draws, which is the gizmo.

        Returns:
            The pygfx world objects.

        """
        return [
            self.gizmo.root,
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def say_what_is_skinned(self, *args) -> None:
        """
        Says so when a mesh with a skin is selected, as there is then no gizmo for
        it. Said once for each selection.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        skinned = []
        if self.tool.selection_type == targets.OBJECTS:
            skinned = targets.skinned_meshes(selection=self._selection)
        is_new = skinned != self._skinned
        self._skinned = skinned
        if skinned and is_new:
            names = skinned_alive.library("transforms").names_text(items=skinned)
            self.tool.send_message(
                text=f"{names} can not be moved, as a skin places it",
                kind=skinned_alive.MessageKind.REFUSAL,
            )

    # -- Events
    # ------------------------------------------------------------------------------------------------------------------
    def on_preferences_changed(self, *args) -> None:
        """
        Draws again, so that the gizmo follows a change of option.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def on_before_draw(self, delta: float) -> None:
        """
        Puts the gizmo at the pivot before every frame, so it follows the
        selection, undo, a drag and the camera.

        Args:
            delta: The seconds since the last frame, which are not used.

        """
        self.gizmo.place(frame=self.tool.pivot_frame())

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_down(self, event) -> bool:
        """
        Starts a drag when the left button goes down on a handle. Anything else
        selects.

        Args:
            event: The pygfx pointer event.

        Returns:
            True if the press was on a handle.

        """
        if self.drag is None and event.button == 1 and not _held(modifiers=event.modifiers, key="alt"):
            handle = self.gizmo.handle_at(x=event.x, y=event.y)
            if handle is not None:
                self._start_drag(handle=handle, event=event)
                return True
        return self.drag is not None

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_move(self, event) -> None:
        """
        Follows a drag, or highlights the handle under the pointer.

        Args:
            event: The pygfx pointer event.

        """
        if self.drag is not None:
            self._follow_drag(event=event)
            return

        self.gizmo.set_highlight(handle=self.gizmo.handle_at(x=event.x, y=event.y))

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_up(self, event) -> None:
        """
        Ends a drag as one undo step.

        Args:
            event: The pygfx pointer event.

        """
        if self.drag is not None and event.button == 1:
            self._commit()

    # ------------------------------------------------------------------------------------------------------------------
    def on_key_down(self, key: str) -> bool:
        """
        Esc cancels a drag, or stops the tool when there is no drag.

        Args:
            key: The key in canonical form, such as "escape".

        Returns:
            True if the key was used, so it goes no further.

        """
        if key != "escape":
            return False

        if self.drag is not None:
            self._cancel()
        else:
            self.viewport.end_interaction()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def on_end(self) -> None:
        """
        Called by the viewport when the session ends for any reason. A drag
        under way is cancelled rather than half kept.

        """
        if self.drag is not None:
            self._cancel()

        self.viewport.before_draw.disconnect(self.on_before_draw)
        self._selection.changed.disconnect(self.say_what_is_skinned)
        preferences.Preferences.changed.disconnect(self.on_preferences_changed)
        self.tool._session = None
        self.tool.running_changed.emit(False)

    # -- The drag
    # ------------------------------------------------------------------------------------------------------------------
    def _start_drag(self, handle: str, event) -> None:
        """
        Captures the selection and the pivot, ready to follow the pointer.

        Args:
            handle: The handle pressed on.
            event: The pygfx pointer event.

        """
        edit = self.tool.begin_edit()
        if edit is None:
            return

        frame = self.tool.pivot_frame(capture=edit.capture)
        pointer = np.array([event.x, event.y], dtype=np.float64)

        self.drag = _Drag(
            handle=handle,
            edit=edit,
            frame=frame,
            start_ray=self._local_ray(frame=frame, pointer=pointer),
            start_pointer=pointer,
            pivot_on_screen=to_screen(viewport=self.viewport, position=frame[:3, 3]),
        )
        self.gizmo.set_highlight(handle=handle)

    # ------------------------------------------------------------------------------------------------------------------
    def _follow_drag(self, event) -> None:
        """
        Applies what the drag has done so far, from the start, as a preview
        which is kept out of the undo history.

        Args:
            event: The pygfx pointer event.

        """
        drag = self.drag
        pointer = np.array([event.x, event.y], dtype=np.float64)

        local_delta = self.tool.drag_delta(
            context=DragContext(
                handle=drag.handle,
                start_ray=drag.start_ray,
                ray=self._local_ray(frame=drag.frame, pointer=pointer),
                start_pointer=drag.start_pointer,
                pointer=pointer,
                pivot_on_screen=drag.pivot_on_screen,
                view_direction=drag.frame[:3, :3].T @ view_direction(viewport=self.viewport),
                snap=_held(modifiers=event.modifiers, key="control"),
                state=drag.state,
                camera_axes=drag.frame[:3, :3].T @ gizmos.camera_rotation(viewport=self.viewport),
                gizmo_pixels=self.gizmo.pixels(),
            ),
        )
        if local_delta is None:
            return

        # -- The change in the pivot's space, around the pivot, in the world
        drag.edit.preview(world_delta=drag.frame @ local_delta @ np.linalg.inv(drag.frame))
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _commit(self) -> None:
        """
        Records the whole drag as one undo step.

        """
        drag = self.drag
        self.drag = None
        drag.edit.commit(label=self.tool.label)
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _cancel(self) -> None:
        """
        Puts back what was there before the drag, recording nothing.

        """
        drag = self.drag
        self.drag = None
        drag.edit.cancel()
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _local_ray(self, frame: np.ndarray, pointer: np.ndarray) -> Ray:
        """
        Gives the ray under a point on the screen, in the pivot's own space.

        Args:
            frame: The pivot as a 4x4 matrix with no scale.
            pointer: The point on the screen, in logical pixels.

        Returns:
            The Ray.

        """
        world_ray = pointer_ray(viewport=self.viewport, pointer=pointer)
        inverse = np.linalg.inv(frame)
        return Ray(
            origin=inverse[:3, :3] @ world_ray.origin + inverse[:3, 3],
            direction=inverse[:3, :3] @ world_ray.direction,
        )


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class _Drag:
    """
    One drag of a handle, and the change it makes.
    """
    handle: str
    edit: "Edit"
    frame: np.ndarray
    start_ray: Ray
    start_pointer: np.ndarray
    pivot_on_screen: np.ndarray

    # -- Kept for the tool, see DragContext.state
    state: dict = dataclasses.field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------------------
def pointer_ray(viewport, pointer: np.ndarray) -> Ray:
    """
    Gives the ray from the camera through a point on the screen.

    Args:
        viewport: The viewport.
        pointer: The point on the screen, in logical pixels.

    Returns:
        The Ray, in world space.

    """
    width, height = viewport.renderer.logical_size
    ndc_x = pointer[0] / max(width, 1.0) * 2.0 - 1.0
    ndc_y = 1.0 - pointer[1] / max(height, 1.0) * 2.0

    # -- The points under the pointer on the near and far planes
    inverse = np.linalg.inv(np.asarray(viewport.camera.camera_matrix, dtype=np.float64))
    near = inverse @ np.array([ndc_x, ndc_y, 0.0, 1.0])
    far = inverse @ np.array([ndc_x, ndc_y, 1.0, 1.0])
    near = near[:3] / near[3]
    far = far[:3] / far[3]

    return Ray(
        origin=near,
        direction=skinned_alive.lib.vector.normalised(vectors=far - near),
    )


# ----------------------------------------------------------------------------------------------------------------------
def to_screen(viewport, position: np.ndarray) -> np.ndarray:
    """
    Gives where a world position is on the screen.

    Args:
        viewport: The viewport.
        position: The world position.

    Returns:
        The (x, y) position in logical pixels.

    """
    clip = np.asarray(viewport.camera.camera_matrix, dtype=np.float64) @ np.append(position, 1.0)
    w = clip[3] if abs(clip[3]) > 1e-9 else 1e-9
    width, height = viewport.renderer.logical_size
    return np.array(
        [
            (clip[0] / w + 1.0) * 0.5 * width,
            (1.0 - clip[1] / w) * 0.5 * height,
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def view_direction(viewport) -> np.ndarray:
    """
    Gives the direction a viewport's camera looks, in the world.

    Args:
        viewport: The viewport.

    Returns:
        The unit direction.

    """
    return -gizmos.camera_rotation(viewport=viewport)[:, 2]


# ----------------------------------------------------------------------------------------------------------------------
def closest_along_axis(ray: Ray, axis: np.ndarray) -> float | None:
    """
    Finds the point on a line through the origin which is closest to a ray,
    as a distance along the line.

    Args:
        ray: The ray.
        axis: The unit direction of the line.

    Returns:
        How far along the axis the closest point is, or None when the ray
        runs nearly along the line, where the point cannot be told.

    """
    along = float(np.dot(axis, ray.direction))
    denominator = 1.0 - along * along
    if denominator < 1e-6:
        return None

    to_origin = -ray.origin
    return (along * float(np.dot(ray.direction, to_origin)) - float(np.dot(axis, to_origin))) / denominator


# ----------------------------------------------------------------------------------------------------------------------
def ray_on_plane(ray: Ray, normal: np.ndarray) -> np.ndarray | None:
    """
    Finds where a ray meets a plane through the origin.

    Args:
        ray: The ray.
        normal: The plane's unit normal.

    Returns:
        The point, or None when the ray runs nearly along the plane.

    """
    facing = float(np.dot(normal, ray.direction))
    if abs(facing) < 1e-6:
        return None

    distance = -float(np.dot(normal, ray.origin)) / facing
    return ray.origin + ray.direction * distance


# ----------------------------------------------------------------------------------------------------------------------
def snapped(value: Any, step: float) -> Any:
    """
    Rounds a value, or each of an array of values, to the nearest step.

    Args:
        value: The value or array.
        step: The step. Zero or less leaves the value as it is.

    Returns:
        The rounded value.

    """
    if step <= 0.0:
        return value
    return np.round(np.asarray(value) / step) * step


# ----------------------------------------------------------------------------------------------------------------------
def _held(modifiers: Any, key: str) -> bool:
    """
    Says whether a modifier key is held.

    Args:
        modifiers: The pygfx event's modifiers, such as ("Shift", "Control").
        key: "alt", "control" or "shift".

    Returns:
        True if it is held.

    """
    held = {
        modifier.lower()
        for modifier in modifiers or ()
    }
    if key == "control":
        return "control" in held or "ctrl" in held
    return key in held
