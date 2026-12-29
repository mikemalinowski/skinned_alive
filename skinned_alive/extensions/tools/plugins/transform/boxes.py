"""
The boxes at the top of the transform tools, with the position, rotation and scale of
what is selected in the space the tools use. See values.py for what the numbers are.
"""
import functools
import math
from typing import Any

import numpy as np
from Qt import QtCore, QtGui, QtWidgets

import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive.extensions.tools.plugins.transform import targets, values
from skinned_alive.extensions.tools.plugins.transform.pivot import PivotSpace
from skinned_alive.ui.widgets import library

AXES = "xyz"
LABELS = {
    values.MOVE: "Move",
    values.ROTATE: "Rotate",
    values.SCALE: "Scale",
}
DECIMALS = {
    values.MOVE: 2,
    values.ROTATE: 1,
    values.SCALE: 2,
}

# -- How much a drag of one pixel changes a number. A move follows the size of what is
# -- on the screen, and this is only for when there is no viewport.
DRAG_STEPS = {
    values.MOVE: 0.01,
    values.ROTATE: 0.5,
    values.SCALE: 0.01,
}


# ----------------------------------------------------------------------------------------------------------------------
class ValueBoxes(QtWidgets.QWidget):
    """
    A border with three fields for each of moving, rotating and scaling. They follow
    the selection, whatever moves it, and the options of the tools. A change is made the
    way a drag of the gizmo is, so it is one undo step and it keeps the children in place
    if they are to be.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool: Any, colour: QtGui.QColor, parent: QtWidgets.QWidget | None = None):
        """
        Builds the fields.

        Args:
            tool: The transform tool whose options and selection to use.
            colour: The colour of the borders.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._tool = tool
        self._fields: dict[tuple[str, int], library.ValueField] = {}

        # -- The change under way, and the numbers when it began
        self._edit: Any = None
        self._start: values.Values | None = None

        # -- The angles which were last given, see values.Values
        self._likely_rotation: np.ndarray | None = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        for kind in values.KINDS:
            container = library.tool_container(label=LABELS[kind], colour=colour)
            for axis in range(3):
                container.add_widget(
                    self._create_field(kind=kind, axis=axis, colour=colour),
                    label=AXES[axis],
                )
            layout.addWidget(container, 0, QtCore.Qt.AlignLeft)

        # -- One change emits many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)

        # -- What is listened to for as long as the widget lives, that of the scene, and
        # -- that of what is selected, as (signal, what is connected to it)
        app = tool.application()
        self._connections = {"app": [], "scene": [], "items": []}
        self._listen(group="app", signal=app.scene_changed, slot=self._on_scene_changed)
        self._listen(group="app", signal=preferences.Preferences.changed, slot=self._on_preferences_changed)

        # -- By then its own methods can no longer be connected to destroyed
        self.destroyed.connect(functools.partial(_let_go, self._connections))
        self._on_scene_changed()
        self.refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def field(self, kind: str, axis: int) -> library.ValueField:
        """
        Gives one of the fields.

        Args:
            kind: One of values.KINDS.
            axis: 0, 1 or 2.

        Returns:
            The field.

        """
        return self._fields[kind, axis]

    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """
        Shows the numbers as they are now. A field which is being dragged keeps its
        own, and with nothing selected they are all empty.

        """
        self._refresh_timer.stop()
        _, capture = self._tool.capture()
        shown = self._read(capture=capture) if capture is not None else None
        for (kind, axis), field in self._fields.items():
            field.setEnabled(shown is not None)
            field.set_letter_colour(_axis_colour(axis=axis))
            if shown is not None and not field.dragging():
                with QtCore.QSignalBlocker(field):
                    field.set_value(shown.number(kind=kind, axis=axis))

    # ------------------------------------------------------------------------------------------------------------------
    def _create_field(self, kind: str, axis: int, colour: QtGui.QColor) -> library.ValueField:
        """
        Makes one of the fields.

        Args:
            kind: One of values.KINDS.
            axis: 0, 1 or 2.
            colour: The colour of the domain.

        Returns:
            The field.

        """
        letter = AXES[axis].upper()
        field = library.ValueField(
            letter=letter,
            label=f"{LABELS[kind]} {letter}",
            colour=colour,
            letter_colour=_axis_colour(axis=axis),
            decimals=DECIMALS[kind],
        )
        field.drag_started.connect(lambda value: self._begin(kind=kind, field=field))
        field.value_changed.connect(lambda value: self._preview(kind=kind, axis=axis, number=value))
        field.drag_finished.connect(lambda value: self._finish(kind=kind))
        field.drag_cancelled.connect(self._cancel)
        field.typed.connect(lambda value: self._on_typed(kind=kind, axis=axis, number=value))
        field.left.connect(lambda step: self._type_in_next(field=field, step=step))
        self._fields[kind, axis] = field
        return field

    # ------------------------------------------------------------------------------------------------------------------
    def _read(self, capture: targets.Capture) -> values.Values:
        """
        Reads the numbers of a capture, in the space of the tools.

        Args:
            capture: The capture.

        Returns:
            The Values.

        """
        return values.Values(
            capture=capture,
            space=self._tool.space,
            position=self._tool.pivot_position,
            likely_rotation=self._likely_rotation,
        )

    # -- Changing a number
    # ------------------------------------------------------------------------------------------------------------------
    def _begin(self, kind: str, field: library.ValueField | None = None) -> None:
        """
        Gets ready for a change. The user is told if nothing can be moved.

        Args:
            kind: One of values.KINDS.
            field: The field, if it is being dragged.

        """
        # -- A scale is always along the item's own axes, whatever the space is
        self._edit = self._tool.begin_edit(
            uses_pivot=kind != values.MOVE,
            space=PivotSpace.LOCAL if kind == values.SCALE else None,
            at_layer=self._tool.space is PivotSpace.LAYER,
        )
        if self._edit is None:
            return
        self._start = self._read(capture=self._edit.capture)
        if field is not None:
            field.set_drag_step(self._drag_step(kind=kind, capture=self._edit.capture))

    # ------------------------------------------------------------------------------------------------------------------
    def _preview(self, kind: str, axis: int, number: float) -> None:
        """
        Changes a number, for now.

        Args:
            kind: One of values.KINDS.
            axis: 0, 1 or 2.
            number: The number.

        """
        if self._edit is None:
            return
        delta = self._start.delta(kind=kind, axis=axis, number=number)
        if delta is None:
            return
        if kind == values.ROTATE:
            self._likely_rotation = self._start.rotation_with(axis=axis, number=number)
        self._edit.preview(world_delta=delta)
        self._request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _finish(self, kind: str) -> None:
        """
        Keeps the change, as one undo step.

        Args:
            kind: One of values.KINDS.

        """
        edit, self._edit, self._start = self._edit, None, None
        if edit is not None:
            edit.commit(label=LABELS[kind])
        self._request_draw()
        self.refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _cancel(self) -> None:
        """
        Goes back to before the change.

        """
        edit, self._edit, self._start = self._edit, None, None
        if edit is not None:
            edit.cancel()
        self._request_draw()
        self.refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_typed(self, kind: str, axis: int, number: float) -> None:
        """
        Makes the change the user typed.

        Args:
            kind: One of values.KINDS.
            axis: 0, 1 or 2.
            number: The number.

        """
        self._begin(kind=kind)
        self._preview(kind=kind, axis=axis, number=number)
        self._finish(kind=kind)

    # ------------------------------------------------------------------------------------------------------------------
    def _type_in_next(self, field: library.ValueField, step: int) -> None:
        """
        Goes on to type in the field below or above, and around from the last.

        Args:
            field: The field which was typed in.
            step: 1 for the one below, or -1 for the one above.

        """
        fields = list(self._fields.values())
        fields[(fields.index(field) + step) % len(fields)].start_typing()

    # ------------------------------------------------------------------------------------------------------------------
    def _drag_step(self, kind: str, capture: targets.Capture) -> float:
        """
        Works out how much a drag of one pixel changes a number. For a move that is
        about a pixel in the viewport, so it suits a scene of any size.

        Args:
            kind: One of values.KINDS.
            capture: What is moved.

        Returns:
            The step, which is 1, 2 or 5 times a power of ten.

        """
        viewport = self._tool.application().active_viewport()
        if kind != values.MOVE or viewport is None:
            return DRAG_STEPS[kind]

        size = float(viewport.world_units_per_pixel(position=capture.positions[-1]))
        if not math.isfinite(size) or size <= 0.0:
            return DRAG_STEPS[kind]
        power = 10.0 ** math.floor(math.log10(size))
        return power * min((1.0, 2.0, 5.0, 10.0), key=lambda step: abs(step - size / power))

    # ------------------------------------------------------------------------------------------------------------------
    def _request_draw(self) -> None:
        """
        Asks for the active viewport to be drawn again.

        """
        viewport = self._tool.application().active_viewport()
        if viewport is not None:
            viewport.request_draw()

    # -- What is listened to
    # ------------------------------------------------------------------------------------------------------------------
    def _listen(self, group: str, signal: Any, slot: Any) -> None:
        """
        Connects to a signal until its group is let go of.

        Args:
            group: "app", "scene" or "items".
            signal: The signal.
            slot: One of the methods of this widget.

        """
        signal.connect(slot)
        self._connections[group].append((signal, slot))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Follows the selection of the scene there is now.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        _let_go({"scene": self._connections["scene"]})
        self._listen(
            group="scene",
            signal=self._tool.application().selection().changed,
            slot=self._on_selection_changed,
        )
        self._on_selection_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preferences_changed(self, *args: Any) -> None:
        """
        Reads everything again, as what the tools work on may have changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        # -- Qt may delete this some time after the App is gone
        if self._tool.application() is None:
            return
        self._follow_items()
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_selection_changed(self, *args: Any) -> None:
        """
        Goes on to what is selected now. What is being typed was for something else.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        for field in self._fields.values():
            field.cancel()
        self._likely_rotation = None
        self._follow_items()
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _follow_items(self) -> None:
        """
        Listens to everything which can change the numbers of what is selected.

        """
        _let_go({"items": self._connections["items"]})
        selection = self._tool.application().selection()
        items = skinned_alive.library("transforms").selected_items(selection=selection)
        if self._tool.selection_type != targets.OBJECTS:
            items = [
                item
                for item in selection.get("vertices")
                if item.has_traits(["mesh", "transform"])
            ]
        for item in items:
            signals = [item.trait("transform").world_changed, item.trait("transform").changed]
            if item.has_trait("hierarchical"):
                signals.append(item.trait("hierarchical").parent_changed)
            if self._tool.selection_type != targets.OBJECTS:
                signals.append(item.trait("mesh").shape_changed)
                signals.extend(
                    stack.trait("deformer_stack").invalidated
                    for stack in skinned_alive.viewport.queries.deformer_stacks_of(item=item)
                )
            for signal in signals:
                self._listen(group="items", signal=signal, slot=self._on_item_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_item_changed(self, *args: Any, **kwargs: Any) -> None:
        """
        Refreshes once whatever is happening is over.

        Args:
            *args: Whatever the signal passes, which is not used.
            **kwargs: The same.

        """
        self._refresh_timer.start()

        # -- Another active layer moves nothing, but it can turn the gizmo
        self._request_draw()


# ----------------------------------------------------------------------------------------------------------------------
def _let_go(connections: dict[str, list], *args: Any) -> None:
    """
    Disconnects from signals. It is not a method, so that it can still be called once
    the widget is gone.

    Args:
        connections: {group: [(signal, what is connected to it)]}, which are emptied.
        *args: Whatever the signal passes, which is not used.

    """
    for group in connections.values():
        while group:
            signal, slot = group.pop()
            signal.disconnect(slot)


# ----------------------------------------------------------------------------------------------------------------------
def _axis_colour(axis: int) -> QtGui.QColor:
    """
    Gives the colour the gizmo has for an axis.

    Args:
        axis: 0, 1 or 2.

    Returns:
        The colour.

    """
    colour = preferences.get_preference(preference_id=f"tools.transform.gizmo_{AXES[axis]}_colour")
    return QtGui.QColor.fromRgbF(*colour[:3])
