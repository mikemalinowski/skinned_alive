"""
Gives the selected items the position, rotation or scale of a target, or any mix of
them.
"""
from typing import Any

import numpy as np
import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

TRANSLATE = "internal.match.translate"
ROTATE = "internal.match.rotate"
SCALE = "internal.match.scale"


# ----------------------------------------------------------------------------------------------------------------------
class MatchTool(skinned_alive.Tool):
    """
    Holds a target, set from the right-click menu, and moves the selected items to it.
    """
    identifier = "match"
    required_libraries = ["transforms", "skinning"]
    label = "Match"
    expose_to_domains = ["transformation"]
    order = 110

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=TRANSLATE,
            label="Match Translate",
            default_value=True,
            ui_type="bool",
        ),
        skinned_alive.preferences.Preference(
            preference_id=ROTATE,
            label="Match Rotate",
            default_value=True,
            ui_type="bool",
        ),
        skinned_alive.preferences.Preference(
            preference_id=SCALE,
            label="Match Scale",
            default_value=False,
            ui_type="bool",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no target.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.match.match",
            callable_object=self.match,
            label="Match",
        )

        # -- Emitted when the target is set or forgotten
        self.target_changed = signalling.Signal()
        self._target: Any = None
        application.scene_changed.connect(self.clear_target)

    # -- Target
    # ------------------------------------------------------------------------------------------------------------------
    def set_target(self) -> None:
        """
        Stores what was selected last, which is not recorded.

        """
        target = skinned_alive.library("transforms").target_from_selection(selection=self.application().selection())
        if target is None:
            self._refuse(text="Select an item or some vertices to match")
            return
        self._target = target
        self.target_changed.emit()
        self.send_message(
            text=f"Match target set to {target.text()}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def clear_target(self, *args: Any) -> None:
        """
        Forgets the target.

        Args:
            *args: Whatever a signal passes, which is not used.

        """
        self._target = None
        self.target_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def target(self) -> Any:
        """
        Gives the target.

        Returns:
            The TransformTarget, or None if there is none or it has been deleted.

        """
        if self._target is None or not self._target.is_valid(scene=self.application().scene()):
            return None
        return self._target

    # -- Matching
    # ------------------------------------------------------------------------------------------------------------------
    def match(self, *args: Any) -> None:
        """
        Moves the selected items to the target. What is below them moves with them.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        target = self.target()
        reason = self._refusal(target=target)
        if reason:
            self._refuse(text=reason)
            return

        translate, rotate, scale = self._parts(target=target)
        movable = transforms.movable(
            items=[
                item
                for item in transforms.selected_items(selection=self.application().selection())
                if item is not target.item()
            ],
        )
        if not movable.items:
            self._refuse(text=", ".join(movable.problems) or "Select what to match to the target")
            return

        # -- Everything is read before anything moves
        decompose = skinned_alive.lib.transformation.decompose
        wanted = decompose(matrix=target.matrix())
        starts = {
            item: decompose(matrix=item.trait("transform").world_matrix().raw())
            for item in transforms.parents_first(items=movable.items)
        }
        with skinned_alive.undo_chunk("Match"):
            shapes = transforms.rest_shapes(scene=self.application().scene())
            for item, (position, rotation, size) in starts.items():
                transforms.set_world_matrix(
                    item=item,
                    matrix=skinned_alive.lib.transformation.compose(
                        position=wanted[0] if translate else position,
                        rotation=wanted[1] if rotate else rotation,
                        scale=wanted[2] if scale else size,
                    ),
                )
            shapes.keep()

        notes = [*movable.problems, *movable.warnings]
        self.send_message(
            text=", ".join([f"Matched {transforms.names_text(items=movable.items)} to {target.text()}", *notes]),
            kind=skinned_alive.MessageKind.PARTIAL if notes else skinned_alive.MessageKind.SUCCESS,
        )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Match", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "match")
        button = library.ColourButton(
            label="Match",
            colour=colour,
            icon_path=resources.icon("match"),
            create_menu=self._create_menu,
        )
        button.setProperty("skinned_alive_tooltip", "match")
        button.clicked.connect(self.match)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.match.match",
        )
        container.add_widget(button, label="Match")
        for preference_id, label, icon in (
            (TRANSLATE, "Match Translate", "match_translate"),
            (ROTATE, "Match Rotate", "match_rotate"),
            (SCALE, "Match Scale", "match_scale"),
        ):
            container.add_widget(
                library.switch_setting(
                    preference_id=preference_id,
                    label=label,
                    colour=colour,
                    icon_path=resources.icon(icon),
                    tool_tip="Whether Match changes this",
                ),
                label=label,
            )

        def update_tool_tip() -> None:
            """
            Says what the target is.

            """
            target = self.target()
            status = f"Target: {target.text() if target is not None else 'not set'}"
            button.set_tool_tip(f"Move the selected items to the target\n{status}")
            button.setProperty("skinned_alive_status", status)

        update_tool_tip()
        self.target_changed.connect(update_tool_tip)
        container.destroyed.connect(lambda *args: self.target_changed.disconnect(update_tool_tip))
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create_menu(self) -> library.ContextMenu:
        """
        Makes the menu which sets the target.

        Returns:
            The menu.

        """
        found = skinned_alive.library("transforms").target_from_selection(selection=self.application().selection())
        target = self.target()
        menu = library.ContextMenu()
        menu.add_item(
            label="Set Target",
            callback=self.set_target,
            disabled_reason="" if found is not None else "select an item or some vertices",
        )
        menu.add_item(
            label=f"Clear Target ({target.text()})" if target is not None else "Clear Target",
            callback=self.clear_target,
            disabled_reason="" if target is not None else "none is set",
        )
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _parts(target: Any) -> tuple[bool, bool, bool]:
        """
        Says what to take from the target. Vertices only have a position.

        Args:
            target: The TransformTarget.

        Returns:
            Whether to take the position, the rotation and the scale.

        """
        has_axes = target.item() is not None
        return (
            preferences.get_preference(preference_id=TRANSLATE),
            has_axes and preferences.get_preference(preference_id=ROTATE),
            has_axes and preferences.get_preference(preference_id=SCALE),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _refusal(self, target: Any) -> str:
        """
        Says why nothing can be matched. A target which has gone is forgotten.

        Args:
            target: The TransformTarget, or None.

        Returns:
            The reason, or empty when it can be.

        """
        if target is None:
            if self._target is None:
                return "Right-click Match to set a target"
            self.clear_target()
            return "The match target has been deleted, so right-click Match to set another"
        if not any(
            preferences.get_preference(preference_id=preference_id)
            for preference_id in (TRANSLATE, ROTATE, SCALE)
        ):
            return "Turn on translate, rotate or scale to match"
        if not any(self._parts(target=target)):
            return "The target is vertices, which only have a position, so turn on translate"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)
