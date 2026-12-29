"""
Turns the selected items so that one of their axes points at a target.
"""
from typing import Any

import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

AIM_AXIS = "internal.aim.aim_axis"
UP_AXIS = "internal.aim.up_axis"

# -- The two targets, by what the menu calls them. The second is a place to lean
# -- towards, and not a direction.
AIM = "Aim"
UP = "Up"


# ----------------------------------------------------------------------------------------------------------------------
class AimTool(skinned_alive.Tool):
    """
    Holds a target to aim at and another for the way up, set from the right-click
    menu. Without the second, up is the world's.
    """
    identifier = "aim"
    required_libraries = ["transforms", "skinning"]
    label = "Aim"
    expose_to_domains = ["transformation"]
    order = 120

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=AIM_AXIS,
            label="Aim Axis",
            default_value="+X",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=UP_AXIS,
            label="Aim Up Axis",
            default_value="+Y",
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no targets.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.aim.aim",
            callable_object=self.aim,
            label="Aim",
        )

        # -- Emitted when a target is set or forgotten
        self.targets_changed = signalling.Signal()

        # -- {AIM or UP: the TransformTarget}
        self._targets: dict[str, Any] = {}
        application.scene_changed.connect(self._on_scene_changed)

    # -- Targets
    # ------------------------------------------------------------------------------------------------------------------
    def set_target(self, which: str) -> None:
        """
        Stores what was selected last, which is not recorded.

        Args:
            which: AIM or UP.

        """
        target = skinned_alive.library("transforms").target_from_selection(selection=self.application().selection())
        if target is None:
            self._refuse(text="Select an item or some vertices to be the target")
            return
        self._targets[which] = target
        self.targets_changed.emit()
        self.send_message(
            text=f"{which} target set to {target.text()}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def clear_target(self, which: str) -> None:
        """
        Forgets a target.

        Args:
            which: AIM or UP.

        """
        self._targets.pop(which, None)
        self.targets_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def target(self, which: str) -> Any:
        """
        Gives a target.

        Args:
            which: AIM or UP.

        Returns:
            The TransformTarget, or None if there is none or it has been deleted.

        """
        target = self._targets.get(which)
        return target if target is not None and target.is_valid(scene=self.application().scene()) else None

    # -- Aiming
    # ------------------------------------------------------------------------------------------------------------------
    def aim(self, *args: Any) -> None:
        """
        Turns the selected items to the target. Their position and scale are kept,
        and what is below them turns with them.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        reason = self._refusal()
        if reason:
            self._refuse(text=reason)
            return

        target, up_target = self.target(which=AIM), self.target(which=UP)
        movable = transforms.movable(
            items=[
                item
                for item in transforms.selected_items(selection=self.application().selection())
                if item is not target.item()
            ],
        )
        if not movable.items:
            self._refuse(text=", ".join(movable.problems) or "Select what to aim at the target")
            return

        # -- Everything is read before anything turns, so a child aims from where it
        # -- was and not from where its parent swung it
        end = target.matrix()[:3, 3]
        up_end = up_target.matrix()[:3, 3] if up_target is not None else None
        wanted = {}
        for item in transforms.parents_first(items=movable.items):
            position, _, scale = skinned_alive.lib.transformation.decompose(
                matrix=item.trait("transform").world_matrix().raw(),
            )
            wanted[item] = skinned_alive.lib.transformation.compose(
                position=position,
                rotation=transforms.aim_rotation(
                    direction=end - position,
                    aim_axis=preferences.get_preference(preference_id=AIM_AXIS),
                    up_axis=preferences.get_preference(preference_id=UP_AXIS),
                    up=up_end - position if up_end is not None else None,
                ),
                scale=scale,
            )

        with skinned_alive.undo_chunk("Aim"):
            shapes = transforms.rest_shapes(scene=self.application().scene())
            for item, matrix in wanted.items():
                transforms.set_world_matrix(item=item, matrix=matrix)
            shapes.keep()

        notes = [*movable.problems, *movable.warnings]
        self.send_message(
            text=", ".join([f"Aimed {transforms.names_text(items=movable.items)} at {target.text()}", *notes]),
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
        container = library.tool_container(label="Aim", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "aim")
        button = library.ColourButton(
            label="Aim",
            colour=colour,
            icon_path=resources.icon("aim"),
            create_menu=self._create_menu,
        )
        button.setProperty("skinned_alive_tooltip", "aim")
        button.clicked.connect(self.aim)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.aim.aim",
        )
        container.add_widget(button, label="Aim")
        for preference_id, label, tool_tip in (
            (AIM_AXIS, "Aim Axis", "The axis which points at the target"),
            (UP_AXIS, "Aim Up Axis", "The axis which leans towards the up target, or up"),
        ):
            container.add_widget(
                library.choice_setting(
                    preference_id=preference_id,
                    label=label,
                    choices={
                        axis: axis
                        for axis in skinned_alive.library("transforms").AXES
                    },
                    colour=colour,
                    tool_tip=tool_tip,
                ),
                label=label,
            )

        def update_tool_tip() -> None:
            """
            Says what the targets are.

            """
            aim, up = self.target(which=AIM), self.target(which=UP)
            targets = (
                f"Aim target: {aim.text() if aim is not None else 'not set'}\n"
                f"Up target: {up.text() if up is not None else 'not set, so up is the way up of the world'}"
            )
            button.set_tool_tip(f"Turn the selected items to point at the target\n{targets}")
            button.setProperty("skinned_alive_status", targets)

        update_tool_tip()
        self.targets_changed.connect(update_tool_tip)
        container.destroyed.connect(lambda *args: self.targets_changed.disconnect(update_tool_tip))
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create_menu(self) -> library.ContextMenu:
        """
        Makes the menu which sets the targets.

        Returns:
            The menu.

        """
        found = skinned_alive.library("transforms").target_from_selection(selection=self.application().selection())
        menu = library.ContextMenu()
        for which in (AIM, UP):
            target = self.target(which=which)
            menu.add_item(
                label=f"Set {which} Target",
                callback=lambda which=which: self.set_target(which=which),
                disabled_reason="" if found is not None else "select an item or some vertices",
            )
            menu.add_item(
                label=f"Clear {which} Target ({target.text()})" if target is not None else f"Clear {which} Target",
                callback=lambda which=which: self.clear_target(which=which),
                disabled_reason="" if target is not None else "none is set",
            )
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    def _refusal(self) -> str:
        """
        Says why nothing can be aimed. A target which has gone is forgotten.

        Returns:
            The reason, or empty when it can be.

        """
        for which in list(self._targets):
            if self.target(which=which) is None:
                self.clear_target(which=which)
                return f"The {which.lower()} target has been deleted, so right-click Aim to set another"
        if self.target(which=AIM) is None:
            return "Right-click Aim to set a target"
        if skinned_alive.library("transforms").are_same_axis(
            preferences.get_preference(preference_id=AIM_AXIS),
            preferences.get_preference(preference_id=UP_AXIS),
        ):
            return "The aim axis and the up axis are the same, so change one of them"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Forgets the targets, which are in a scene which is gone.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._targets = {}
        self.targets_changed.emit()
