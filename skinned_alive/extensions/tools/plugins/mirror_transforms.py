"""
Mirrors the selected items onto the same things on the other side, found by name, or
onto themselves.
"""
from typing import Any

from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

SPACE = "internal.mirror_transforms.space"
STYLE = "internal.mirror_transforms.style"
PLANE = "internal.mirror_transforms.plane"

# -- Global mirrors across the middle of the world, and Local relative to the parent,
# -- for limbs whose parents are already mirrored
SPACES = {
    "global": "Global",
    "local": "Local",
}


# ----------------------------------------------------------------------------------------------------------------------
class MirrorTransformsTool(skinned_alive.Tool):
    """
    Mirrors a pose, or how something is built, depending on the active layer.
    """
    identifier = "mirror_transforms"
    required_libraries = ["transforms", "skinning"]
    label = "Mirror Transforms"
    expose_to_domains = ["transformation"]
    order = 130

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=SPACE,
            label="Mirror Space",
            default_value="global",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=STYLE,
            label="Mirror Style",
            default_value="behaviour",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=PLANE,
            label="Mirror Plane",
            default_value="YZ",
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Registers what the user can choose keys for.

        Args:
            application: The App.

        """
        super().__init__(application)
        # -- With no keys until the user chooses some
        for identifier, function, label in (
            ("tool.mirror_transforms.across", self.mirror_across, "Mirror Across"),
            ("tool.mirror_transforms.self", self.mirror_self, "Mirror Self"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=identifier,
                callable_object=function,
                label=label,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def mirror_across(self, *args: Any) -> None:
        """
        Mirrors each selected item onto its counterpart. Where both are selected
        neither is changed, as which should win would be a guess.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        selected = transforms.selected_items(selection=self.application().selection())
        sources, alone, both = {}, [], []
        for item in selected:
            counterpart = transforms.counterpart(item=item)
            if counterpart is None:
                alone.append(item)
            elif counterpart in selected:
                both.append(item)
            else:
                sources[counterpart] = item

        problems = []
        if alone:
            problems.append(f"nothing matches {transforms.names_text(items=alone)} on the other side")
        if both:
            problems.append(f"{transforms.names_text(items=both)} left alone, as both sides are selected")
        self._mirror(sources=sources, problems=problems)

    # ------------------------------------------------------------------------------------------------------------------
    def mirror_self(self, *args: Any) -> None:
        """
        Moves each selected item to its own mirror image.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        selected = skinned_alive.library("transforms").selected_items(selection=self.application().selection())
        self._mirror(
            sources={
                item: item
                for item in selected
            },
            problems=[],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        transforms = skinned_alive.library("transforms")
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Mirror", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "mirror_transforms")
        for label, icon, tool_tip, operation, shortcut_identifier in (
            (
                "Mirror Across",
                "mirror_across",
                "Mirror the selected items onto the other side, found by name",
                self.mirror_across,
                "tool.mirror_transforms.across",
            ),
            (
                "Mirror Self",
                "mirror_self",
                "Move the selected items to their own mirror image",
                self.mirror_self,
                "tool.mirror_transforms.self",
            ),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(operation)
            button.follow_shortcut(
                shortcuts=self.application().shortcuts,
                identifier=shortcut_identifier,
            )
            container.add_widget(button, label=label)

        for preference_id, label, choices, icons, tool_tip, page in (
            (
                SPACE,
                "Mirror Space",
                SPACES,
                "space",
                "Global mirrors across the middle of the world. Local mirrors relative\n"
                "to the parent, for limbs whose parents are already mirrored",
                "mirror_transforms_space",
            ),
            (
                STYLE,
                "Mirror Style",
                transforms.STYLES,
                "mirror",
                "Behaviour lets the same rotation pose both sides. Orientation keeps\n"
                "the axes pointing the same way in the world",
                "mirror_style",
            ),
            (
                PLANE,
                "Mirror Plane",
                dict(zip(transforms.PLANES, transforms.PLANES)),
                "",
                "The plane to mirror across",
                "",
            ),
        ):
            container.add_widget(
                library.choice_setting(
                    preference_id=preference_id,
                    label=label,
                    choices=choices,
                    colour=colour,
                    icon_paths={
                        choice: resources.icon(f"{icons}_{choice}")
                        for choice in choices
                        if icons
                    },
                    tool_tip=tool_tip,
                    help_page=page,
                ),
                label=label,
            )
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _mirror(self, sources: dict, problems: list[str]) -> None:
        """
        Gives each item the mirror image of another, or of itself.

        Args:
            sources: {the item to change: the item to mirror}.
            problems: What has been left out so far.

        """
        transforms = skinned_alive.library("transforms")
        movable = transforms.movable(items=sources)
        problems = [*problems, *movable.problems]
        if not movable.items:
            self.send_message(
                text=", ".join(problems) or "Select what to mirror",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        # -- Every source is read before anything moves
        is_local = preferences.get_preference(preference_id=SPACE) == "local"
        wanted = {}
        for item in transforms.parents_first(items=movable.items):
            source = sources[item].trait("transform")
            wanted[item] = transforms.mirrored(
                matrix=(source.local_matrix() if is_local else source.world_matrix()).raw(),
                plane=preferences.get_preference(preference_id=PLANE),
                style=preferences.get_preference(preference_id=STYLE),
                is_local=is_local,
            )

        with skinned_alive.undo_chunk("Mirror transforms"):
            shapes = transforms.rest_shapes(scene=self.application().scene())
            for item, matrix in wanted.items():
                transforms.set_world_matrix(
                    item=item,
                    matrix=transforms.parent_world_matrix(item=item) @ matrix if is_local else matrix,
                )
            shapes.keep()

        notes = [*problems, *movable.warnings]
        self.send_message(
            text=", ".join([f"Mirrored {transforms.names_text(items=movable.items)}", *notes]),
            kind=skinned_alive.MessageKind.PARTIAL if notes else skinned_alive.MessageKind.SUCCESS,
        )
