"""
Copies a bone, or a bone and everything below it, with new names and mirrored if asked.
This is the quick way to build a right arm from a left one.
"""
import functools
from typing import Any

from Qt import QtWidgets

import skinned_alive
from skinned_alive import constants, preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme
from .dialog import DuplicateBonesDialog
from .naming import new_names, renamed

MIRROR = "internal.duplicate_bones.mirror"
PLANE = "internal.duplicate_bones.plane"
STYLE = "internal.duplicate_bones.style"


# ----------------------------------------------------------------------------------------------------------------------
class DuplicateBonesTool(skinned_alive.Tool):
    """
    Copies the active bone at rest. The copies have no weight, so no mesh changes.
    """
    identifier = "duplicate_bones"
    required_libraries = ["transforms", "skinning"]
    label = "Duplicate Bones"
    expose_to_domains = ["creation"]
    order = 40

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=MIRROR,
            label="Mirror On Duplicate",
            default_value=True,
            ui_type="bool",
        ),
        skinned_alive.preferences.Preference(
            preference_id=PLANE,
            label="Duplicate Mirror Plane",
            default_value="YZ",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=STYLE,
            label="Duplicate Mirror Style",
            default_value="behaviour",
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
        for name, label, whole_chain in (
            ("bone", "Duplicate Bone", False),
            ("chain", "Duplicate Chain", True),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=f"tool.duplicate_bones.{name}",
                callable_object=functools.partial(self.duplicate_with_prompt, whole_chain=whole_chain),
                label=label,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def duplicate_with_prompt(self, whole_chain: bool) -> None:
        """
        Asks how to rename the copies, and then copies.

        Args:
            whole_chain: Whether to copy what is below the active bone too.

        """
        transforms = skinned_alive.library("transforms")
        sources = self.sources(whole_chain=whole_chain)
        if not sources:
            self._refuse(text="Select the bone to duplicate")
            return

        scene = self.application().scene()
        search, replacement = self.offered_names(source=sources[0])
        dialog = DuplicateBonesDialog(
            names=[
                source.name()
                for source in sources
            ],
            search=search,
            replacement=replacement,
            problem_of_name=lambda name: transforms.name_problem(scene=scene, name=name),
        )
        if dialog.exec():
            self.duplicate(
                sources=sources,
                search=dialog.search.text(),
                replacement=dialog.replacement(),
            )
        dialog.deleteLater()

    # ------------------------------------------------------------------------------------------------------------------
    def sources(self, whole_chain: bool) -> list:
        """
        Gives the bones to copy.

        Args:
            whole_chain: Whether to include the bones below the active one. One which
                is below something else, such as a guide, is not part of the chain, and
                neither is anything under it.

        Returns:
            The bones, with parents first. Empty when the active item is not a bone.

        """
        items = skinned_alive.library("transforms").selected_items(selection=self.application().selection())
        if not items or not items[-1].has_trait("bone"):
            return []

        found = []
        pending = [items[-1]]
        while pending:
            bone = pending.pop(0)
            found.append(bone)
            if whole_chain:
                pending.extend(
                    child
                    for child in bone.children()
                    if child.has_trait("bone")
                )
        return found

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def offered_names(source: Any) -> tuple[str, str]:
        """
        Gives the search and the replacement to start with.

        Args:
            source: The first bone being copied.

        Returns:
            From one side to the other when mirroring a bone whose name has one, and
            otherwise what adds to the end of a name.

        """
        transforms = skinned_alive.library("transforms")
        pair = transforms.side_pair(name=source.name())
        if pair is None or not preferences.get_preference(preference_id=MIRROR):
            return "$", "_copy"
        side, other = pair
        return transforms.side_pattern(side=side), other

    # ------------------------------------------------------------------------------------------------------------------
    def duplicate(self, sources: list, search: str, replacement: str) -> list:
        """
        Copies bones, in one step. Each goes below the copy of its parent, or else
        below what the name of its parent becomes, or else below its parent.

        Args:
            sources: The bones, with parents first.
            search: The regular expression to look for in their names.
            replacement: What to replace each match with.

        Returns:
            The copies, which are empty if it was refused.

        """
        transforms = skinned_alive.library("transforms")
        scene = self.application().scene()
        names, problem = new_names(
            names=[
                source.name()
                for source in sources
            ],
            search=search,
            replacement=replacement,
            problem_of_name=lambda name: transforms.name_problem(scene=scene, name=name),
        )
        if problem:
            self._refuse(text=problem)
            return []

        is_mirrored = preferences.get_preference(preference_id=MIRROR)
        by_name = {
            item.name(): item
            for item in scene.items_with_traits("transform")
            if item.name() and not item.trait("hierarchical").are_children_locked()
        }
        copies = {}
        with skinned_alive.undo_chunk("Duplicate bones"):
            for source, name in zip(sources, names):
                parent = source.parent()
                if parent in copies:
                    parent = copies[parent]
                elif parent is not None and parent.name():
                    other_name = renamed(name=parent.name(), search=search, replacement=replacement)
                    parent = by_name.get(other_name, parent)

                matrix = source.trait("transform").base_world_matrix().raw()
                if is_mirrored:
                    matrix = transforms.mirrored(
                        matrix=matrix,
                        plane=preferences.get_preference(preference_id=PLANE),
                        style=preferences.get_preference(preference_id=STYLE),
                    )
                copies[source] = self._copy(
                    source=source,
                    name=name,
                    parent=parent,
                    matrix=matrix,
                )

            # -- The first copy is the active one, which is the last selected
            self.application().selection().select_items(items=list(copies.values())[::-1])

        done = "Mirrored" if is_mirrored else "Copied"
        self.send_message(
            text=f"{done} {transforms.names_text(items=sources)} as {transforms.names_text(items=[*copies.values()])}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )
        return list(copies.values())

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
        container = library.tool_container(label="Duplicate", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "duplicate_bones")
        for label, icon, tool_tip, whole_chain in (
            ("Duplicate Bone", "bone_duplicate", "Copy the active bone alone", False),
            ("Duplicate Chain", "chain_duplicate", "Copy the active bone and every bone below it", True),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(
                lambda *args, whole_chain=whole_chain: self.duplicate_with_prompt(whole_chain=whole_chain),
            )
            button.follow_shortcut(
                shortcuts=self.application().shortcuts,
                identifier=f"tool.duplicate_bones.{'chain' if whole_chain else 'bone'}",
            )
            container.add_widget(button, label=label)

        container.add_widget(
            library.switch_setting(
                preference_id=MIRROR,
                label="Mirror On Duplicate",
                colour=colour,
                icon_path=resources.icon("mirror_across"),
                tool_tip="Put the copies on the other side",
            ),
            label="Mirror On Duplicate",
        )
        container.add_widget(
            library.choice_setting(
                preference_id=PLANE,
                label="Duplicate Mirror Plane",
                choices=dict(zip(transforms.PLANES, transforms.PLANES)),
                colour=colour,
                tool_tip="The plane to mirror across",
            ),
            label="Duplicate Mirror Plane",
        )
        container.add_widget(
            library.choice_setting(
                preference_id=STYLE,
                label="Duplicate Mirror Style",
                choices=transforms.STYLES,
                colour=colour,
                icon_paths={
                    style: resources.icon(f"mirror_{style}")
                    for style in transforms.STYLES
                },
                tool_tip="Behaviour lets the same rotation pose both sides. Orientation keeps\n"
                         "the axes pointing the same way in the world",
                help_page="mirror_style",
            ),
            label="Duplicate Mirror Style",
        )
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _copy(self, source: Any, name: str, parent: Any, matrix: Any) -> Any:
        """
        Adds one copy, with the visibility and the locks of its source.

        Args:
            source: The bone.
            name: The name of the copy.
            parent: What it goes below, or None.
            matrix: Where it is in the world at rest.

        Returns:
            The copy.

        """
        copy = self.application().scene().add_item("bone")
        copy.set_name(name=name)
        if parent is not None:
            copy.set_parent(
                parent=parent,
                retain_worldspace_transform=False,
            )

        # -- First, as the matrix is stored as a rotation in this order
        copy.trait("transform").parameter("rotation_order").set(
            source.trait("transform").parameter("rotation_order").get(),
        )
        skinned_alive.library("transforms").set_rest_matrix(item=copy, matrix=matrix)

        copy.trait(constants.DEFAULT_TRAIT).set_visibility(
            visible=source.trait(constants.DEFAULT_TRAIT).visibility(),
        )
        for item in self.application().scene().all_with_trait("skin"):
            if item.trait("skin").is_bone_locked(bone=source):
                item.trait("skin").set_bone_locked(bone=copy, locked=True)
        return copy

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)
