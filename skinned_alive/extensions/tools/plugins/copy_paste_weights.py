"""
Copies the weights of one vertex, or the average of several, onto other vertices.
"""
import weakref
from typing import Any

import numpy as np
import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- How many of the copied bones the messages and tool tips name
NAMED_BONES = 4


# ----------------------------------------------------------------------------------------------------------------------
class CopyPasteWeightsTool(skinned_alive.Tool):
    """
    Copies weights by bone, so they can be pasted onto any mesh. The copy is kept
    until the next one, or until another scene is opened.
    """
    identifier = "copy_paste_weights"
    required_libraries = ["skinning"]
    label = "Copy Paste Weights"
    expose_to_domains = ["skinning"]
    order = 10

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with nothing copied.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        for identifier, function, label in (
            ("tool.copy_paste_weights.copy", self.copy, "Copy Weights"),
            ("tool.copy_paste_weights.paste", self.paste, "Paste Weights"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=identifier,
                callable_object=function,
                label=label,
            )

        # -- Emitted when something is copied or forgotten
        self.copied_changed = signalling.Signal()

        # -- {bone: weight}, adding up to one. Every bone is kept, as the influence
        # -- limit is only for what is pasted.
        self._copied = weakref.WeakKeyDictionary()
        application.scene_changed.connect(self._forget)

    # -- Operations
    # ------------------------------------------------------------------------------------------------------------------
    def copy(self, *args: Any) -> None:
        """
        Copies the average weights of the selected vertices, with every layer
        combined. This changes nothing in the scene.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        totals = {}
        count = 0
        for skin, vertices in skinning.skins_in_selection(selection=self.application().selection()):
            bones, rows = skinning.resolved_rows(skin=skin, vertices=vertices)
            count += len(vertices)
            for bone, total in zip(bones, rows.sum(axis=0, dtype=np.float64)):
                if total > 0.0:
                    totals[bone] = totals.get(bone, 0.0) + float(total)

        if not totals:
            self.send_message(
                text="The selected vertices have no weights to copy" if count else "Select a skinned vertex to copy",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        whole = sum(totals.values())
        self._copied = weakref.WeakKeyDictionary(
            {
                bone: total / whole
                for bone, total in totals.items()
            },
        )
        self.copied_changed.emit()
        source = "1 vertex" if count == 1 else f"the average of {count:,} vertices"
        self.send_message(
            text=f"Copied {source}: {self.copied_text()}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def paste(self, *args: Any) -> None:
        """
        Gives every selected vertex the copied weights, on the active layer of
        its skins.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        scene = self.application().scene()
        copied = {
            bone: weight
            for bone, weight in self._copied.items()
            if scene.find_item(bone.guid()) is bone
        }
        found = skinning.skins_in_selection(selection=self.application().selection())
        if not copied or not found:
            self.send_message(
                text="Select the skinned vertices to paste onto" if copied else "No weights have been copied",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        count, held_back = 0, 0
        row = np.array(list(copied.values()))
        with skinned_alive.undo_chunk("Paste weights"):
            for skin, vertices in found:
                count += len(vertices)
                held_back += len(
                    skinning.write_rows(
                        skin=skin,
                        vertices=vertices,
                        bones=list(copied),
                        rows=np.tile(row / row.sum(), (len(vertices), 1)),
                    ),
                )

        self.send_message(
            **skinning.edit_message(
                text=f"Pasted onto {count:,} {'vertex' if count == 1 else 'vertices'}",
                held_back=held_back,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def copied(self) -> dict:
        """
        Gives what was copied.

        Returns:
            {bone: weight}, with the strongest first. It is empty when nothing is.

        """
        return dict(sorted(self._copied.items(), key=lambda entry: -entry[1]))

    # ------------------------------------------------------------------------------------------------------------------
    def copied_text(self) -> str:
        """
        Describes what was copied by its strongest bones.

        Returns:
            Such as "upperarm_l 0.62, clavicle_l 0.38", or empty when there is
            nothing.

        """
        copied = self.copied()
        text = ", ".join(
            f"{bone.name() or 'an unnamed bone'} {weight:.2f}"
            for bone, weight in list(copied.items())[:NAMED_BONES]
        )
        others = len(copied) - NAMED_BONES
        return f"{text} and {others} more" if others > 0 else text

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
        container = library.tool_container(label="Copy", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "copy_paste_weights")
        tool_tips = {}
        for label, tool_tip, icon, operation, shortcut_identifier in (
            (
                "Copy Weights",
                "Take the weights of the selected vertices, or their average",
                "copy",
                self.copy,
                "tool.copy_paste_weights.copy",
            ),
            (
                "Paste Weights",
                "Give every selected vertex the copied weights",
                "paste",
                self.paste,
                "tool.copy_paste_weights.paste",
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
            tool_tips[button] = tool_tip

        def update_tool_tips() -> None:
            """
            Adds what is copied to the tool tips.

            """
            copied = self.copied_text() or "nothing"
            for button, tool_tip in tool_tips.items():
                button.set_tool_tip(f"{tool_tip}\nCopied: {copied}")
                button.setProperty("skinned_alive_status", f"Copied: {copied}")

        update_tool_tips()
        self.copied_changed.connect(update_tool_tips)
        container.destroyed.connect(lambda *args: self.copied_changed.disconnect(update_tool_tips))
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _forget(self, *args: Any) -> None:
        """
        Drops what was copied, as its bones are in a scene which is gone.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._copied = weakref.WeakKeyDictionary()
        self.copied_changed.emit()
