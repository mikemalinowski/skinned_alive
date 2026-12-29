"""
Gives both sides of something thick the same weights, so that they move together.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

DIRECTION = "internal.match_sides.direction"

AVERAGE, OUTER_TO_INNER, INNER_TO_OUTER = "average", "outer_to_inner", "inner_to_outer"
DIRECTIONS = {
    AVERAGE: "Average",
    OUTER_TO_INNER: "Outer To Inner",
    INNER_TO_OUTER: "Inner To Outer",
}


# ----------------------------------------------------------------------------------------------------------------------
class MatchSidesTool(skinned_alive.Tool):
    """
    Finds the two sides of the selected vertices, such as the outside of a sleeve and its
    lining, and gives what is opposite each other the same weights. The rim between them
    goes with the closest place.
    """
    identifier = "match_sides"
    required_libraries = ["skinning", "surface_sampling", "thickness"]
    label = "Match Sides"
    expose_to_domains = ["skinning"]
    order = 25

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=DIRECTION,
            label="Match Direction",
            default_value=AVERAGE,
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Offers its shortcut.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.match_sides.match",
            callable_object=self.match,
            label="Match Sides",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def match(self, *args: Any) -> None:
        """
        Matches the two sides of the selected vertices, on the active layer of their skins.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        thickness = skinned_alive.library("thickness")
        found = skinning.skins_in_selection(selection=self.application().selection())
        if not found:
            self._refuse(text="Select the skinned vertices on both sides")
            return

        # -- All of them are worked out before anything is written
        planned, problems = [], []
        for skin, vertices in found:
            try:
                sides = thickness.sides(
                    mesh=skin.item().trait("deformer").mesh(),
                    vertices=vertices,
                )
            except thickness.Error as error:
                problems.append(str(error))
                continue
            planned.append((skin, len(vertices), *self._plan(skin=skin, sides=sides)))
        if not planned:
            self._refuse(text=problems[0])
            return

        written, held_back, left = 0, 0, 0
        with skinned_alive.undo_chunk("Match sides"):
            for skin, _, vertices, bones, rows, left_alone in planned:
                written += len(vertices)
                left += left_alone
                held_back += len(
                    skinning.write_rows(
                        skin=skin,
                        vertices=vertices,
                        bones=bones,
                        rows=rows,
                    ),
                )

        warnings = []
        if left:
            warnings.append(f"{left:,} left alone with nothing opposite")
        if problems:
            warnings.append(f"{len(problems)} {'mesh was' if len(problems) == 1 else 'meshes were'} left out")
        self.send_message(
            **skinning.edit_message(
                text=f"Matched the sides of {written:,} {'vertex' if written == 1 else 'vertices'}",
                held_back=held_back,
                warnings=warnings,
            ),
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
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Sides", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "match_sides")
        button = library.ColourButton(
            label="Match Sides",
            colour=colour,
            icon_path=resources.icon("match_sides"),
            tool_tip=(
                "Give both sides of something thick the same weights. Select the\n"
                "vertices of both sides"
            ),
        )
        button.setProperty("skinned_alive_tooltip", "match_sides")
        button.clicked.connect(self.match)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.match_sides.match",
        )
        container.add_widget(button, label="Match Sides")
        container.add_widget(
            library.choice_setting(
                preference_id=DIRECTION,
                label="Match Direction",
                choices=DIRECTIONS,
                colour=colour,
                icon_paths={
                    direction: resources.icon(f"sides_{direction}")
                    for direction in DIRECTIONS
                },
                tool_tip="Whether to average the two sides, or to copy one onto the other",
                help_page="match_sides_direction",
            ),
            label="Match Direction",
        )
        container.add_widget(
            skinned_alive.library("thickness").depth_setting(
                application=self.application(),
                colour=colour,
            ),
            label="Thickness Depth",
        )
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _plan(self, skin: Any, sides: Any) -> tuple[np.ndarray, list, np.ndarray, int]:
        """
        Works out the weights which make the sides of a mesh match. One side leads, and
        everything else takes what is at its place on that one, so that they are the same
        even when the sides have different polygons.

        Args:
            skin: The skin trait.
            sides: The Sides.

        Returns:
            The vertices to write, the bones, a row for each of the vertices, and how many
            selected vertices are left alone.

        """
        thickness = skinned_alive.library("thickness")
        direction = preferences.get_preference(preference_id=DIRECTION)
        bones, rows = skinned_alive.library("skinning").resolved_rows(
            skin=skin,
            vertices=np.arange(len(sides.positions)),
        )

        # -- Only the bones which are used, as a table of every bone may be very large
        is_used = rows.any(axis=0)
        rows = rows[:, is_used].astype(np.float64)
        bones = [
            bone
            for bone, used in zip(bones, is_used)
            if used
        ]

        lead = sides.inner if direction == INNER_TO_OUTER else sides.outer
        vertices = np.zeros(0, dtype=np.int64)
        if direction == AVERAGE:
            rows[lead.vertices] = thickness.averaged_rows(side=lead, rows=rows)
            vertices = lead.vertices[lead.has_opposite]
        follow = sides.following(lead=lead)
        vertices = np.concatenate([vertices, follow.vertices])
        result, has_weight = skinned_alive.library("surface_sampling").normalised(
            rows=np.vstack([rows[vertices[:len(vertices) - len(follow.vertices)]], follow.samples.blended(rows=rows)]),
        )

        # -- The leading side is as it should be when it is what is copied
        selected = np.union1d(np.union1d(sides.outer.vertices, sides.inner.vertices), sides.others)
        reached = np.union1d(vertices, lead.vertices[lead.has_opposite])
        return vertices[has_weight], bones, result[has_weight], len(np.setdiff1d(selected, reached))

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)
