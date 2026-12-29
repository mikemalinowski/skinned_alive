"""
Bone draw styles, and the factory which finds them.

BoneDraw decides what there is to draw: where the bone and its children are,
whether it is selected, and the colour and opacity the user has asked for. A
style decides what that looks like, and is free to use the colour and opacity
however it wants to.

To add a style, put a file in the draw_styles folder, or in a folder listed in
the plugin environment variable, with a class based on BoneDrawStyle. Always
import BoneDrawStyle by its full path, like this:

    from skinned_alive.extensions.drawables.plugins.bone_draw.draw_style import BoneDrawStyle


    class FaintBall(BoneDrawStyle):
        identifier = "faint_ball"
        label = "Faint Ball"

        def build(self):
            self.ball = shapes.build_screen_size_ball(diameter=10.0)
            return [self.ball]

        def update(self, state):
            # -- Never more than half opaque, but still faded by the user
            self.ball.material.color = "#ff8800"
            self.ball.material.opacity = 0.5 * state.opacity
            self.ball.local.position = state.position
"""
import dataclasses
import logging
import os
from typing import Any

import factories
import numpy as np

from skinned_alive import constants
from skinned_alive import preferences
from skinned_alive.extensions.libraries.base import disable_unsupported
from skinned_alive.lib import Matrix4

log = logging.getLogger(__name__)

# -- The style used when the one the preference asks for can not be
FALLBACK_DRAW_STYLE = "ball_and_line"

# -- The styles which were asked for and not found, so that each is only logged
# -- once rather than for every bone
_logged_missing_identifiers: set[str] = set()


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class BoneDrawState:
    """
    What BoneDraw gives a style to draw a bone with.

    Attributes:
        world_matrix: The world matrix of the bone.
        child_positions: The world position of each child bone which is drawn,
            with one row for each. The shapes between a bone and its children
            belong to the bone, so a click on one selects it.
        colour: The colour the user has asked for, which is the selected colour
            while the bone is selected.
        opacity: The opacity the user has asked for, from 0.0 to 1.0. A style
            with an opacity of its own should multiply it by this, so that the
            user can still fade the bones.
        is_selected: Whether the bone is selected, for a style which shows that
            in its own way.
    """
    world_matrix: Matrix4
    child_positions: np.ndarray
    colour: Any
    opacity: float
    is_selected: bool

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def position(self) -> np.ndarray:
        """
        Gives where the bone is.

        Returns:
            Its world position.

        """
        return self.world_matrix.translation.raw()


# ----------------------------------------------------------------------------------------------------------------------
class BoneDrawStyle:
    """
    One way to draw a bone. There is an instance for every bone in every
    viewport. See the top of this module for how to write one.
    """
    identifier = ""

    # -- What the user sees when choosing a style, and the path of its icon
    label = ""
    icon: str | None = None

    # -- Where this comes in the choices, lowest first
    order = 100

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries: list[str] = []

    # -- The preferences this style reads, as a list of Preference. Bones are
    # -- updated whenever any preference changes, so just read them in update.
    preferences: list = []

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates and returns the pygfx world objects for the bone. Give each a
        render_order, usually skinned_alive.viewport.layers.XRAY, and a material
        with pick_write=True if a click on it should select the bone.

        Returns:
            The pygfx world objects.

        """
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    def update(self, state: BoneDrawState) -> None:
        """
        Brings the world objects up to date. The colour and opacity in the state
        do nothing unless they are used here. This is not called while bones
        are switched off.

        Args:
            state: What to draw, in world space.

        """
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Releases anything which is not cleaned up for you. The world objects
        are already handled.

        """


# ----------------------------------------------------------------------------------------------------------------------
class BoneDrawStyleFactory(factories.Factory):
    """
    Finds the bone draw styles, from the draw_styles folder and from the plugin
    paths in the environment.
    """

    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Creates the factory, looking for BoneDrawStyle classes keyed by their
        identifier.

        """
        super().__init__(
            abstract=BoneDrawStyle,
            plugin_identifier="identifier",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "draw_styles",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls) -> "BoneDrawStyleFactory":
        """
        Returns the one shared factory, creating it the first time and
        declaring the preferences of its plugins.

        Returns:
            The shared BoneDrawStyleFactory.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
def bone_draw_style_factory() -> BoneDrawStyleFactory:
    """
    Gives the shared factory of bone draw styles.

    Returns:
        The shared BoneDrawStyleFactory.

    """
    return BoneDrawStyleFactory.as_singular()


# ----------------------------------------------------------------------------------------------------------------------
def available_draw_styles() -> list[type[BoneDrawStyle]]:
    """
    Gives every style which can be used, leaving out those which are disabled.

    Returns:
        The style classes, sorted by their order.

    """
    return sorted(
        bone_draw_style_factory().plugins(),
        key=lambda draw_style: (draw_style.order, draw_style.identifier),
    )


# ----------------------------------------------------------------------------------------------------------------------
def draw_style_for_identifier(identifier: str) -> type[BoneDrawStyle]:
    """
    Finds a style by its identifier, falling back to the default when there is
    no such style, such as when the plugin it came from has been removed.

    Args:
        identifier: The identifier of the style.

    Returns:
        The style class.

    """
    draw_styles = {
        draw_style.identifier: draw_style
        for draw_style in bone_draw_style_factory().plugins()
    }
    if identifier in draw_styles:
        return draw_styles[identifier]

    if identifier not in _logged_missing_identifiers:
        _logged_missing_identifiers.add(identifier)
        log.warning(f"There is no bone draw style called {identifier!r}, so {FALLBACK_DRAW_STYLE!r} is used")
    return draw_styles[FALLBACK_DRAW_STYLE]
