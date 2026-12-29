"""
The list of clips. A function which draws one is added to it with the scene decorator:

    @scene(page="tube_skin", seconds=6.0, domain="skinning")
    def tube_skin(canvas: Canvas, time: float) -> None:
        ...

It draws the whole picture for a time in seconds, and must not remember anything between
pictures.
"""
from collections.abc import Callable
from typing import NamedTuple


# ----------------------------------------------------------------------------------------------------------------------
class Scene(NamedTuple):
    """
    One clip.
    """

    # -- Draws the picture for a time
    draw: Callable

    # -- How long it is, and the domain whose colour it uses
    seconds: float
    domain: str

    # -- How long it fades back to its first picture for at the end, which is 0 for one
    # -- which already ends as it begins
    fade: float


# -- {the name of the help page: its clip}
SCENES: dict[str, Scene] = {}


# ----------------------------------------------------------------------------------------------------------------------
def scene(page: str, seconds: float, domain: str, fade: float = 0.4) -> Callable:
    """
    Adds a clip to the list.

    Args:
        page: The name of the help page it is for.
        seconds: How long it is.
        domain: The domain whose colour it uses.
        fade: How long it fades back to its first picture for at the end.

    Returns:
        The decorator.

    """
    def add(draw: Callable) -> Callable:
        """
        Adds the function.

        Args:
            draw: Draws the picture for a time.

        Returns:
            The same function.

        """
        SCENES[page] = Scene(draw=draw, seconds=seconds, domain=domain, fade=fade)
        return draw
    return add
