"""
The clips about working along with other applications.
"""
import numpy as np

from skinned_alive.extensions.tools.plugins.live_stream.tool import CONNECTED_COLOUR, WAITING_COLOUR
from skinned_alive.ui.widgets.supporting import theme

from canvas import GREY, WHITE, Canvas, mix, rgb
from scenes import scene
from shapes import ease, pulse

# -- How long the bones of the leg are
LENGTHS = (52.0, 48.0, 20.0)

# -- The middle of the top of the window of each application
LEFT, RIGHT = np.array([96.0, 44.0]), np.array([320.0, 44.0])


# ----------------------------------------------------------------------------------------------------------------------
def leg(top: np.ndarray, amount: float) -> list[np.ndarray]:
    """
    Poses a leg.

    Args:
        top: Where the hip is.
        amount: How far it is bent, from -1 to 1, where 0 is straight.

    Returns:
        The hip, the knee, the ankle and the toe.

    """
    joints, angle = [np.asarray(top, dtype=np.float64)], 90.0
    for length, bend in zip(LENGTHS, (-38.0 * amount, 46.0 * abs(amount), -62.0)):
        angle += bend
        turn = np.radians(angle)
        joints.append(joints[-1] + length * np.array([np.cos(turn), np.sin(turn)]))
    return joints


# ----------------------------------------------------------------------------------------------------------------------
def draw_window(canvas: Canvas, top: np.ndarray, name: str, amount: float, colour: np.ndarray) -> None:
    """
    Draws an application with a leg in it.

    Args:
        canvas: What to draw on.
        top: The middle of its top.
        name: What it is called.
        amount: How far the leg is bent.
        colour: The colour of the bones.

    """
    x, y = top
    canvas.box(area=(x - 78, y, 156, 152), colour=(0.13, 0.135, 0.155), edge=rgb(theme.LINE))
    canvas.text(point=(x, y + 12), text=name, colour=GREY, align="centre")
    joints = leg(top=top + (-6.0, 26.0), amount=amount)
    for start, end in zip(joints, joints[1:]):
        canvas.bone(start=start, end=end, colour=colour, size=5.5)


# ----------------------------------------------------------------------------------------------------------------------
def draw_stream(canvas: Canvas, time: float, opacity: float) -> None:
    """
    Draws what goes from one application to the other.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.
        opacity: How solid it is.

    """
    for index in range(4):
        along = (time * 0.9 + index / 4) % 1.0
        fade = np.sin(np.pi * along) * opacity
        if fade > 0.0:
            canvas.dot(
                point=(180.0 + 56.0 * along, 140.0),
                radius=2.8,
                colour=rgb(CONNECTED_COLOUR),
                opacity=fade,
            )


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="live_stream", seconds=8.4, domain="connection")
def live_stream(canvas: Canvas, time: float) -> None:
    """
    Skinned Alive waits, Maya connects, and then the leg does what it does there.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    amount = np.sin((time - 3.6) * 2.4) * ease(time, start=3.6, length=0.6) * (1.0 - ease(time, 7.4, 0.5))
    connected = ease(time, start=2.9, length=0.3)
    draw_window(canvas=canvas, top=LEFT, name="Maya or Blender", amount=amount, colour=rgb(theme.TEXT_DIM))
    draw_window(
        canvas=canvas,
        top=RIGHT,
        name="Skinned Alive",
        amount=amount * connected,
        colour=mix(GREY, rgb(CONNECTED_COLOUR), connected),
    )

    # -- The icon of the domain, which is grey before the click
    waiting = ease(time, start=0.9, length=0.15)
    canvas.box(area=(190, 88, 36, 36), colour=rgb(theme.BUTTON), edge=mix(rgb(theme.BUTTON), canvas.colour, 0.7))
    canvas.icon(point=(208, 106), name="domain_connection", colour=canvas.colour, size=24)
    if waiting > 0.0:
        beat = 0.55 + 0.45 * np.cos((time - 0.9) * np.pi * 1.6)
        canvas.painter.setOpacity(waiting * (beat + (1.0 - beat) * connected))
        canvas.icon(
            point=(208, 106),
            name="overlay_connection",
            colour=mix(rgb(WAITING_COLOUR), rgb(CONNECTED_COLOUR), connected),
            size=24,
        )
        canvas.painter.setOpacity(1.0)
    draw_stream(canvas=canvas, time=time, opacity=connected * (1.0 - ease(time, 7.6, 0.4)))
    canvas.cursor(
        point=(212, 110),
        click=(time - 0.8) / 0.5,
        opacity=ease(time, 0.2, 0.3) - ease(time, 1.6, 0.3),
    )
    if time < 2.9:
        canvas.caption(name="Connect", detail="and wait for Maya or Blender")
    else:
        canvas.caption(name="Connected", detail="the bones move as they do there", opacity=ease(time, 2.9, 0.4))


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="live_stream_port", seconds=6.4, domain="connection")
def live_stream_port(canvas: Canvas, time: float) -> None:
    """
    Nothing arrives while the ports are different, and it does once they are the same.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    is_same = time > 3.0
    joined = ease(time, start=3.2, length=0.4)
    for x, name, port in ((104, "Maya or Blender", "47700"), (312, "Skinned Alive", "47700" if is_same else "47800")):
        glow = pulse(time, start=2.8, length=0.8) if x > 200 else 0.0
        colour = mix(rgb(theme.LINE), rgb(CONNECTED_COLOUR), joined)
        canvas.text(point=(x, 92), text=name, colour=GREY, align="centre")
        canvas.box(area=(x - 48, 106, 96, 32), colour=rgb(theme.FIELD), edge=mix(colour, WHITE, glow))
        canvas.icon(point=(x - 30, 122), name="port", colour=canvas.colour)
        canvas.text(point=(x + 8, 122), text=port, colour=WHITE, size=14, bold=True, align="centre")

    canvas.line(points=[(160, 122), (256, 122)], colour=GREY, dashed=True, opacity=1.0 - joined)
    canvas.line(points=[(160, 122), (256, 122)], colour=rgb(CONNECTED_COLOUR), width=2.4, opacity=joined)
    if is_same:
        canvas.caption(name="Port", detail="the same in both, so they connect", opacity=ease(time, 3.0, 0.4))
    else:
        canvas.caption(name="Port", detail="another number, so nothing arrives")
