"""
The clips of the tools which move things, and of moving the camera.
"""
import functools

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QLinearGradient

from canvas import BACKGROUND_EDGE, BONE_COLOURS, GREY, WHITE, WIDTH, Canvas, mix, qcolour
from scenes import scene
from shapes import Mesh, body, curve, ease, part, path_point, pulse, swung, tube
from view import AXIS_COLOURS, BOX_COLOUR, Eye, box, ground, handles, turned

# -- The skin of a character which is only there to show its bones
SKIN = np.array([0.22, 0.25, 0.34])


# -- The three with handles
# ----------------------------------------------------------------------------------------------------------------------
def dragging(since: float, length: float) -> tuple[float, bool]:
    """
    Gives how a handle is dragged, which begins and ends with the mouse still.

    Args:
        since: How long since this one began, in seconds.
        length: How long it has.

    Returns:
        How far it has been dragged, from 0 to 1, and whether it is held.

    """
    return ease(since, start=0.7, length=length - 1.3), 0.45 < since < length - 0.35


# ----------------------------------------------------------------------------------------------------------------------
def pointer(canvas: Canvas, grip: np.ndarray, since: float, length: float) -> None:
    """
    Draws the mouse coming to a handle, holding it, and letting go.

    Args:
        canvas: What to draw on.
        grip: Where the handle is.
        since: How long since this one began, in seconds.
        length: How long it has.

    """
    away = 1.0 - ease(since, start=0.0, length=0.4) + ease(since, start=length - 0.3, length=0.3)
    canvas.cursor(
        point=grip + np.array([26.0, 20.0]) * away,
        click=(since - 0.45) / 0.45,
        opacity=1.0 - away * 0.9,
    )


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="move", seconds=8.4, domain="transformation")
def move(canvas: Canvas, time: float) -> None:
    """
    An arrow, a square and the disc in the middle are dragged in turn.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=2.8, count=3)
    amount, is_held = dragging(since=since, length=2.8)
    eye = Eye(size=37.0, middle=(208.0, 132.0))
    right, up, _ = eye.axes()
    steps = np.array([(1.9, 0.0, 0.0), (-1.2, 1.2, 0.0), -right * 2.6 - up * 0.7])
    start = np.array([-0.9, -0.2, 0.0]) + steps[:index].sum(axis=0)
    place = start + steps[index] * amount

    ground(canvas=canvas, eye=eye)
    box(canvas=canvas, eye=eye, place=start, opacity=0.22 * ease(amount, 0.0, 0.2), dots=False)
    canvas.line(points=eye.seen([start, place]), colour=canvas.colour, width=1.6, dashed=True)
    box(canvas=canvas, eye=eye, place=place, colour=mix(BOX_COLOUR, canvas.colour, 0.55))
    names = ("x", "xy", "middle")
    grips = handles(canvas=canvas, eye=eye, place=place, kind="move", held=names[index] if is_held else "")
    pointer(canvas=canvas, grip=grips[names[index]], since=since, length=2.8)
    details = ("an arrow, along one axis", "a square, along two", "the disc, across the screen")
    canvas.caption(name="Move", detail=details[index])


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="rotate", seconds=8.7, domain="transformation")
def rotate(canvas: Canvas, time: float) -> None:
    """
    A ring, the outer ring and the ball are dragged in turn.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=2.9, count=3)
    amount, is_held = dragging(since=since, length=2.9)
    eye = Eye(size=45.0, middle=(208.0, 126.0))
    right, up, towards = eye.axes()
    turns = (((0.0, 1.0, 0.0), 75.0), (towards, 60.0), (up * 0.6 + right, 80.0))
    axes = np.eye(3)
    for step in range(index + 1):
        axis, degrees = turns[step]
        axes = turned(axis=axis, degrees=degrees * (amount if step == index else 1.0)) @ axes

    ground(canvas=canvas, eye=eye, height=-1.4)
    box(canvas=canvas, eye=eye, place=(0, 0, 0), axes=axes, colour=mix(BOX_COLOUR, canvas.colour, 0.55))
    names = ("y", "view", "middle")
    grips = handles(canvas=canvas, eye=eye, place=(0, 0, 0), kind="rotate", held=names[index] if is_held else "")

    # -- The mouse goes round with what it holds
    middle, size = grips["middle"], 1.75 * eye.size
    if index == 0:
        angle = np.radians(-10 + 75 * amount)
        offset = np.array([np.sin(angle), 0.0, np.cos(angle)]) * 1.75 * 0.88
        grip = eye.seen(offset)
    elif index == 1:
        angle = np.radians(20 + 60 * amount)
        grip = middle + np.array([np.cos(angle), -np.sin(angle)]) * size
        if amount > 0.0:
            sweep = np.radians(np.linspace(20, 20 + 60 * amount, 24))
            wedge = [middle, *(middle + np.column_stack([np.cos(sweep), -np.sin(sweep)]) * size)]
            canvas.fill(colour=canvas.colour, opacity=0.25)
            canvas.painter.drawPolygon(canvas.polygon(points=wedge))
    else:
        grip = middle + np.array([-14.0, -22.0]) + np.array([30.0, 50.0]) * amount
    pointer(canvas=canvas, grip=grip, since=since, length=2.9)
    details = ("a ring, about one axis", "the outer ring, the way you look", "inside, any way like a ball")
    canvas.caption(name="Rotate", detail=details[index])


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="scale", seconds=8.4, domain="transformation")
def scale(canvas: Canvas, time: float) -> None:
    """
    A line, a triangle and the disc in the middle are dragged in turn.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=2.8, count=3)
    amount, is_held = dragging(since=since, length=2.8)
    eye = Eye(size=40.0, middle=(208.0, 132.0))
    growth = np.array([(1.75, 1.0, 1.0), (0.62, 1.5, 1.0), (0.66, 0.66, 0.66)])
    half = 0.62 * growth[:index].prod(axis=0)
    after = half * (1.0 + (growth[index] - 1.0) * amount)

    ground(canvas=canvas, eye=eye)
    box(canvas=canvas, eye=eye, place=(0, 0, 0), half=after, colour=mix(BOX_COLOUR, canvas.colour, 0.55))
    if 0.0 < amount:
        box(canvas=canvas, eye=eye, place=(0, 0, 0), half=half, opacity=0.16, dots=False)
    names = ("x", "xy", "middle")
    pulled = 1.0 + ((1.3, 1.2, 0.75)[index] - 1.0) * amount * is_held
    grips = handles(
        canvas=canvas,
        eye=eye,
        place=(0, 0, 0),
        kind="scale",
        held=names[index] if is_held else "",
        reach=pulled,
    )
    grip = grips[names[index]]
    if index == 1:
        grip = grip + np.array([0.0, -16.0]) * amount
    if index == 2:
        grip = grip - np.array([44.0, 0.0]) * amount
    pointer(canvas=canvas, grip=grip, since=since, length=2.8)
    details = ("a line, along one axis", "a triangle, along two", "the disc, all of it")
    canvas.caption(name="Scale", detail=details[index])


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="transform_options", seconds=10.0, domain="transformation", fade=0.3)
def transform_options(canvas: Canvas, time: float) -> None:
    """
    The handles point along each space in turn, and then a parent moves without what is
    below it.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=2.5, count=4)
    eye = Eye(size=33.0, middle=(208.0, 122.0))
    parent_axes = turned(axis=(0, 0, 1), degrees=24) @ turned(axis=(0, 1, 0), degrees=18)
    child_axes = turned(axis=(0, 0, 1), degrees=-35) @ turned(axis=(1, 0, 0), degrees=20)
    spaces = [np.eye(3), child_axes, parent_axes, np.eye(3)]

    # -- From one space to the next by the shortest way
    from scipy.spatial.transform import Rotation, Slerp
    between = Slerp([0.0, 1.0], Rotation.from_matrix([spaces[index - 1], spaces[index]]))
    axes = between(ease(since, start=0.0, length=0.6)).as_matrix()

    shift = pulse(since, start=0.7, length=1.75) * np.array([-1.7, 0.0, 0.0]) if index == 3 else np.zeros(3)
    parent, child = np.array([-1.9, -0.1, 0.0]) + shift, np.array([1.5, 0.3, 0.0])
    ground(canvas=canvas, eye=eye, reach=5)
    canvas.line(points=eye.seen([parent, child]), colour=GREY, width=1.8, dashed=True)
    chosen = ease(since, 0.0, 0.4) if index == 3 else 1.0 - (ease(since, 0.0, 0.4) if index == 0 else 1.0)
    box(
        canvas=canvas,
        eye=eye,
        place=parent,
        axes=parent_axes,
        half=0.62,
        colour=mix(BOX_COLOUR, canvas.colour, 0.55 * chosen),
    )
    box(
        canvas=canvas,
        eye=eye,
        place=child,
        axes=child_axes,
        half=0.62,
        colour=mix(BOX_COLOUR, canvas.colour, 0.55 * (1.0 - chosen)),
    )
    canvas.text(point=eye.seen(parent) + (0, 44), text="parent", colour=GREY, align="centre")
    canvas.text(point=eye.seen(child) + (0, 46), text="child", colour=GREY, align="centre")
    handles(
        canvas=canvas,
        eye=eye,
        place=parent if index == 3 else child,
        kind="move",
        axes=axes,
        held="x" if index == 3 and 0.6 < since < 2.45 else "",
    )
    names = ("World", "Local", "Parent", "Child Compensation")
    details = (
        "along the axes of the world",
        "along its own axes",
        "along the axes of its parent",
        "the child stays where it is",
    )
    canvas.caption(name=names[index], detail=details[index])
    icons = ("space_global", "space_object", "space_parent", "child_compensation")
    canvas.options(choices=list(zip(icons, names)), active=[0, 3] if index == 3 else [index], labels=True)


# -- Lining things up
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="match", seconds=7.8, domain="transformation")
def match(canvas: Canvas, time: float) -> None:
    """
    A box takes the position, the rotation and then the scale of another.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    eye = Eye(size=36.0, middle=(208.0, 118.0))
    moved, spun, grown = (
        ease(time, start=start, length=0.95)
        for start in (1.3, 3.0, 4.7)
    )
    target, target_half = np.array([1.9, 0.0, 0.0]), np.array([1.15, 0.75, 0.75])
    target_axes = turned(axis=(0.3, 1.0, 0.5), degrees=48)
    start = np.array([-2.4, -0.2, 0.0])
    place = start + (target - start) * moved + np.array([0.0, 1.0, 0.0]) * np.sin(np.pi * moved)

    ground(canvas=canvas, eye=eye, reach=5)
    canvas.line(points=eye.seen([start, target]), colour=canvas.colour, width=1.4, opacity=1 - moved, dashed=True)
    box(
        canvas=canvas,
        eye=eye,
        place=target,
        axes=target_axes,
        half=target_half,
        colour=BONE_COLOURS[0],
        opacity=0.42,
        dots=False,
    )
    box(
        canvas=canvas,
        eye=eye,
        place=place,
        axes=turned(axis=(0.3, 1.0, 0.5), degrees=48 * spun),
        half=0.6 + (target_half - 0.6) * grown,
        colour=mix(BOX_COLOUR, canvas.colour, 0.75),
    )
    canvas.tag(point=eye.seen(target) + (0, -62), text="target", colour=BONE_COLOURS[0], opacity=ease(time, 0.2, 0.4))
    stage = int(time > 2.8) + int(time > 4.5)
    done = time > 6.0
    details = ("its position", "its rotation", "its scale")
    canvas.caption(name="Match", detail="all three from the target" if done else details[stage])
    canvas.options(
        choices=[("match_translate", "Position"), ("match_rotate", "Rotation"), ("match_scale", "Scale")],
        active=[0, 1, 2] if done else [stage],
        labels=True,
    )


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="aim", seconds=8.0, domain="transformation", fade=0.0)
def aim(canvas: Canvas, time: float) -> None:
    """
    Bones turn to point at a target, wherever it is put.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    places = np.array([(70.0, 178.0), (140.0, 120.0), (210.0, 178.0), (280.0, 120.0), (350.0, 178.0)])
    targets = np.array([(330.0, 62.0), (92.0, 66.0)])
    index, since = part(time=time, length=4.0, count=2)
    along = ease(since, start=0.1, length=1.0)
    before, after = targets[index - 1], targets[index]
    target = before + (after - before) * along - np.array([0.0, 18.0 * np.sin(np.pi * along)])

    for number, place in enumerate(places):
        first, second = (
            np.arctan2(*(point - place)[::-1])
            for point in (before, after)
        )
        change = (second - first + np.pi) % (2.0 * np.pi) - np.pi
        amount = ease(since, start=1.6 + number * 0.08, length=0.75)

        # -- A little too far, and back
        angle = first + change * (amount + 0.09 * pulse(since, start=2.2 + number * 0.08, length=0.45))
        ahead = np.array([np.cos(angle), np.sin(angle)])
        sight = pulse(since, start=2.1, length=1.7)
        canvas.line(points=[place + ahead * 52, after], colour=canvas.colour, width=1.1, opacity=sight, dashed=True)
        canvas.bone(
            start=place,
            end=place + ahead * 50,
            colour=mix(canvas.colour, BONE_COLOURS[number], 0.35),
            size=7.0,
            glow=pulse(since, start=1.6 + number * 0.08, length=0.7),
        )
        canvas.arrow(start=place, end=place + ahead * 27, colour=AXIS_COLOURS[0], width=1.8, opacity=0.9)

    for radius in (13.0, 8.0):
        canvas.circle(point=target, radius=radius + 3 * pulse(since, 1.4, 0.6), colour=BONE_COLOURS[0], width=2.0)
    canvas.dot(point=target, radius=3.6, colour=WHITE)
    canvas.caption(name="Aim", detail="set the target" if since < 1.5 else "one axis points at it")


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def tail() -> tuple[Mesh, np.ndarray]:
    """
    Makes a tail with a bend in it, and the joints of its bones.

    Returns:
        The mesh, and where the joints are.

    """
    path = curve(corners=[(46, 160), (124, 108), (210, 128), (290, 154), (372, 92)])
    joints = np.array(
        [
            path_point(path=path, along=along)
            for along in (0.05, 0.28, 0.51, 0.74, 0.96)
        ],
    )
    return tube(path=path, widths=(34.0, 20.0), columns=27, rows=7), joints


# ----------------------------------------------------------------------------------------------------------------------
def draw_tail(canvas: Canvas, angles: np.ndarray, forward: str, glow: np.ndarray, lift: float = 0.0) -> None:
    """
    Draws the tail with the axes of each of its bones.

    Args:
        canvas: What to draw on.
        angles: Which way the forward axis of each bone points, in degrees.
        forward: The forward axis, which is "x" or "y". The other leans up.
        glow: How much each bone stands out.
        lift: How far up to move it all.

    """
    mesh, joints = tail()
    joints = joints - (0.0, lift)
    canvas.mesh(mesh=mesh, points=mesh.points - (0.0, lift), colours=np.tile(SKIN, (len(mesh.points), 1)), radius=2.0)
    for index in range(4):
        canvas.bone(start=joints[index], end=joints[index + 1], colour=BONE_COLOURS[3], size=5.5, glow=glow[index])
    first, second = AXIS_COLOURS[0], AXIS_COLOURS[1]
    if forward == "y":
        first, second = second, first
    for index in range(5):
        ahead = np.array([np.cos(np.radians(angles[index])), -np.sin(np.radians(angles[index]))])
        above = np.array([ahead[1], -ahead[0]]) * (1.0 if ahead[0] >= 0 else -1.0)
        canvas.arrow(start=joints[index], end=joints[index] + above * 25, colour=second, width=2.2)
        canvas.arrow(start=joints[index], end=joints[index] + ahead * 31, colour=first, width=2.6)
        canvas.dot(point=joints[index], radius=2.6, colour=WHITE)


# ----------------------------------------------------------------------------------------------------------------------
def tail_angles() -> np.ndarray:
    """
    Gives which way each bone of the tail goes, where the last is as its parent is.

    Returns:
        The angles, in degrees.

    """
    _, joints = tail()
    lines = np.diff(joints, axis=0)
    angles = np.degrees(np.arctan2(-lines[:, 1], lines[:, 0]))
    return np.append(angles, angles[-1])


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="align_axis", seconds=6.6, domain="transformation")
def align_axis(canvas: Canvas, time: float) -> None:
    """
    The axes of each bone turn to point at the next, one after another.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    amounts = np.array(
        [
            ease(time, start=1.2 + index * 0.5, length=0.8)
            for index in range(5)
        ],
    )
    wrong = np.array([95.0, -70.0, 60.0, -85.0, 80.0])
    glow = np.array(
        [
            pulse(time, start=1.2 + index * 0.5, length=0.8)
            for index in range(5)
        ],
    )
    draw_tail(canvas=canvas, angles=tail_angles() + wrong * (1.0 - amounts), forward="x", glow=glow)
    canvas.text(point=(150, 214), text="X points at the next bone", colour=AXIS_COLOURS[0], bold=True, align="centre")
    canvas.text(point=(288, 214), text="Y leans up", colour=AXIS_COLOURS[1], bold=True, align="centre")
    if time < 4.2:
        canvas.caption(name="Align Axis", detail="one axis points down the chain")
    else:
        canvas.caption(name="Align Axis", detail="nothing has moved", opacity=ease(time, 4.2, 0.4))


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="bone_axes", seconds=7.8, domain="transformation", fade=0.0)
def bone_axes(canvas: Canvas, time: float) -> None:
    """
    The same bones with different axes pointing down the chain.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=2.6, count=3)

    # -- [the forward axis, how far it is turned from the chain, what each is called]
    looks = (("x", 0.0, "+X", "+Y"), ("y", 0.0, "+Y", "+X"), ("x", 180.0, "-X", "+Y"))
    amount = ease(since, start=0.0, length=0.7)
    forward, offset, name, up = looks[index]
    begin = {0: -180.0, 1: -90.0, 2: 90.0}[index]
    glow = np.full(5, pulse(since, start=0.0, length=0.8))
    draw_tail(
        canvas=canvas,
        angles=tail_angles() + offset + begin * (1.0 - amount),
        forward=forward,
        glow=glow,
        lift=12.0,
    )
    detail = "points back along it" if index == 2 else "points down the chain"
    canvas.caption(name=name, detail=f"{detail}, and {up} leans up")
    canvas.options(
        choices=[
            ("align_axis", look[2])
            for look in looks
        ],
        active=[index],
        labels=True,
    )


# -- Mirroring
# -- The joints of the arm on the right of a character, where 1 is how tall it is
SHOULDER, ELBOW, HAND = np.array([(0.13, -0.325), (0.33, -0.30), (0.62, -0.26)])


# ----------------------------------------------------------------------------------------------------------------------
def posed_character(canvas: Canvas, centre: tuple, size: float, angles: tuple, colours: tuple) -> np.ndarray:
    """
    Draws a character with its arms turned.

    Args:
        canvas: What to draw on.
        centre: Where its hips are.
        size: How tall it is.
        angles: How far up the left and right arms go, and how far each bends, in
            degrees, as (left, left bend, right, right bend).
        colours: The colour of the left and the right arm.

    Returns:
        The joints of the left arm and then the right, shape (2, 3, 2).

    """
    mesh = body(centre=centre, size=size)
    points, shades = mesh.places.copy(), np.tile(SKIN, (len(mesh.points), 1))
    joints = []
    for side, lift, bend, colour in ((-1.0, *angles[:2], colours[0]), (1.0, *angles[2:], colours[1])):
        shoulder, elbow, hand = (
            joint * (side, 1.0)
            for joint in (SHOULDER, ELBOW, HAND)
        )
        out = mesh.places[:, 0] * side
        is_arm = mesh.places[:, 1] < -0.12
        upper = np.clip((out - 0.10) / 0.09, 0.0, 1.0) * is_arm
        lower = np.clip((out - 0.28) / 0.10, 0.0, 1.0) * is_arm
        shades = mix(shades, colour, upper * 0.75)

        # -- The elbow first, and then all of it about the shoulder
        points += lower[:, np.newaxis] * (swung(points=points, pivot=elbow, degrees=bend * side) - points)
        points += upper[:, np.newaxis] * (swung(points=points, pivot=shoulder, degrees=lift * side) - points)
        hand = swung(points=hand, pivot=elbow, degrees=bend * side)
        elbow, hand = (
            swung(points=joint, pivot=shoulder, degrees=lift * side)
            for joint in (elbow, hand)
        )
        joints.append([shoulder, elbow, hand])

    canvas.mesh(mesh=mesh, points=points * size + centre, colours=shades, radius=1.7)
    joints = np.array(joints) * size + centre
    for arm, colour in zip(joints, colours):
        canvas.bone(start=arm[0], end=arm[1], colour=colour, size=5.0)
        canvas.bone(start=arm[1], end=arm[2], colour=colour, size=4.4)
    return joints


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mirror_transforms", seconds=8.6, domain="transformation")
def mirror_transforms(canvas: Canvas, time: float) -> None:
    """
    The pose of one arm goes to the other, and then a bone goes to its own mirror image.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.3, count=2)
    plane = 208.0
    amount = ease(since, start=1.3, length=1.1)
    if index == 0:
        arms = posed_character(
            canvas=canvas,
            centre=(208, 141),
            size=146,
            angles=(16 * amount, 58 * amount, 16, 58),
            colours=(BONE_COLOURS[1] * 0.8 + 0.05, BONE_COLOURS[1]),
        )
        canvas.tag(point=arms[1][2] + (30, 4), text="arm_l", colour=canvas.colour)
        canvas.tag(point=arms[0][2] + (-30, 4), text="arm_r", colour=mix(GREY, canvas.colour, amount))
        canvas.caption(name="Mirror Across", detail="the other side takes the same pose")
    else:
        base, tip = np.array([84.0, 44.0]), np.array([132.0, -26.0])
        for opacity, flip in ((0.25, 1.0), (1.0, float(np.cos(np.pi * amount)))):
            centre = np.array([plane, 128.0])
            start, end = centre + base * (flip, 1.0), centre + tip * (flip, 1.0)
            canvas.painter.setOpacity(opacity)
            canvas.bone(start=start, end=end, colour=canvas.colour, size=9.0)
            canvas.painter.setOpacity(1.0)
        canvas.arrow(start=(258, 210), end=(158, 210), colour=canvas.colour, opacity=pulse(since, 1.1, 1.5))
        canvas.caption(name="Mirror Self", detail="it moves to its own mirror image")
    shine = 0.3 + 0.7 * pulse(since, start=1.0, length=1.6)
    canvas.line(points=[(plane, 32), (plane, 216)], colour=canvas.colour, width=5.0, opacity=shine * 0.3)
    canvas.line(points=[(plane, 32), (plane, 216)], colour=mix(canvas.colour, WHITE, 0.4), width=1.6, dashed=True)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mirror_transforms_space", seconds=7.6, domain="transformation", fade=0.0)
def mirror_transforms_space(canvas: Canvas, time: float) -> None:
    """
    An item is mirrored through the middle of the world, and then through its parent.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=3.8, count=2)
    amount = ease(since, start=1.1, length=1.0) - ease(since, start=3.35, length=0.4)
    shown = ease(since, start=0.0, length=0.4)
    parent, child = np.array([292.0, 150.0]), np.array([352.0, 90.0])
    plane = 208.0 if index == 0 else parent[0]

    canvas.line(points=[(24, 192), (392, 192)], colour=GREY, width=1.0, opacity=0.6)
    for x in range(48, 393, 32):
        canvas.line(points=[(x, 190), (x, 194)], colour=GREY, width=1.0, opacity=0.5)
    canvas.dot(point=(208, 192), radius=3.4, colour=WHITE)
    canvas.text(point=(200, 183), text="middle of the world", colour=GREY, align="right")
    canvas.line(points=[(plane, 36), (plane, 190)], colour=canvas.colour, width=6.0, opacity=0.3 * shown)
    canvas.line(
        points=[(plane, 36), (plane, 190)],
        colour=mix(canvas.colour, WHITE, 0.4),
        width=1.6,
        opacity=shown,
        dashed=True,
    )

    flip = float(np.cos(np.pi * amount))
    x = plane + (child[0] - plane) * flip
    for place, opacity in ((child, 0.22), (np.array([x, child[1]]), 1.0)):
        canvas.painter.setOpacity(opacity)
        canvas.line(points=[parent, place], colour=GREY, width=1.6, dashed=True)
        canvas.box(area=(place[0] - 15, place[1] - 15, 30, 30), colour=canvas.colour * 0.75, edge=canvas.colour)
        canvas.arrow(start=place, end=place + (30, 0), colour=AXIS_COLOURS[0])
        canvas.arrow(start=place, end=place - (0, 30), colour=AXIS_COLOURS[1])
        canvas.painter.setOpacity(1.0)
    canvas.box(area=(parent[0] - 12, parent[1] - 12, 24, 24), colour=BONE_COLOURS[0] * 0.75, edge=BONE_COLOURS[0])
    canvas.text(point=parent + (18, 6), text="parent", colour=GREY)

    names = ("Global", "Local")
    details = ("through the middle of the world", "through its parent")
    canvas.caption(name=names[index], detail=details[index])
    canvas.options(choices=[("space_global", "Global"), ("space_parent", "Local")], active=[index], labels=True)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mirror_style", seconds=8.4, domain="transformation", fade=0.0)
def mirror_style(canvas: Canvas, time: float) -> None:
    """
    Both arms are turned by the same amount, with each of the styles.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.2, count=2)
    angle = 42.0 * np.sin(np.clip((since - 0.7) / 3.1, 0.0, 1.0) * 2.0 * np.pi)
    colours = (BONE_COLOURS[0], BONE_COLOURS[1])
    arms = posed_character(
        canvas=canvas,
        centre=(208, 130),
        size=132,
        angles=(angle if index == 0 else -angle, 0.0, angle, 0.0),
        colours=colours,
    )

    # -- The axes of each arm, which turn with it. On the other side X points back at the
    # -- body with either style, and Y points down with Behaviour.
    for side, arm in zip((-1.0, 1.0), arms):
        line = arm[2] - arm[1]
        ahead = line / np.linalg.norm(line)
        above = np.array([ahead[1], -ahead[0]]) * side
        if side < 0.0 and index == 0:
            above = -above
        first = ahead * side
        canvas.arrow(start=arm[1], end=arm[1] + first * 34, colour=AXIS_COLOURS[0], width=2.6)
        canvas.arrow(start=arm[1], end=arm[1] + above * 28, colour=AXIS_COLOURS[1], width=2.6)

    amount = (angle / 42.0 + 1.0) / 2.0
    canvas.text(point=(48, 178), text="both turned by", colour=GREY)
    canvas.slider(area=(48, 187, 74, 16), amount=amount, text=f"{angle:+.0f}°")
    names = ("Behaviour", "Orientation")
    details = ("both sides bend alike", "both keep the axes of the world")
    canvas.caption(name=names[index], detail=details[index])
    canvas.options(
        choices=[("mirror_behaviour", "Behaviour"), ("mirror_orientation", "Orientation")],
        active=[index],
        labels=True,
    )


# -- The camera
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="view_focus", seconds=8.4, domain="selection", fade=0.0)
def view_focus(canvas: Canvas, time: float) -> None:
    """
    The camera shows everything, and then what is selected.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.2, count=2)
    amount = ease(since, start=0.9, length=1.4)
    near = 1.0 - amount if index == 0 else amount

    things = (
        ((-4.2, -0.3, 0.6), 0.7),
        ((-1.6, 0.2, -1.8), 1.2),
        ((0.8, -0.5, 1.8), 0.5),
        ((2.4, 0.0, -0.8), 1.0),
        ((4.9, -0.45, 0.8), 0.55),
    )
    chosen = 2
    wide, close = np.array([0.3, 0.0, 0.0]), np.array(things[chosen][0])
    size = 23.0 * (92.0 / 23.0) ** near
    eye = Eye(
        turn=30.0,
        tilt=26.0,
        size=size,
        target=tuple(wide + (close - wide) * (near * size / 92.0 if near < 1.0 else 1.0)),
        middle=(208.0, 116.0),
    )
    ground(canvas=canvas, eye=eye, reach=7)
    order = sorted(range(len(things)), key=lambda number: eye.axes()[2] @ np.array(things[number][0]))
    for number in order:
        place, half = things[number]
        colour = mix(BOX_COLOUR, canvas.colour, 0.9) if number == chosen else BOX_COLOUR
        box(canvas=canvas, eye=eye, place=place, half=half, colour=colour)

    # -- Darker behind the caption, as what is there can come up close
    shade = QLinearGradient(0.0, 0.0, 0.0, 46.0)
    shade.setColorAt(0.0, qcolour(BACKGROUND_EDGE))
    shade.setColorAt(0.6, qcolour(BACKGROUND_EDGE, 0.85))
    shade.setColorAt(1.0, qcolour(BACKGROUND_EDGE, 0.0))
    canvas.painter.fillRect(QRectF(0.0, 0.0, WIDTH, 46.0), shade)

    # -- The corners of what is framed
    shown = pulse(since, start=0.9, length=2.4)
    grow = 14.0 * (1.0 - amount)
    left, top, right, bottom = 30.0 - grow, 44.0 - grow, 386.0 + grow, 196.0 + grow
    for x, y, across, down in ((left, top, 1, 1), (right, top, -1, 1), (left, bottom, 1, -1), (right, bottom, -1, -1)):
        canvas.line(
            points=[(x + 22 * across, y), (x, y), (x, y + 22 * down)],
            colour=canvas.colour,
            width=2.6,
            opacity=shown,
        )
    names = ("Everything", "Selection")
    details = ("shows the whole scene", "shows what you selected last")
    canvas.caption(name=names[index], detail=details[index])
    canvas.options(choices=list(zip(("focus_all", "focus_selection"), names)), active=[index], labels=True)
