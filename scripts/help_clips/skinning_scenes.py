"""
The clips of the skinning tools, and of selecting. The weights in them are worked out as
the tools do, with the same curves.
"""
import functools

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt

from skinned_alive.extensions.libraries.plugins.painting import CURVES, gradient_shares

from canvas import BONE_COLOURS, GREY, WHITE, Canvas, heat, mix, qcolour
from scenes import scene
from shapes import Mesh, body, curve, ease, grid, path_point, pulse, sheet, tube

# -- A mesh with no weights on the bones which are shown
UNWEIGHTED = np.array([0.20, 0.22, 0.30])

# -- The spine which Forward Flood is shown on, and how far along it each bone is
SPINE = curve(corners=[(44, 158), (140, 142), (240, 112), (376, 66)])
JOINTS = (0.04, 0.29, 0.53, 0.77, 0.985)


# -- Forward Flood
# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def spine_mesh() -> Mesh:
    """
    Makes the mesh round the spine.

    Returns:
        The mesh.

    """
    return tube(path=SPINE, widths=(42.0, 25.0), columns=27, rows=8)


# ----------------------------------------------------------------------------------------------------------------------
def flooded_spine(canvas: Canvas, time: float, direction: float, step: float) -> None:
    """
    Draws the bones of the spine taking what is in front of them, one after another.

    Args:
        canvas: What to draw on.
        time: How long since the first bone began.
        direction: 1.0 when the axis points down the chain, and -1.0 when it points back.
        step: How long each bone takes.

    """
    mesh = spine_mesh()
    joints = np.array(
        [
            path_point(path=SPINE, along=joint)
            for joint in JOINTS
        ],
    )
    axes = np.diff(joints, axis=0)
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True) * direction
    colours = np.tile(UNWEIGHTED, (len(mesh.points), 1))
    is_waiting = np.ones(len(mesh.points))

    waves = []
    for index, (joint, axis) in enumerate(zip(joints, axes)):
        front = ease(time, start=index * step, length=step * 1.25) * 430.0 - 14.0
        ahead = (mesh.points - joint) @ axis

        # -- The first has everything which no other is given
        distances = np.abs(ahead) if index == 0 else np.where(ahead > 0.0, ahead, np.inf)
        amounts = np.clip((front - distances) / 14.0, 0.0, 1.0)
        colours = mix(colours, BONE_COLOURS[index], amounts)
        is_waiting = np.minimum(is_waiting, 1.0 - amounts)
        waves.append((joint, axis, front, pulse(time, start=index * step, length=step * 1.25)))

    canvas.mesh(mesh=mesh, colours=colours, selected=is_waiting)
    for joint, axis, front, strength in waves:
        sideways = np.array([-axis[1], axis[0]])
        canvas.line(points=[joint - sideways * 58, joint + sideways * 58], opacity=strength, dashed=True)
        for behind, faint in ((0.0, 0.7), (9.0, 0.35), (18.0, 0.18)):
            middle = joint + axis * max(front - behind, 0.0)
            canvas.line(points=[middle - sideways * 50, middle + sideways * 50], opacity=strength * faint, width=1.2)

    for index in range(4):
        canvas.bone(
            start=joints[index],
            end=joints[index + 1],
            colour=BONE_COLOURS[index],
            glow=waves[index][3],
        )
    for joint, axis, _, strength in waves:
        canvas.arrow(start=joint, end=joint + axis * (24 + 8 * strength), opacity=0.35 + 0.65 * strength)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="forward_flood", seconds=6.8, domain="skinning")
def forward_flood(canvas: Canvas, time: float) -> None:
    """
    Each bone takes the vertices in front of it, from the ones before.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    if time < 5.0:
        canvas.caption(name="Forward Flood", detail="each bone takes what is in front of it")
    else:
        canvas.caption(name="Forward Flood", detail="one bone for each vertex", opacity=ease(time, 5.0, 0.4))
    canvas.painter.translate(0, 12)
    flooded_spine(canvas=canvas, time=time - 0.6, direction=1.0, step=1.05)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="forward_flood_axis", seconds=9.0, domain="skinning")
def forward_flood_axis(canvas: Canvas, time: float) -> None:
    """
    The axis pointing down the chain, and then back up it.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    is_forward = time < 4.5
    since = time if is_forward else time - 4.5
    if is_forward:
        canvas.caption(name="+X", detail="points down the chain, so each bone has its part")
    else:
        canvas.caption(name="-X", detail="points back, so one bone has nearly all of it")
    flooded_spine(canvas=canvas, time=since - 0.4, direction=1.0 if is_forward else -1.0, step=0.7)
    canvas.options(
        choices=[("forward_flood", "+X"), ("forward_flood", "-X")],
        active=[0 if is_forward else 1],
        labels=True,
    )


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="forward_flood_offset", seconds=6.4, domain="skinning")
def forward_flood_offset(canvas: Canvas, time: float) -> None:
    """
    The planes slide down the chain from the bones, and what each bone has follows.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    amount = ease(time, start=1.0, length=1.6) - ease(time, start=4.2, length=1.4)
    canvas.caption(name="Forward Offset", detail="moves each division along the axis")
    mesh = spine_mesh()
    joints = np.array(
        [
            path_point(path=SPINE, along=joint)
            for joint in JOINTS
        ],
    )
    axes = np.diff(joints, axis=0)
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    planes = joints[:-1] + axes * 40.0 * amount

    colours = np.tile(BONE_COLOURS[0], (len(mesh.points), 1))
    for index in range(1, 4):
        ahead = (mesh.points - planes[index]) @ axes[index]
        colours = mix(colours, BONE_COLOURS[index], np.clip(ahead / 6.0 + 0.5, 0.0, 1.0))
    canvas.mesh(mesh=mesh, colours=colours)

    for index in range(4):
        canvas.bone(start=joints[index], end=joints[index + 1], colour=BONE_COLOURS[index])
    for joint, plane, axis in zip(joints[1:4], planes[1:], axes[1:]):
        sideways = np.array([-axis[1], axis[0]])
        canvas.line(points=[joint - sideways * 50, joint + sideways * 50], opacity=0.5, dashed=True)
        canvas.line(points=[plane - sideways * 54, plane + sideways * 54], width=2.0)
        if amount > 0.3:
            canvas.arrow(start=joint, end=plane, opacity=amount)
    canvas.slider(area=(155, 207, 110, 19), amount=0.5 + 0.4 * amount, text=f"{20 * amount:.0f}")


# -- Gradients
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="gradient_stroke", seconds=6.4, domain="skinning")
def gradient_stroke(canvas: Canvas, time: float) -> None:
    """
    A line is dragged across a sheet, and the bones are spread along it.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = sheet(left=40, top=48, right=376, bottom=212, columns=25, rows=13)
    start, end = np.array([92.0, 184.0]), np.array([322.0, 74.0])
    drawn = ease(time, start=0.9, length=1.5)
    tip = start + (end - start) * drawn
    spread = ease(time, start=2.75, length=1.5)

    line = end - start
    places = np.clip((mesh.points - start) @ line / (line @ line), 0.0, 1.0)
    bones = BONE_COLOURS[[0, 1, 2]]
    shares = gradient_shares(places=places, bone_count=3, curve="smooth")
    amounts = np.clip((spread * 1.15 - places) / 0.15, 0.0, 1.0)
    colours = mix(np.tile(UNWEIGHTED, (len(places), 1)), shares @ bones, amounts)
    canvas.mesh(mesh=mesh, colours=colours, selected=1.0 - amounts)

    if drawn > 0.0:
        canvas.line(points=[start, tip], colour=(0.0, 0.0, 0.0), width=6.0, opacity=0.4)
        canvas.line(points=[start, tip], width=2.5)
        for index, colour in enumerate(bones):
            along = index / 2
            shown = ease(drawn, start=along - 0.08, length=0.08) if index else 1.0
            if shown > 0.0:
                point = start + line * along
                glow = pulse(time, start=2.75 + along * 1.3, length=0.7)
                canvas.dot(point=point, radius=9.0 * shown + glow * 4, colour=(0.05, 0.05, 0.07), opacity=0.9)
                canvas.dot(point=point, radius=7.5 * shown + glow * 4, colour=colour)
                canvas.text(point=point, text=str(index + 1), colour=(0.08, 0.08, 0.1), bold=True, align="centre")

    arrive = ease(time, start=0.1, length=0.6)
    pointer = tip + (1.0 - arrive) * np.array([-30.0, 22.0]) + ease(time, 2.8, 0.8) * np.array([28.0, 34.0])
    canvas.cursor(point=pointer, click=(time - 0.65) / 0.5, opacity=1.0 - ease(time, 3.2, 0.5))
    if time < 2.75:
        canvas.caption(name="Gradient Stroke", detail="draw a line across the vertices")
    else:
        canvas.caption(name="Gradient Stroke", detail="the bones are spread along it", opacity=ease(time, 2.75, 0.4))


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="flood_curve", seconds=10.2, domain="skinning", fade=0.0)
def flood_curve(canvas: Canvas, time: float) -> None:
    """
    Each curve in turn, as a graph over the vertices it colours.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    names = list(CURVES)
    index = int(time / 1.7) % len(names)
    changed = ease(time % 1.7, start=0.0, length=0.5)
    across = np.linspace(0.0, 1.0, 33)

    # -- From the curve before, so that the last one goes back to the first
    before, after = (
        np.asarray(CURVES[name][1](across), dtype=np.float64)
        for name in (names[index - 1], names[index])
    )
    values = before + (after - before) * changed

    left, right, top, bottom = 34.0, 382.0, 42.0, 136.0
    xs = left + across * (right - left)
    ys = bottom - values * (bottom - top)
    canvas.box(area=(left - 10, top - 8, right - left + 20, bottom - top + 12), colour=(0.10, 0.105, 0.12))
    for height in (0.0, 0.5, 1.0):
        y = bottom - height * (bottom - top)
        canvas.line(points=[(left, y), (right, y)], colour=GREY, width=0.7, opacity=0.35)
    colours = heat(values)
    for x, y, colour in zip(xs, ys, colours):
        canvas.line(points=[(x, bottom), (x, y)], colour=mix(colour, WHITE, 0.08), width=5.0, opacity=0.5)
    for x, y, colour in zip(xs, ys, colours):
        canvas.dot(point=(x, y), radius=3.4, colour=colour)

    # -- With more points than there are vertices, so that Step is upright
    fine = np.linspace(0.0, 1.0, 241)
    before, after = (
        np.asarray(CURVES[name][1](fine), dtype=np.float64)
        for name in (names[index - 1], names[index])
    )
    heights = before + (after - before) * changed
    canvas.line(
        points=np.column_stack([left + fine * (right - left), bottom - heights * (bottom - top)]),
        width=1.8,
    )

    strip = grid(
        columns=33,
        rows=4,
        shape=lambda u, v: (left + u * (right - left), 151 + v * 36),
    )
    canvas.mesh(mesh=strip, colours=heat(np.tile(values, 4)))

    # -- Something moving along it, to show how fast it changes
    along = (time * 0.6) % 1.0
    place = np.array([left + along * (right - left), bottom - np.interp(along, fine, heights) * (bottom - top)])
    canvas.circle(point=place, radius=6.5, width=2.0, opacity=np.sin(np.pi * along) ** 0.4)
    canvas.line(points=[place + (0, 7), (place[0], 187)], width=1.0, opacity=0.5 * np.sin(np.pi * along) ** 0.4)

    canvas.caption(name=CURVES[names[index]][0], detail="from one bone to the next")
    canvas.ramp()
    canvas.options(
        choices=[
            (f"curve_{name}", CURVES[name][0])
            for name in names
        ],
        active=[index],
    )


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="flood_blend", seconds=8.4, domain="skinning", fade=0.0)
def flood_blend(canvas: Canvas, time: float) -> None:
    """
    How the weight of each vertex is divided, as bars, with each of the blends.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    is_replace = time < 4.2
    since = time % 4.2
    amount = ease(since, start=1.0, length=1.0) - ease(since, start=3.6, length=0.6)

    across = np.linspace(0.0, 1.0, 21)
    other = 0.12 + 0.62 * np.exp(-((across - 0.5) / 0.22) ** 2)
    start = np.column_stack([1.0 - other, np.zeros(21), other])
    shares = gradient_shares(places=across, bone_count=2, curve="smooth")
    end = np.column_stack([shares, np.zeros(21)]) if is_replace else np.column_stack(
        [shares * (1.0 - other)[:, np.newaxis], other],
    )
    weights = start + (end - start) * amount
    bones = np.array([BONE_COLOURS[0], BONE_COLOURS[1], BONE_COLOURS[3] * 0.85])

    left, right, top, bottom = 38.0, 378.0, 58.0, 146.0
    xs = left + across * (right - left)
    canvas.box(area=(left - 14, top - 7, right - left + 28, bottom - top + 12), colour=(0.10, 0.105, 0.12))
    for x, row in zip(xs, weights):
        y = bottom
        for share, colour in zip(row, bones):
            height = share * (bottom - top)
            if height > 0.4:
                canvas.fill(colour=colour)
                canvas.painter.drawRect(QRectF(x - 6.3, y - height, 12.6, height - 0.7))
            y -= height

    strip = grid(
        columns=21,
        rows=3,
        shape=lambda u, v: (left + u * (right - left), 163 + v * 26),
    )
    canvas.mesh(mesh=strip, colours=np.tile(weights @ bones, (3, 1)), radius=3.2, surface=0.55)

    x = 38.0
    for label, colour in zip(("First bone", "Last bone", "Another bone"), bones):
        canvas.dot(point=(x, 39), radius=4.5, colour=colour)
        x += canvas.text(point=(x + 9, 39), text=label, size=11) + 28

    if is_replace:
        canvas.caption(name="Replace", detail="the other bone loses its weight")
    else:
        canvas.caption(name="Within Chosen Bones", detail="the other bone keeps its weight")
    canvas.options(
        choices=[("blend_replace", "Replace"), ("blend_within", "Within Chosen Bones")],
        active=[0 if is_replace else 1],
        labels=True,
    )


# -- Copying
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="copy_paste_weights", seconds=7.4, domain="skinning")
def copy_paste_weights(canvas: Canvas, time: float) -> None:
    """
    The average of some vertices is copied, and given to others.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    bones = BONE_COLOURS[[1, 2, 0]]
    source = sheet(left=22, top=52, right=162, bottom=206, columns=11, rows=12)
    target = sheet(left=254, top=52, right=394, bottom=206, columns=11, rows=12, wave=-6.0)
    across, down = source.places.T
    weights = np.column_stack([across, (1.0 - across) * down, (1.0 - across) * (1.0 - down)]) ** 1.9 + 1e-4
    weights /= weights.sum(axis=1, keepdims=True)

    # -- Dragging a box round the first ones
    corner, opposite = np.array([86.0, 90.0]), np.array([157.0, 150.0])
    drag = ease(time, start=0.5, length=0.8)
    is_copied = ((source.places > (0.45, 0.24)) & (source.places < (0.95, 0.68))).all(axis=1)
    average = weights[is_copied].mean(axis=0)
    canvas.mesh(
        mesh=source,
        colours=weights @ bones,
        selected=is_copied * ease(time, start=1.3, length=0.3),
    )

    # -- And round those to paste on to
    second, second_opposite = np.array([276.0, 80.0]), np.array([374.0, 178.0])
    second_drag = ease(time, start=3.1, length=0.9)
    is_pasted = ((target.places > (0.15, 0.2)) & (target.places < (0.85, 0.8))).all(axis=1)
    middle = (second + second_opposite) / 2
    distances = np.linalg.norm(target.points - middle, axis=1)
    paste = ease(time, start=5.0, length=0.7) * 90.0
    amounts = is_pasted * np.clip((paste - distances) / 16.0, 0.0, 1.0)
    canvas.mesh(
        mesh=target,
        colours=mix(np.tile(UNWEIGHTED, (len(distances), 1)), average @ bones, amounts),
        selected=is_pasted * ease(time, start=4.0, length=0.3),
    )
    canvas.circle(
        point=middle,
        radius=max(paste, 0.1),
        colour=average @ bones,
        opacity=pulse(time, 5.0, 0.7),
        width=2.5,
    )
    for first, last, amount, end in ((corner, opposite, drag, 1.35), (second, second_opposite, second_drag, 4.05)):
        if 0.0 < amount and time < end:
            reach = first + (last - first) * amount
            canvas.line(
                points=[first, (reach[0], first[1]), reach, (first[0], reach[1]), first],
                width=1.3,
                dashed=True,
            )

    # -- What was copied, as a bar for each bone
    grown = ease(time, start=2.1, length=0.6)
    glow = pulse(time, start=2.1, length=0.9) + pulse(time, start=4.5, length=0.6)
    canvas.box(
        area=(177, 82, 62, 92),
        colour=(0.10, 0.105, 0.12),
        edge=mix((0.25, 0.25, 0.28), canvas.colour, min(0.35 + glow, 1.0)),
        radius=6,
    )
    canvas.text(point=(208, 94), text="Copied", size=11, align="centre")
    for index, (share, colour) in enumerate(zip(average, bones)):
        height = 54 * share * grown / average.max()
        canvas.box(area=(186 + index * 16, 165 - 54, 12, 54), colour=(0.16, 0.165, 0.185), radius=2)
        canvas.box(area=(186 + index * 16, 165 - height, 12, height), colour=colour, radius=2)

    # -- The weights on their way there and back
    flights = (
        (source.points[is_copied], np.array([208.0, 140.0]), 1.65, weights[is_copied] @ bones),
        (np.tile([208.0, 140.0], (is_pasted.sum(), 1)), target.points[is_pasted], 4.5, average @ bones),
    )
    for starts, ends, begin, colours in flights:
        ends = np.broadcast_to(ends, starts.shape)
        colours = np.broadcast_to(colours, (len(starts), 3))
        for index, (first, last, colour) in enumerate(zip(starts, ends, colours)):
            along = ease(time, start=begin + 0.012 * (index % 13), length=0.55)
            if 0.0 < along < 1.0:
                point = first + (last - first) * along - np.array([0.0, 24.0 * np.sin(np.pi * along)])
                canvas.dot(point=point, radius=2.8, colour=colour)

    pointer = corner + (opposite - corner) * drag
    pointer = pointer + (second - opposite) * ease(time, start=2.3, length=0.7)
    pointer = pointer + (second_opposite - second) * second_drag
    canvas.cursor(point=pointer, opacity=1.0 - ease(time, start=5.0, length=0.4))
    if time < 2.7:
        canvas.caption(name="Copy", detail="the average of what is selected")
    else:
        canvas.caption(name="Paste", detail="onto every selected vertex", opacity=ease(time, 2.7, 0.4))


# -- Mirroring
# ----------------------------------------------------------------------------------------------------------------------
def arm_weights(places: np.ndarray) -> np.ndarray:
    """
    Gives the weights of the arm on the right of the picture, on a character.

    Args:
        places: The places of the character's mesh.

    Returns:
        The weight of each vertex.

    """
    x, y = places.T
    along = np.clip((x - 0.10) / 0.36, 0.0, 1.0)
    return along * along * (3.0 - 2.0 * along) * (y < -0.1)


# ----------------------------------------------------------------------------------------------------------------------
def mirrored_body(canvas: Canvas, mesh: Mesh, plane: float, spread: float, strength: float, height: float) -> None:
    """
    Draws a character while one side is given the weights of the other.

    Args:
        canvas: What to draw on.
        mesh: The character.
        plane: Where the mirror is, as its x.
        spread: How far the weights have got, from 0 to 1.
        strength: How much the mirror stands out, from 0 to 1.
        height: How tall the character is.

    """
    weights = arm_weights(places=mesh.places)
    mirrored = arm_weights(places=mesh.places * (-1.0, 1.0))
    distances = plane - mesh.points[:, 0]
    front = spread * height * 0.78
    amounts = (distances > 0.0) * np.clip((front - distances) / 12.0, 0.0, 1.0)
    canvas.mesh(mesh=mesh, colours=heat(weights + mirrored * amounts), radius=1.9)

    middle = mesh.points[:, 1].mean()
    top, bottom = middle - height * 0.62, middle + height * 0.62
    canvas.line(points=[(plane, top), (plane, bottom)], colour=canvas.colour, width=5.0, opacity=strength * 0.25)
    canvas.line(points=[(plane, top), (plane, bottom)], colour=mix(canvas.colour, WHITE, 0.4), width=1.6, dashed=True)
    shown = np.sin(np.pi * spread)
    if shown > 0.0:
        for side, opacity in ((-1.0, shown), (1.0, shown * 0.35)):
            x = plane + side * front
            canvas.line(points=[(x, top), (x, bottom)], width=1.4, opacity=opacity)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mirror_weights", seconds=6.0, domain="skinning")
def mirror_weights(canvas: Canvas, time: float) -> None:
    """
    The weights of one arm go across to the other.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = body(centre=(208, 141), size=148)
    spread = ease(time, start=1.3, length=1.9)
    mirrored_body(
        canvas=canvas,
        mesh=mesh,
        plane=208.0,
        spread=spread,
        strength=0.4 + pulse(time, 0.7, 1.0),
        height=148.0,
    )
    canvas.tag(point=(292, 122), text="arm_l", colour=canvas.colour)
    canvas.tag(
        point=(124, 122),
        text="arm_r",
        colour=mix((0.45, 0.45, 0.5), canvas.colour, ease(time, 2.4, 0.6)),
    )
    for index in range(3):
        along = (time * 0.9 + index / 3) % 1.0
        canvas.arrow(
            start=(258 - along * 80, 224),
            end=(238 - along * 80, 224),
            colour=canvas.colour,
            opacity=np.sin(np.pi * along) * pulse(time, 0.9, 2.8),
        )
    if time < 3.2:
        canvas.caption(name="Mirror Weights", detail="one side is copied to the other")
    else:
        canvas.caption(name="Mirror Weights", detail="bones are paired by name", opacity=ease(time, 3.2, 0.4))
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mirror_weights_space", seconds=9.9, domain="skinning")
def mirror_weights_space(canvas: Canvas, time: float) -> None:
    """
    The mirror in the middle of the scene, of the mesh, and of a chosen item.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index = min(int(time / 3.3), 2)
    since = time - index * 3.3

    # -- The character walks away from the middle of the scene for the last two
    shift = 92.0 * (ease(time, start=3.1, length=0.7))
    centre = 208.0 + shift
    mesh = body(centre=(centre, 122), size=122)

    ground = 192.0
    canvas.line(points=[(24, ground), (392, ground)], colour=GREY, width=1.0, opacity=0.6)
    for x in range(48, 393, 32):
        canvas.line(points=[(x, ground - 2), (x, ground + 2)], colour=GREY, width=1.0, opacity=0.5)
    canvas.dot(point=(208, ground), radius=3.4, colour=WHITE)
    canvas.text(
        point=(200, ground - 9),
        text="middle of the scene",
        colour=GREY,
        size=11,
        align="right",
        opacity=ease(time, 3.3, 0.5),
    )

    # -- Object is a bone which the user chose, here the hips
    plane = 208.0 if index == 0 else centre
    mirrored_body(
        canvas=canvas,
        mesh=mesh,
        plane=plane,
        spread=ease(since, start=1.0, length=1.3),
        strength=0.3 + pulse(since, 0.3, 1.0),
        height=122.0,
    )
    if index == 1:
        canvas.pen(colour=canvas.colour, width=1.3, opacity=0.8 * ease(since, 0.2, 0.4))
        left, top = mesh.points.min(axis=0) - 5
        right, bottom = mesh.points.max(axis=0) + 5
        canvas.painter.drawRoundedRect(QRectF(left, top, right - left, bottom - top), 4, 4)
    if index == 2:
        shown = ease(since, 0.1, 0.4)
        canvas.bone(
            start=(centre, 121),
            end=(centre, 121 - 34 * shown),
            colour=BONE_COLOURS[1],
            size=6.5,
            glow=pulse(since, 0.3, 1.0),
        )

    names = ("World", "Mesh", "Object")
    details = ("through the middle of the scene", "through the mesh itself", "through an item you choose")
    canvas.caption(name=names[index], detail=details[index])
    canvas.options(
        choices=list(zip(("space_global", "mesh", "space_object"), names)),
        active=[index],
        labels=True,
    )


# -- Seams
# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def neck_meshes() -> tuple[Mesh, Mesh]:
    """
    Makes the top of a body, and a head whose lower edge is in the same place as the
    upper edge of the body.

    Returns:
        The body, and the head.

    """
    def widths(down: np.ndarray, places: list[float], values: list[float]) -> np.ndarray:
        """
        Gives how wide a mesh is.

        Args:
            down: How far down each vertex is.
            places: Where the width is known, from 0 at the top to 1.
            values: How wide it is there.

        Returns:
            The width at each vertex.

        """
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(places, values)(down)

    chest = grid(
        columns=11,
        rows=9,
        shape=lambda u, v: (
            208 + (u * 2 - 1) * widths(v, [0.0, 0.2, 0.42, 0.65, 1.0], [36, 39, 74, 100, 106]),
            134 + v * 76 + 5 * (1 - (u * 2 - 1) ** 2) * (1 - v),
        ),
    )
    head = grid(
        columns=11,
        rows=10,
        shape=lambda u, v: (
            208 + (u * 2 - 1) * widths(v, [0.0, 0.1, 0.25, 0.48, 0.78, 0.9, 1.0], [17, 34, 46, 51, 43, 37, 36]),
            42 + v * 92 + 5 * (1 - (u * 2 - 1) ** 2) * v - 5 * (1 - (u * 2 - 1) ** 2) * (1 - v),
        ),
    )
    return chest, head


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="seam_copy", seconds=8.6, domain="skinning")
def seam_copy(canvas: Canvas, time: float) -> None:
    """
    A head which comes away from its body as it turns, until its edge has the weights of
    the body.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    chest, head = neck_meshes()
    copied = ease(time, start=3.9, length=0.7)
    angle = np.radians(27.0) * (
        np.sin(min(time / 2.6, 1.0) * 2.0 * np.pi)
        + np.sin(min(max((time - 5.0) / 2.8, 0.0), 1.0) * 2.0 * np.pi)
    )

    # -- The weight of the neck, which turns
    chest_weights = np.clip(1.0 - chest.places[:, 1] / 0.5, 0.0, 1.0) * 0.36
    is_edge = head.places[:, 1] > 0.999
    head_weights = np.where(is_edge, 1.0 - 0.64 * copied, 1.0)

    pivot = np.array([208.0, 150.0])
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    posed = [
        mesh.points + weights[:, np.newaxis] * ((mesh.points - pivot) @ turn + pivot - mesh.points)
        for mesh, weights in ((chest, chest_weights), (head, head_weights))
    ]
    upper = chest.places[:, 1] < 0.001
    chosen = ease(time, start=2.9, length=0.3) * (1.0 - ease(time, start=4.9, length=0.4))
    canvas.mesh(mesh=chest, points=posed[0], colours=heat(chest_weights), selected=upper * chosen)
    canvas.mesh(mesh=head, points=posed[1], colours=heat(head_weights))

    # -- Where the two have come apart
    gap = np.linalg.norm(posed[0][upper] - posed[1][is_edge], axis=1)
    for first, second, distance in zip(posed[0][upper], posed[1][is_edge], gap):
        canvas.line(points=[first, second], colour=(1.0, 0.25, 0.2), width=2.2, opacity=min(distance / 6.0, 1.0))
    for point, colour in zip(posed[0][upper], heat(chest_weights[upper])):
        ring = pulse(time, start=3.6, length=0.9)
        canvas.circle(point=point, radius=4 + 9 * ease(time, 3.6, 0.9), colour=canvas.colour, width=2.0, opacity=ring)

    canvas.text(point=(108, 158), text="body", colour=GREY, size=12, align="right")
    canvas.text(point=(292, 70), text="head", colour=GREY, size=12)
    if time < 2.8:
        canvas.caption(name="Copy Seam", detail="with different weights, the seam opens")
    elif time < 4.8:
        canvas.caption(name="Copy Seam", detail="give the edge of one to the other")
    else:
        canvas.caption(name="Copy Seam", detail="and it stays closed", opacity=ease(time, 4.8, 0.4))
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="seam_copy_tolerance", seconds=9.0, domain="skinning", fade=0.0)
def seam_copy_tolerance(canvas: Canvas, time: float) -> None:
    """
    The reach of each vertex on the edge of one mesh grows, until it takes in too much
    of the other.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    columns = 12
    across = np.linspace(0.0, 1.0, columns)
    gaps = 13.0 + 8.0 * np.sin(across * 11.0) * np.cos(across * 4.0)
    upper = grid(
        columns=columns,
        rows=3,
        shape=lambda u, v: (36 + u * 344, 46 + v * 46),
    )
    lower = grid(
        columns=columns,
        rows=4,
        shape=lambda u, v: (36 + u * 344, 92 + np.interp(u, across, gaps) * (1 - v) + v * 21 + v * 76),
    )
    weights = 0.5 - 0.5 * np.cos(across * 2.0 * np.pi * 1.5)

    # -- It grows in two steps, and then goes back
    small, right, large, last = 9.0, 23.0, 45.0, 9.0
    radius = small + (right - small) * ease(time, 2.0, 0.9) + (large - right) * ease(time, 4.9, 0.9)
    radius += (last - large) * ease(time, 8.0, 0.9)

    sources = upper.points[-columns:]
    distances = np.linalg.norm(lower.points[:, np.newaxis] - sources[np.newaxis], axis=2)
    nearest = distances.argmin(axis=1)
    reached = np.clip((radius - distances.min(axis=1)) / 1.5, 0.0, 1.0)

    canvas.mesh(mesh=upper, colours=heat(np.tile(weights, 3)), selected=np.repeat([0.0, 0.0, 1.0], columns), radius=3.2)
    canvas.mesh(mesh=lower, colours=mix(heat(np.zeros(len(reached))), heat(weights[nearest]), reached), radius=3.2)
    for point in sources:
        canvas.dot(point=point, radius=radius, colour=canvas.colour, opacity=0.13)
        canvas.circle(point=point, radius=radius, colour=canvas.colour, width=1.0, opacity=0.7)
    for point, source, amount in zip(lower.points, sources[nearest], reached):
        canvas.line(points=[source, source + (point - source) * amount], width=1.3, opacity=amount * 0.9)

    if time < 2.4 or time > 8.45:
        canvas.caption(name="Too small", detail="part of the seam is missed")
    elif time < 5.3:
        canvas.caption(name="Just right", detail="all of the seam, and nothing else")
    else:
        canvas.caption(name="Too large", detail="the row beside it changes as well")
    canvas.icon(point=(150, 217), name="tolerance", colour=canvas.colour)
    canvas.slider(area=(164, 207, 110, 19), amount=radius / 60.0, text="Tolerance")


# -- Selecting
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="select_drag", seconds=10.0, domain="selection")
def select_drag(canvas: Canvas, time: float) -> None:
    """
    A lasso which selects what can be seen, and a box which selects right through. The
    ball turns round after each to show its back.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    is_lasso = time < 5.0
    since = time % 5.0
    angle = 2.0 * np.pi * ease(since, start=2.3, length=2.2)
    centre, size = np.array([208.0, 114.0]), 80.0

    around, rows = 28, 15
    turn, down = (
        values.ravel()
        for values in np.meshgrid(np.arange(around) / around * 2.0 * np.pi, np.linspace(0.08, np.pi - 0.08, rows))
    )

    def seen(turned: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Works out where the vertices are in the picture.

        Args:
            turned: How far round the ball is.

        Returns:
            Where they are, and how near each is, which is more than 0 on the front.

        """
        x = np.sin(down) * np.sin(turn + turned)
        y, z = -np.cos(down), np.sin(down) * np.cos(turn + turned)

        # -- Looked at from a little above
        tilt = 0.32
        height, near = y * np.cos(tilt) + z * np.sin(tilt), z * np.cos(tilt) - y * np.sin(tilt)
        return np.column_stack([x, height]) * size + centre, near

    at_rest, near_at_rest = seen(turned=0.0)
    drag = ease(since, start=0.5, length=1.4)
    if is_lasso:
        lasso = curve(
            corners=[(176, 82), (214, 66), (254, 84), (262, 122), (228, 152), (188, 146), (160, 118), (176, 82)],
            count=70,
        )
        path = lasso[:max(int(len(lasso) * drag), 1)]
        region = canvas.polygon(points=lasso)
        inside = np.array(
            [
                region.containsPoint(QPointF(*point), Qt.OddEvenFill)
                for point in at_rest
            ],
        )
        is_selected = inside & (near_at_rest > 0.0)
    else:
        corner = np.array([164.0, 72.0])
        reach = corner + np.array([92.0, 78.0]) * drag
        path = np.array([corner, (reach[0], corner[1]), reach, (corner[0], reach[1]), corner])
        is_selected = ((at_rest > corner) & (at_rest < corner + (92, 78))).all(axis=1)

    shown = is_selected * ease(since, start=1.95, length=0.25)
    points, near = seen(turned=angle)
    first = (np.arange(rows - 1)[:, np.newaxis] * around + np.arange(around)).ravel()
    second = (np.arange(rows - 1)[:, np.newaxis] * around + (np.arange(around) + 1) % around).ravel()
    faces = np.column_stack([first, second, second + around, first + around])

    # -- The back, dimly, when it can be selected as well
    if not is_lasso:
        for point, depth, amount in zip(points, near, shown):
            if depth <= 0.0:
                canvas.dot(
                    point=point,
                    radius=1.8,
                    colour=mix(GREY, canvas.colour, amount),
                    opacity=0.35 + amount * 0.4,
                )

    for corners in faces:
        depth = near[corners].mean()
        if depth <= 0.0:
            continue
        amount = shown[corners].min()
        canvas.pen(colour=(0.40, 0.43, 0.50), width=0.6, opacity=0.8)
        canvas.painter.setBrush(
            qcolour(
                mix(np.array([0.20, 0.215, 0.25]) * (0.55 + depth * 0.65), canvas.colour, amount * 0.6),
                1.0 if is_lasso else 0.72,
            ),
        )
        canvas.painter.drawPolygon(canvas.polygon(points=points[corners]))
    for point, depth, amount in zip(points, near, shown):
        if depth > 0.0:
            canvas.dot(point=point, radius=2.0 + amount * 0.9, colour=mix(GREY, WHITE, amount))

    if 0.0 < drag and since < 2.05:
        canvas.fill(colour=canvas.colour, opacity=0.14)
        canvas.painter.drawPolygon(canvas.polygon(points=path))
        canvas.line(points=path, width=1.6, dashed=True)
    pointer = path[-1] if is_lasso else (reach if drag else corner)
    canvas.cursor(point=pointer, opacity=ease(since, 0.05, 0.3) - ease(since, 2.0, 0.3))

    if is_lasso:
        canvas.caption(name="Lasso", detail="only what can be seen" if since < 2.6 else "the back is not selected")
    else:
        canvas.caption(name="Box", detail="hidden vertices too" if since < 2.6 else "the back is selected as well")
    canvas.options(
        choices=[
            ("select_lasso", "Lasso"),
            ("select_box", "Box"),
            ("select_visible", "Seen"),
            ("select_through", "Hidden too"),
        ],
        active=[0, 2] if is_lasso else [1, 3],
        labels=True,
    )
