"""
The clips of the tools which make things: bones, transforms, copies and skins.
"""
import functools

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt

from skinned_alive.extensions.tools.plugins.create_skin.drawing import INSIDE_COLOUR, SURFACE_COLOUR

from canvas import BONE_COLOURS, GREY, WHITE, Canvas, mix
from scenes import scene
from shapes import Mesh, body, body_distance, curve, ease, part, path_point, pulse, tube
from skinning_scenes import SPINE, UNWEIGHTED, spine_mesh
from transform_scenes import SKIN, tail
from view import AXIS_COLOURS

# -- The bones of a character: the ends of each, where 1 is how tall it is. Those of the
# -- arms and legs are on the right, and are there on the left as well.
MIDDLE_BONES = np.array(
    [
        [(0.0, 0.0), (0.0, -0.18)],
        [(0.0, -0.18), (0.0, -0.36)],
        [(0.0, -0.43), (0.0, -0.68)],
    ],
)
SIDE_BONES = np.array(
    [
        [(0.13, -0.325), (0.33, -0.30)],
        [(0.33, -0.30), (0.62, -0.26)],
        [(0.088, 0.03), (0.125, 0.24)],
        [(0.125, 0.24), (0.14, 0.46)],
    ],
)
CHARACTER_BONES = np.concatenate([MIDDLE_BONES, SIDE_BONES, SIDE_BONES * (-1.0, 1.0)])

# -- Which of BONE_COLOURS each of those is, so that none is beside its own
CHARACTER_COLOURS = BONE_COLOURS[[3, 0, 2, 1, 4, 1, 4, 1, 4, 1, 4]]


# ----------------------------------------------------------------------------------------------------------------------
def bone_shares(points: np.ndarray, bones: np.ndarray, stiffness: float = 4.0) -> np.ndarray:
    """
    Shares each place between bones, by how near it is to each.

    Args:
        points: The places, shape (N, 2).
        bones: The ends of each bone, shape (B, 2, 2).
        stiffness: How quickly a bone gives way to the next.

    Returns:
        The weights, shape (N, B).

    """
    distances = []
    for start, end in bones:
        line = end - start
        along = np.clip((points - start) @ line / (line @ line), 0.0, 1.0)
        distances.append(np.linalg.norm(points - start - along[:, np.newaxis] * line, axis=1))
    size = np.ptp(points, axis=0).max()
    shares = (np.column_stack(distances) / size + 0.012) ** -stiffness
    return shares / shares.sum(axis=1, keepdims=True)


# -- Bones
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="bone_creation", seconds=9.0, domain="creation")
def bone_creation(canvas: Canvas, time: float) -> None:
    """
    A bone is made in the middle of some vertices, and then one is deleted.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.5, count=2)
    mesh = spine_mesh()
    joints = np.array(
        [
            path_point(path=SPINE, along=along)
            for along in (0.04, 0.32, 0.62, 0.97)
        ],
    ) + (0.0, 8.0)
    points = mesh.points + (0.0, 8.0)
    if index == 0:
        is_ring = np.abs(mesh.places[:, 0] - 0.615) < 0.03
        made = ease(since, start=1.7, length=0.6)
        chosen = is_ring * ease(since, start=0.4, length=0.4)
        canvas.mesh(mesh=mesh, points=points, colours=np.tile(SKIN, (len(points), 1)), selected=chosen, radius=2.4)
        for point in points[is_ring]:
            gathered = ease(since, start=1.2, length=0.6)
            if 0.0 < gathered < 1.0:
                canvas.dot(point=point + (joints[2] - point) * gathered, radius=2.6, colour=canvas.colour)
        canvas.bone(start=joints[0], end=joints[1], colour=BONE_COLOURS[0])
        canvas.bone(
            start=joints[1],
            end=joints[1] + (joints[2] - joints[1]) * max(made, 0.35),
            colour=BONE_COLOURS[1],
        )
        if made > 0.0:
            canvas.bone(
                start=joints[2],
                end=joints[2] + (joints[3] - joints[2]) * made * 0.6,
                colour=BONE_COLOURS[2],
                size=6.0 * made + 0.5,
                glow=pulse(since, start=1.7, length=1.0),
            )
        canvas.caption(name="Create Bone", detail="in the middle of the vertices")
        return

    given = ease(since, start=1.3, length=1.1)
    shares = bone_shares(points=points, bones=np.stack([joints[:-1], joints[1:]], axis=1), stiffness=5.0)
    after = np.column_stack([shares[:, 0] + shares[:, 1], np.zeros(len(points)), shares[:, 2]])
    canvas.mesh(mesh=mesh, points=points, colours=(shares + (after - shares) * given) @ BONE_COLOURS[:3], radius=2.4)
    canvas.bone(start=joints[0], end=joints[1] + (joints[2] - joints[1]) * given, colour=BONE_COLOURS[0])
    canvas.painter.setOpacity(1.0 - given)
    canvas.bone(
        start=joints[1],
        end=joints[2],
        colour=BONE_COLOURS[1],
        glow=pulse(since, start=0.6, length=0.8),
    )
    canvas.painter.setOpacity(1.0)
    canvas.bone(start=joints[2], end=joints[3], colour=BONE_COLOURS[2])
    for step in range(10):
        along = ease(since, start=1.2 + step * 0.05, length=0.6)
        if 0.0 < along < 1.0:
            start = joints[1] + (joints[2] - joints[1]) * (step / 9)
            point = start + (joints[0] - start) * along - (0.0, 26.0 * np.sin(np.pi * along))
            canvas.dot(point=point, radius=3.0, colour=BONE_COLOURS[1])
    canvas.caption(name="Delete Bone", detail="its weight goes to the bone above")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="build_chain", seconds=8.0, domain="creation")
def build_chain(canvas: Canvas, time: float) -> None:
    """
    Each click places a bone, and the axes are lined up at the end.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh, joints = tail()
    canvas.mesh(mesh=mesh, colours=np.tile(SKIN, (len(mesh.points), 1)), radius=2.0)
    clicks = [
        0.7 + index * 0.95
        for index in range(5)
    ]
    placed = sum(
        time >= click
        for click in clicks
    )

    # -- Where the mouse is, on its way from one to the next
    spot = joints[0] + (-26.0, 34.0)
    for joint, click in zip(joints, clicks):
        spot = spot + (joint - spot) * ease(time, start=click - 0.6, length=0.55)
    for index in range(placed):
        end = joints[index + 1] if index + 1 < placed else spot
        glow = pulse(time, start=clicks[index], length=0.7)
        if index + 1 < 5:
            canvas.bone(start=joints[index], end=end, colour=BONE_COLOURS[index % 5], glow=glow)
        else:
            canvas.bone(start=joints[4], end=joints[4] + (20, -12), colour=BONE_COLOURS[4], glow=glow)

    finished = ease(time, start=5.4, length=0.5)
    lines = np.diff(joints, axis=0)
    lines = np.append(lines, lines[-1:], axis=0)
    for joint, line in zip(joints, lines):
        ahead = line / np.linalg.norm(line)
        canvas.arrow(
            start=joint,
            end=joint + np.array([ahead[1], -ahead[0]]) * 22 * finished,
            colour=AXIS_COLOURS[1],
            opacity=finished,
        )
        canvas.arrow(start=joint, end=joint + ahead * 28 * finished, colour=AXIS_COLOURS[0], opacity=finished)
    since = min(
        time - click if time > click else 10.0
        for click in clicks
    )
    canvas.cursor(point=spot, click=since / 0.5, opacity=1.0 - ease(time, 5.2, 0.4))
    if time < 5.0:
        canvas.mouse(point=(392, 206), button="left", amount=0.35 + 0.65 * (since < 0.3))
        canvas.caption(name="Build Chain", detail="click to place each bone")
    else:
        canvas.mouse(point=(392, 206), button="right", amount=1.0 - ease(time, 5.5, 0.6) * 0.6)
        canvas.caption(name="Build Chain", detail="finish, and the bones are aligned")


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def placement_side() -> tuple[Mesh, np.ndarray, np.ndarray]:
    """
    Makes a limb seen from the side, and finds where the way the camera looks goes in
    and out of it.

    Returns:
        The mesh, the places on it which are clicked, and where each line goes in and
        out, shape (4, 2, 2).

    """
    path = curve(corners=[(236, 62), (290, 96), (252, 136), (316, 180)])
    mesh = tube(path=path, widths=(24.0, 24.0), columns=21, rows=6)
    points = mesh.points.reshape(6, 21, 2)
    outline = Canvas.polygon(points=[*points[0], *points[-1][::-1]])
    eye = np.array([46.0, 116.0])
    crossings = []
    for height in (72.0, 102.0, 136.0, 166.0):
        ends = np.array([eye, eye + (np.array([270.0, height]) - eye) * 1.5])
        line = eye + (ends[1] - eye) * np.linspace(0.0, 1.0, 1200)[:, np.newaxis]
        inside = np.array(
            [
                outline.containsPoint(QPointF(*point), Qt.OddEvenFill)
                for point in line
            ],
        )
        first = int(np.argmax(inside))
        crossings.append([line[first], line[first + int(np.argmin(inside[first:])) - 1]])
    return mesh, eye, np.array(crossings)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="build_chain_placement", seconds=9.0, domain="creation", fade=0.3)
def build_chain_placement(canvas: Canvas, time: float) -> None:
    """
    Where the bones of each click go, seen from the side of the camera.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.5, count=2)
    mesh, eye, crossings = placement_side()
    canvas.mesh(mesh=mesh, colours=np.tile(SKIN * 1.1, (len(mesh.points), 1)), radius=2.2)
    fade = 1.0 - ease(since, start=4.15, length=0.3)

    plane = 262.0
    if index == 0:
        canvas.line(points=[(plane, 32), (plane, 200)], colour=canvas.colour, width=5.0, opacity=0.25 * fade)
        canvas.line(points=[(plane, 32), (plane, 200)], colour=canvas.colour, width=1.6, opacity=fade, dashed=True)
        canvas.text(point=(plane + 40, 44), text="middle of the view", colour=canvas.colour, opacity=fade)

    spots = []
    for number, (entry, leave) in enumerate(crossings):
        reached = ease(since, start=0.4 + number * 0.6, length=0.5)
        spot = (entry + leave) / 2
        if index == 0:
            spot = eye + (entry - eye) * (plane - eye[0]) / (entry[0] - eye[0])
        spots.append(spot)
        end = leave if index == 1 else spot
        canvas.line(points=[eye, eye + (end - eye) * reached], colour=GREY, width=1.2, opacity=0.8 * fade, dashed=True)
        if index == 1 and reached >= 1.0:
            canvas.line(points=[entry, leave], colour=WHITE, width=2.0, opacity=0.8 * fade)
            for point in (entry, leave):
                canvas.dot(point=point, radius=3.0, colour=WHITE, opacity=fade)
    canvas.painter.setOpacity(fade)
    for number, spot in enumerate(spots):
        if since > 0.9 + number * 0.6:
            following = spots[number + 1] if number < 3 and since > 1.5 + number * 0.6 else spot + (4, 14)
            canvas.bone(
                start=spot,
                end=following,
                colour=BONE_COLOURS[number],
                size=5.5,
                glow=pulse(since, start=0.9 + number * 0.6, length=0.6),
            )
    canvas.painter.setOpacity(1.0)
    canvas.icon(point=eye - (6, 0), name="eye", size=24)
    canvas.text(point=eye + (-6, 20), text="camera", colour=GREY, align="centre")
    names = ("View Plane", "Center of Geometry")
    details = ("all as far as the middle of the view", "half way through the mesh")
    canvas.caption(name=names[index], detail=details[index])
    canvas.options(
        choices=list(zip(("place_view_plane", "place_centre_of_geometry"), names)),
        active=[index],
        labels=True,
    )


# ----------------------------------------------------------------------------------------------------------------------
def draw_transform(canvas: Canvas, point: np.ndarray, size: float = 20.0, opacity: float = 1.0) -> None:
    """
    Draws a transform as the three lines of its axes.

    Args:
        canvas: What to draw on.
        point: Where it is.
        size: How long they are.
        opacity: How solid it is.

    """
    if opacity <= 0.0:
        return
    for way, colour in zip(((1.0, 0.18), (0.0, -1.0), (-0.62, 0.5)), AXIS_COLOURS):
        canvas.line(points=[point, point + np.array(way) * size], colour=colour, width=2.8, opacity=opacity)
    canvas.dot(point=point, radius=3.6, colour=WHITE, opacity=opacity)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="transform_creation", seconds=8.4, domain="creation")
def transform_creation(canvas: Canvas, time: float) -> None:
    """
    A transform is made in the middle of a selection, and then one is deleted.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.2, count=2)
    if index == 0:
        places = np.array([(108.0, 78.0), (296.0, 66.0), (322.0, 164.0), (122.0, 178.0)])
        middle = places.mean(axis=0)
        gathered = ease(since, start=1.0, length=0.8)
        made = ease(since, start=1.6, length=0.5)
        for place, colour in zip(places, BONE_COLOURS):
            canvas.line(points=[place, place + (middle - place) * gathered], colour=colour, width=1.6, dashed=True)
            canvas.box(area=(place[0] - 14, place[1] - 14, 28, 28), colour=colour * 0.7, edge=colour)
            canvas.circle(point=place, radius=24, colour=WHITE, width=1.4, opacity=ease(since, 0.3, 0.4) * 0.8)
        burst = pulse(since, start=1.6, length=1.0)
        canvas.circle(point=middle, radius=10 + 34 * ease(since, 1.6, 1.0), colour=canvas.colour, opacity=burst)
        draw_transform(canvas=canvas, point=middle, size=34 * made, opacity=made)
        canvas.caption(name="Create Transform", detail="in the middle of what is selected")
        return

    top, gone = np.array([208.0, 58.0]), np.array([208.0, 118.0])
    below = np.array([(112.0, 184.0), (208.0, 192.0), (304.0, 184.0)])
    deleted = ease(since, start=1.3, length=0.9)
    canvas.line(points=[top, gone], colour=GREY, width=2.0, opacity=1.0 - deleted)
    for place, colour in zip(below, BONE_COLOURS):
        start = gone + (top - gone) * deleted
        canvas.line(points=[start, place], colour=mix(GREY, canvas.colour, deleted), width=2.0)
        canvas.box(area=(place[0] - 13, place[1] - 13, 26, 26), colour=colour * 0.7, edge=colour)
    draw_transform(canvas=canvas, point=top)
    canvas.circle(point=gone, radius=26, colour=(1.0, 0.35, 0.3), width=2.0, opacity=pulse(since, 0.5, 1.3))
    draw_transform(canvas=canvas, point=gone, size=20 * (1.0 - deleted), opacity=1.0 - deleted)
    canvas.text(point=top + (24, -8), text="parent", colour=GREY)
    canvas.caption(name="Delete Transforms", detail="what is below stays in its place")


# -- Copies
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="duplicate_bones", seconds=7.4, domain="creation")
def duplicate_bones(canvas: Canvas, time: float) -> None:
    """
    A chain is copied, and the copy goes to the other side.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    centre, size = np.array([208.0, 141.0]), 146.0
    mesh = body(centre=tuple(centre), size=size)
    canvas.mesh(mesh=mesh, colours=np.tile(SKIN, (len(mesh.points), 1)), radius=1.7)
    for start, end in MIDDLE_BONES[:2]:
        canvas.bone(start=start * size + centre, end=end * size + centre, colour=GREY * np.ones(3), size=4.6)

    # -- The arm, a hand with two fingers, and where the copy has got to
    chain = np.array(
        [
            [(0.13, -0.325), (0.33, -0.30)],
            [(0.33, -0.30), (0.54, -0.27)],
            [(0.54, -0.27), (0.66, -0.285)],
            [(0.54, -0.27), (0.65, -0.225)],
        ],
    )
    amount = ease(time, start=1.9, length=1.5)
    flip = float(np.cos(np.pi * amount))
    for number, (start, end) in enumerate(chain):
        glow = pulse(time, start=0.5 + number * 0.18, length=0.7)
        canvas.bone(start=start * size + centre, end=end * size + centre, colour=canvas.colour, size=5.0, glow=glow)
    if amount > 0.0:
        for number, (start, end) in enumerate(chain):
            canvas.bone(
                start=start * (flip, 1.0) * size + centre,
                end=end * (flip, 1.0) * size + centre,
                colour=BONE_COLOURS[1],
                size=5.0,
                glow=pulse(time, start=3.4 + number * 0.12, length=0.7),
            )
    canvas.line(
        points=[(208, 30), (208, 216)],
        colour=mix(canvas.colour, WHITE, 0.4),
        opacity=pulse(time, 1.4, 2.6),
        dashed=True,
    )
    canvas.tag(point=(300, 128), text="arm_l", colour=canvas.colour)
    canvas.tag(point=(116, 128), text="arm_r", colour=BONE_COLOURS[1], opacity=ease(time, 3.4, 0.5))
    if time < 1.8:
        canvas.caption(name="Duplicate Bones", detail="the whole chain below")
    else:
        canvas.caption(name="Duplicate Bones", detail="mirrored, and named for the other side")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="duplicate_mesh", seconds=7.6, domain="creation")
def duplicate_mesh(canvas: Canvas, time: float) -> None:
    """
    A copy of a posed mesh is made at rest with no skin, and the first one is hidden.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    copied = ease(time, start=1.0, length=1.3)
    hidden = ease(time, start=2.3, length=0.5)

    # -- Shown again, and hidden again
    hidden -= ease(time, start=4.2, length=0.4) - ease(time, start=5.7, length=0.4)
    rest = tube(path=np.array([(0.0, 150.0), (0.0, 0.0)]), widths=(24.0, 18.0), columns=16, rows=7)
    along = 1.0 - rest.points[:, 1] / 150.0
    angles = np.clip((along - 0.35) / 0.3, 0.0, 1.0) * np.radians(62.0)
    pivot = np.array([0.0, 75.0])
    offsets = rest.points - pivot
    posed = np.column_stack(
        [
            offsets[:, 0] * np.cos(angles) - offsets[:, 1] * np.sin(angles),
            offsets[:, 0] * np.sin(angles) + offsets[:, 1] * np.cos(angles),
        ],
    ) + pivot

    source, copy = np.array([104.0, 48.0]), np.array([306.0, 48.0])
    shares = np.column_stack([1.0 - np.clip((along - 0.35) / 0.3, 0, 1), np.clip((along - 0.35) / 0.3, 0, 1)])
    canvas.painter.setOpacity(1.0 - 0.86 * hidden)
    canvas.mesh(mesh=rest, points=posed + source, colours=shares @ BONE_COLOURS[[0, 1]], radius=2.5)
    canvas.bone(start=source + (0, 146), end=source + (0, 77), colour=BONE_COLOURS[0])
    canvas.bone(start=source + (0, 77), end=source + (62, 44), colour=BONE_COLOURS[1])
    canvas.painter.setOpacity(1.0)
    if copied > 0.0:
        points = posed + (rest.points - posed) * copied + source + (copy - source) * copied
        colours = mix(shares @ BONE_COLOURS[[0, 1]], (0.62, 0.64, 0.70), copied)
        canvas.painter.setOpacity(min(copied * 2.0, 1.0))
        canvas.mesh(mesh=rest, points=points, colours=colours, radius=2.5)
        canvas.painter.setOpacity(1.0)
    canvas.icon(point=(104, 217), name="eye_off" if hidden > 0.5 else "eye", colour=canvas.colour, size=18)
    canvas.text(point=(120, 217), text="source", colour=GREY)
    canvas.text(point=(306, 217), text="copy, with no skin", colour=GREY, align="centre", opacity=ease(time, 2.0, 0.4))
    if time < 4.0:
        canvas.caption(name="Duplicate Mesh", detail="a copy as it is at rest")
    else:
        canvas.caption(name="Show Source", detail="shows and hides the first one")


# -- Skins
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="create_skin", seconds=7.4, domain="creation")
def create_skin(canvas: Canvas, time: float) -> None:
    """
    The bones of a character are given its mesh, from the hips outwards.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    centre, size = np.array([208.0, 143.0]), 152.0
    mesh = body(centre=tuple(centre), size=size)
    shares = bone_shares(points=mesh.places, bones=CHARACTER_BONES)
    spread = ease(time, start=2.3, length=2.2) * 1.0
    far = np.linalg.norm(mesh.places, axis=1)
    amounts = np.clip((spread - far) / 0.08, 0.0, 1.0)
    colours = mix(np.tile(UNWEIGHTED, (len(far), 1)), shares @ CHARACTER_COLOURS, amounts)
    front = np.exp(-((far - spread) / 0.035) ** 2) * (0.0 < spread < 1.0)
    canvas.mesh(mesh=mesh, colours=mix(colours, WHITE, front * 0.6), radius=2.0, surface=0.55)
    for number, ((start, end), colour) in enumerate(zip(CHARACTER_BONES, CHARACTER_COLOURS)):
        begins = 0.4 + np.linalg.norm(start) * 2.2
        grown = ease(time, start=begins, length=0.45)
        if grown > 0.0:
            canvas.bone(
                start=start * size + centre,
                end=(start + (end - start) * grown) * size + centre,
                colour=colour,
                size=4.6,
                glow=pulse(time, start=begins, length=0.6),
            )
    if time < 2.2:
        canvas.caption(name="Create Skin", detail="choose the bones and a mesh")
    else:
        canvas.caption(name="Create Skin", detail="every vertex is given its first weights")


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def voxels(size: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Fills the character with cells.

    Args:
        size: How wide a cell is, where 1 is how tall the character is.

    Returns:
        The middle of each cell, and whether it is inside rather than on the surface.

    """
    count = int(0.76 / size) + 1
    xs, ys = np.arange(-count, count + 1) * size, np.arange(-count, count + 1) * size - 0.1
    across, down = np.meshgrid(xs, ys)
    distances = body_distance(points=np.column_stack([across.ravel(), down.ravel()])).reshape(across.shape)
    is_filled = distances < size * 0.5
    padded = np.pad(is_filled, 1)
    is_inside = is_filled & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return np.column_stack([across[is_filled], down[is_filled]]), is_inside[is_filled]


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="create_skin_voxels", seconds=8.0, domain="creation", fade=0.0)
def create_skin_voxels(canvas: Canvas, time: float) -> None:
    """
    Large cells join the legs, and smaller ones do not.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.0, count=2)
    centre, size = np.array([208.0, 148.0]), 138.0
    mesh = body(centre=tuple(centre), size=size)
    canvas.mesh(mesh=mesh, colours=np.tile(SKIN, (len(mesh.points), 1)), radius=1.2, surface=0.8)

    cell = (0.15, 0.034)[index]
    places, is_inside = voxels(size=cell)
    front = ease(since, start=0.1, length=1.0) * 1.5
    leaving = ease(since, start=3.65, length=0.35)
    for place, inside in zip(places, is_inside):
        shown = np.clip((front - (place[1] + 0.8)) / 0.2, 0.0, 1.0) * (1.0 - leaving)
        if shown <= 0.0:
            continue
        colour = (INSIDE_COLOUR if inside else SURFACE_COLOUR)[:3]
        width = cell * size * (0.55 + 0.45 * shown) - 0.8
        x, y = place * size + centre
        canvas.fill(colour=colour, opacity=0.5 * shown)
        canvas.painter.drawRect(QRectF(x - width / 2, y - width / 2, width, width))
        canvas.pen(colour=colour, width=0.8, opacity=shown)
        canvas.painter.drawRect(QRectF(x - width / 2, y - width / 2, width, width))
    ring = ease(since, start=1.4, length=0.4) - leaving
    canvas.circle(
        point=centre + np.array([0.0, 0.21]) * size,
        radius=23.0 + 3.0 * pulse(since, 1.4, 0.6),
        colour=(1.0, 0.82, 0.25) if index == 0 else BONE_COLOURS[4],
        width=2.4,
        opacity=ring,
    )
    details = ("large cells join the legs", "a higher resolution keeps them apart")
    canvas.caption(name="Show Voxels", detail=details[index])
    canvas.icon(point=(56, 206), name="voxels", colour=canvas.colour)
    change = ease(since, start=0.0, length=0.4)
    amount = 0.25 + 0.5 * (change if index == 1 else 1.0 - change)
    canvas.slider(area=(70, 197, 78, 18), amount=amount, text="Resolution")
    for x, label, colour in ((300, "surface", SURFACE_COLOUR), (300, "inside", INSIDE_COLOUR)):
        y = 197 if label == "surface" else 213
        canvas.box(area=(x, y - 4, 8, 8), colour=colour[:3], radius=1)
        canvas.text(point=(x + 14, y), text=label, colour=GREY)
