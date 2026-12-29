"""
The clips of the brush and the flood. The paint in them is worked out by the same code as
the tools use, dab by dab.
"""
import functools

import numpy as np
from PySide6.QtGui import QPen

from skinned_alive.extensions.libraries.plugins.painting import SMOOTH, PaintSettings, painted_values
from skinned_alive.extensions.tools.plugins.weight_brush import FALLOFFS, SPACING

from canvas import GREY, WHITE, Canvas, heat, mix, qcolour
from scenes import scene
from shapes import Mesh, curve, ease, grid_faces, neighbour_averages, path_point, pulse, sheet


# ----------------------------------------------------------------------------------------------------------------------
def stroke(
    mesh: Mesh,
    weights: np.ndarray,
    path: np.ndarray,
    radius: float,
    settings: PaintSettings,
    falloff: str = "smooth",
) -> np.ndarray:
    """
    Paints along a line.

    Args:
        mesh: The mesh.
        weights: The weights to begin with.
        path: The line, shape (N, 2).
        radius: The radius of the brush.
        settings: What the paint does.
        falloff: How the brush fades towards its edge.

    Returns:
        The weights before the first dab and after each, shape (dabs + 1, vertices).

    """
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    count = int(length / (radius * SPACING)) + 1
    averages = neighbour_averages(mesh=mesh)
    history = [weights]
    for along in np.linspace(0.0, 1.0, count):
        distances = np.linalg.norm(mesh.points - path_point(path=path, along=along), axis=1) / radius
        amounts = np.where(distances <= 1.0, FALLOFFS[falloff][1](np.minimum(distances, 1.0)), 0.0) * settings.strength
        if settings.mode == SMOOTH:
            weights = weights + amounts * (averages @ weights - weights)
        else:
            weights = painted_values(values=weights, amounts=amounts, settings=settings)
        history.append(weights)
    return np.array(history)


# ----------------------------------------------------------------------------------------------------------------------
def at(history: np.ndarray, along: float) -> np.ndarray:
    """
    Gives the weights part of the way through a stroke.

    Args:
        history: What stroke gave.
        along: How far through it is, from 0 to 1.

    Returns:
        The weights.

    """
    return history[round(along * (len(history) - 1))]


# -- The brush
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush_radius", seconds=5.0, domain="painting", fade=0.0)
def weight_brush_radius(canvas: Canvas, time: float) -> None:
    """
    The brush grows and shrinks over a sheet.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = sheet(left=28, top=46, right=388, bottom=196, columns=31, rows=14)
    size = 0.5 - 0.5 * np.cos(time / 5.0 * 2.0 * np.pi)
    radius = 18.0 + 56.0 * size
    centre = np.array([208.0 + 14.0 * np.sin(time / 5.0 * 2.0 * np.pi), 121.0])
    distances = np.linalg.norm(mesh.points - centre, axis=1) / radius
    weights = np.where(distances <= 1.0, FALLOFFS["smooth"][1](np.minimum(distances, 1.0)), 0.0)
    canvas.mesh(mesh=mesh, colours=heat(weights))
    canvas.brush(point=centre, radius=radius)

    edge = centre + np.array([np.cos(0.5), -np.sin(0.5)]) * radius
    canvas.line(points=[centre, edge], width=1.8, dashed=True)
    canvas.dot(point=centre, radius=3.4, colour=WHITE)
    canvas.dot(point=edge, radius=4.6, colour=(0.05, 0.05, 0.07))
    canvas.dot(point=edge, radius=3.6, colour=canvas.colour)

    canvas.caption(name="Radius", detail="how far the brush reaches")
    canvas.ramp()
    canvas.icon(point=(150, 217), name="brush_radius", colour=canvas.colour)
    canvas.slider(area=(164, 207, 110, 19), amount=0.12 + 0.82 * size, text=f"{radius / 12:.1f}")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush_falloff", seconds=10.0, domain="painting", fade=0.0)
def weight_brush_falloff(canvas: Canvas, time: float) -> None:
    """
    What one dab of each falloff leaves, as hills whose height is the strength.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    names = list(FALLOFFS)
    step = 10.0 / len(names)
    index = int(time / step) % len(names)
    changed = ease(time % step, start=0.0, length=0.55)

    count = 33
    x, y = (
        values.ravel()
        for values in np.meshgrid(np.linspace(-1.36, 1.36, count), np.linspace(-1.36, 1.36, count))
    )
    distances = np.hypot(x, y)

    # -- Those nearest the edge are moved on to it, and the next ones to just outside, so
    # -- that it is round
    moved = np.where(np.abs(distances - 1.0) < 0.043, 1.0, distances)
    moved = np.where((distances >= 1.043) & (distances < 1.13), 1.045, moved)
    x, y = (
        values * moved / np.maximum(distances, 1e-6)
        for values in (x, y)
    )
    distances = moved
    before, after = (
        np.where(distances <= 1.0, FALLOFFS[name][1](np.minimum(distances, 1.0)), 0.0)
        for name in (names[index - 1], names[index])
    )
    heights = before + (after - before) * changed

    # -- It turns as it changes, and by a quarter in all, after which the grid looks as it
    # -- did at the start
    turned = 0.35 + (index + ease(time % step, start=0.0, length=0.7)) / len(names) * np.pi / 2

    def seen(across: np.ndarray, along: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Works out where places are in the picture.

        Args:
            across: Their x.
            along: Their y.
            up: How high they are.

        Returns:
            Where they are, and how near each is.

        """
        side = across * np.cos(turned) - along * np.sin(turned)
        near = across * np.sin(turned) + along * np.cos(turned)
        return np.column_stack([208 + side * 102, 143 + near * 36 - up * 68]), near

    points, near = seen(across=x, along=y, up=heights)
    faces = grid_faces(columns=count, rows=count)
    colours = heat(heights[faces].mean(axis=1))
    for face in np.argsort(near[faces].mean(axis=1)):
        corners = faces[face]
        steepness = np.ptp(heights[corners])
        colour = mix(colours[face], (0.0, 0.0, 0.0), min(steepness * 0.9, 0.3))
        canvas.painter.setPen(QPen(qcolour(mix(colour, WHITE, 0.22)), 0.6))
        canvas.painter.setBrush(qcolour(colour))
        canvas.painter.drawPolygon(canvas.polygon(points=points[corners]))

    # -- The circle of the brush round the foot of it, of which only the front is seen
    around = np.linspace(0.0, 2.0 * np.pi, 121)
    ring, ring_near = seen(across=np.cos(around), along=np.sin(around), up=np.zeros(121))
    order = np.argsort(np.arctan2(ring_near, ring[:, 0] - 208))
    front = ring[order][ring_near[order] >= 0.0]
    canvas.line(points=front, colour=(0.0, 0.0, 0.0), width=3.6, opacity=0.5)
    canvas.line(points=front, colour=(1.0, 0.8, 0.0), width=2.0)

    details = {
        "constant": "the same all the way to the edge",
        "linear": "fades evenly",
        "smooth": "eases away at both ends",
        "soft": "stays strong for longer",
        "sharp": "fades sooner",
    }
    canvas.caption(name=FALLOFFS[names[index]][0], detail=details[names[index]])
    canvas.ramp()
    canvas.options(
        choices=[
            (f"falloff_{name}", FALLOFFS[name][0])
            for name in names
        ],
        active=[index],
    )


# -- What each mode is shown with: [the label, what it does, the settings]
MODES = (
    ("replace", "Replace", "moves towards the value", PaintSettings(mode="replace", strength=0.4, value=0.95)),
    ("add", "Add", "raises the weight", PaintSettings(mode="add", strength=0.35, value=0.45)),
    ("remove", "Remove", "lowers the weight", PaintSettings(mode="remove", strength=0.35, value=0.45)),
    ("scale", "Scale", "multiplies the weight", PaintSettings(mode="scale", strength=0.5, factor=0.4)),
    ("smooth", "Smooth", "evens it out", PaintSettings(mode="smooth", strength=1.0)),
)


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def mode_strokes() -> tuple[Mesh, np.ndarray, list[np.ndarray]]:
    """
    Paints the same stroke with each mode.

    Returns:
        The mesh, the line, and the weights through each stroke.

    """
    mesh = sheet(left=28, top=44, right=388, bottom=194, columns=31, rows=14)
    path = curve(corners=[(52, 158), (120, 92), (196, 138), (282, 148), (366, 82)])
    across, down = mesh.places.T
    even = 0.10 + 0.62 * across

    # -- Smoothing needs something rough
    rough = np.clip(even + np.random.default_rng(seed=4).uniform(-0.42, 0.42, len(across)), 0.0, 1.0)
    return mesh, path, [
        stroke(
            mesh=mesh,
            weights=rough if name == "smooth" else even,
            path=path,
            radius=36.0,
            settings=settings,
        )
        for name, _, _, settings in MODES
    ]


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush_modes", seconds=12.5, domain="painting", fade=0.0)
def weight_brush_modes(canvas: Canvas, time: float) -> None:
    """
    The same stroke with each mode.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index = min(int(time / 2.5), len(MODES) - 1)
    since = time - index * 2.5
    mesh, path, strokes = mode_strokes()
    along = ease(since, start=0.35, length=1.5)
    weights = at(history=strokes[index], along=along)

    # -- Back to how the next one starts
    following = strokes[(index + 1) % len(MODES)][0]
    weights = weights + (following - weights) * ease(since, start=2.2, length=0.3)
    canvas.mesh(mesh=mesh, colours=heat(weights))
    canvas.brush(
        point=path_point(path=path, along=along),
        radius=36.0,
        opacity=ease(since, 0.05, 0.25) - ease(since, 1.95, 0.25),
    )

    canvas.caption(name=MODES[index][1], detail=MODES[index][2])
    canvas.ramp()
    icons = ("paint_replace", "paint_add", "paint_remove", "paint_scale", "smooth")
    canvas.options(
        choices=[
            (icon, mode[1])
            for icon, mode in zip(icons, MODES)
        ],
        active=[index],
        labels=True,
    )


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def strength_strokes() -> tuple[list[Mesh], list[np.ndarray], list[np.ndarray]]:
    """
    Paints back and forth on two sheets, one with all of the strength.

    Returns:
        The meshes, the lines, and the weights through each stroke.

    """
    meshes, paths, strokes = [], [], []
    for left, strength in ((22.0, 1.0), (222.0, 0.05)):
        mesh = sheet(left=left, top=64, right=left + 172, bottom=196, columns=15, rows=12)
        path = np.array(
            [
                (left + (24 if index % 2 == 0 else 148), 130)
                for index in range(6)
            ],
            dtype=np.float64,
        )
        meshes.append(mesh)
        paths.append(path)
        strokes.append(
            stroke(
                mesh=mesh,
                weights=np.zeros(len(mesh.points)),
                path=path,
                radius=44.0,
                settings=PaintSettings(mode="replace", strength=strength, value=1.0),
            ),
        )
    return meshes, paths, strokes


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush_strength", seconds=7.6, domain="painting")
def weight_brush_strength(canvas: Canvas, time: float) -> None:
    """
    The same strokes with all of the strength, and with very little.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    along = min(max((time - 0.4) / 5.8, 0.0), 1.0)

    # -- Slowing down at each end, as a hand does
    pass_number = min(int(along * 5), 4)
    along = (pass_number + ease(along * 5 - pass_number)) / 5
    meshes, paths, strokes = strength_strokes()
    for mesh, path, history, label, amount in zip(meshes, paths, strokes, ("1.0", "0.05"), (1.0, 0.05)):
        weights = at(history=history, along=along)
        canvas.mesh(mesh=mesh, colours=heat(weights))
        canvas.brush(
            point=path_point(path=path, along=along),
            radius=44.0,
            opacity=ease(time, 0.05, 0.3) - ease(time, 6.3, 0.3),
        )
        left = mesh.points[:, 0].min()
        canvas.icon(point=(left + 10, 44), name="paint_strength", colour=canvas.colour)
        canvas.slider(area=(left + 24, 35, 66, 18), amount=amount, text=label)

        # -- How much there is now in the middle of the stroke
        middle = np.linalg.norm(mesh.points - (path[:, 0].mean(), 130.0), axis=1).argmin()
        canvas.box(area=(left + 4, 211, 164, 8), colour=(0.10, 0.105, 0.12), radius=4)
        if weights[middle] > 0.03:
            canvas.box(area=(left + 4, 211, 164 * weights[middle], 8), colour=heat(weights[middle]), radius=4)

    canvas.caption(name="Strength", detail="all at once, or building up")
    canvas.ramp()


# -- The values which Replace paints, from the top row to the bottom
VALUES = (0.25, 0.5, 0.75, 1.0)


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def value_strokes() -> tuple[Mesh, list[np.ndarray], list[np.ndarray]]:
    """
    Paints a row with each value, and then across them all with a factor.

    Returns:
        The mesh, and the line and the weights of each stroke.

    """
    mesh = sheet(left=28, top=48, right=388, bottom=196, columns=33, rows=16, wave=4.0)
    paths, strokes = [], []
    weights = np.zeros(len(mesh.points))
    for index, value in enumerate(VALUES):
        middle = 66.5 + index * 37.0
        paths.append(
            np.column_stack(
                [
                    np.linspace(28, 388, 40),
                    middle - np.sin((np.linspace(28, 388, 40) - 28) / 360 * 5.2 - 0.6) * 4.0,
                ],
            ),
        )
        strokes.append(
            stroke(
                mesh=mesh,
                weights=weights,
                path=paths[-1],
                radius=20.0,
                settings=PaintSettings(mode="replace", strength=1.0, value=value),
                falloff="constant",
            ),
        )
        weights = strokes[-1][-1]

    paths.append(np.array([(208.0, 40.0), (208.0, 204.0)]))
    history = stroke(
        mesh=mesh,
        weights=weights,
        path=paths[-1],
        radius=52.0,
        settings=PaintSettings(mode="scale", strength=1.0, factor=0.5),
        falloff="constant",
    )

    # -- One pass halves it, however many dabs there are
    strokes.append(np.maximum(history, weights * 0.5))
    return mesh, paths, strokes


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush_value", seconds=8.6, domain="painting")
def weight_brush_value(canvas: Canvas, time: float) -> None:
    """
    A row painted with each value, and then halved with a factor.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh, paths, strokes = value_strokes()
    starts = [0.3, 1.5, 2.7, 3.9, 5.6]
    lengths = [1.0, 1.0, 1.0, 1.0, 1.5]
    index = max(int(np.searchsorted(starts, time)) - 1, 0)
    along = ease(time, start=starts[index], length=lengths[index])
    is_factor = index == 4
    canvas.mesh(mesh=mesh, colours=heat(at(history=strokes[index], along=along)), radius=2.7)
    radius = 52.0 if is_factor else 20.0
    canvas.brush(
        point=path_point(path=paths[index], along=along),
        radius=radius,
        opacity=ease(time, starts[index] - 0.05, 0.15) - ease(time, starts[index] + lengths[index], 0.2),
    )

    if is_factor:
        canvas.caption(name="Factor", detail="Scale multiplies by it")
        canvas.slider(area=(164, 207, 88, 19), amount=0.5, text="0.5")
    else:
        canvas.caption(name="Value", detail="Replace paints it")
        earlier = VALUES[index - 1] if index else VALUES[0]
        value = earlier + (VALUES[index] - earlier) * ease(time, starts[index] - 0.05, 0.2)
        canvas.slider(area=(164, 207, 88, 19), amount=value, text=f"{value:.2f}")
    canvas.icon(point=(150, 217), name="paint_scale" if is_factor else "paint_replace", colour=canvas.colour)
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush_reach", seconds=10.4, domain="painting", fade=0.0)
def weight_brush_reach(canvas: Canvas, time: float) -> None:
    """
    An arm in front of a body, cut through and seen from the side, and what the brush
    paints of them with each setting.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    step = 2.6
    index = min(int(time / step), 3)
    changed = ease(time - index * step, start=0.0, length=0.5)
    canvas.ramp()

    # -- The arm is a ring, and the body is the top of a much larger one
    turn = np.arange(36) / 36 * 2.0 * np.pi
    arm = np.column_stack([208 + 44 * np.sin(turn), 112 - 33 * np.cos(turn)])
    arm_faces_up = np.cos(turn) > 0.02
    xs = np.linspace(48, 368, 37)
    back = np.column_stack([xs, 178 + ((xs - 208) / 160) ** 2 * 16])
    is_covered = np.abs(xs - 208) < 45

    # -- [the arm, the body] for each setting
    chosen = (np.sin(turn) > 0.18) & arm_faces_up
    allowed = (
        (arm_faces_up, ~is_covered),
        (chosen, np.zeros(37, dtype=bool)),
        (arm_faces_up, np.ones(37, dtype=bool)),
        (np.ones(36, dtype=bool), np.ones(37, dtype=bool)),
    )
    centre = np.array([208.0 + 34.0 * np.sin(time / 10.4 * 8.0 * np.pi), 124.0])
    radius = 70.0

    # -- Where the eye can see to
    eye = np.array([208.0, 42.0])
    for x in np.linspace(76, 340, 12):
        end = 178 + ((x - 208) / 160) ** 2 * 16
        if abs(x - 208) < 44:
            end = 112 - 33 * np.sqrt(1.0 - ((x - 208) / 44) ** 2)
        canvas.line(points=[(x, 52), (x, end - 5)], colour=GREY, width=0.8, opacity=0.4, dashed=True)
    canvas.icon(point=eye, name="eye", colour=WHITE, size=18)

    canvas.fill(colour=(0.145, 0.15, 0.175))
    canvas.painter.drawPolygon(canvas.polygon(points=[*back, (368, 200), (48, 200)]))
    canvas.painter.drawPolygon(canvas.polygon(points=arm))
    for number, (points, is_closed) in enumerate(((arm, True), (back, False))):
        distances = np.linalg.norm(points - centre, axis=1) / radius
        falloff = np.where(distances <= 1.0, FALLOFFS["soft"][1](np.minimum(distances, 1.0)), 0.0)
        before, after = allowed[index - 1][number], allowed[index][number]
        weights = falloff * (before + (after.astype(np.float64) - before) * changed)
        colours = heat(weights)

        following = np.roll(points, -1, axis=0) if is_closed else points[1:]
        for first, second, colour in zip(points, following, colours):
            canvas.line(points=[first, second], colour=mix(colour, (0.3, 0.32, 0.4), 0.25), width=4.0)
        for vertex, (point, colour) in enumerate(zip(points, colours)):
            canvas.dot(point=point, radius=3.3, colour=colour)
            if number == 0 and chosen[vertex]:
                shown = changed if index == 1 else (1.0 - changed if index == 2 else 0.0)
                canvas.circle(point=point, radius=5.2, width=1.3, opacity=shown)
    canvas.brush(point=centre, radius=radius)
    canvas.text(point=(140, 104), text="arm", colour=GREY, size=12, align="right")
    canvas.text(point=(54, 166), text="body", colour=GREY, size=12)

    names = ("Seen", "Selected Only", "Reach Hidden", "Back Faces")
    details = (
        "paints only what you can see",
        "keeps to what is selected",
        "also paints what is behind",
        "also paints what faces away",
    )
    canvas.caption(name=names[index], detail=details[index])
    canvas.options(
        choices=list(zip(("eye", "vertices", "reach_hidden", "back_faces"), names)),
        active=[2, 3] if index == 3 else [index],
        labels=True,
    )


# -- The flood
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_flood", seconds=6.6, domain="painting")
def weight_flood(canvas: Canvas, time: float) -> None:
    """
    Every selected vertex is painted at once, three times over.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = sheet(left=28, top=46, right=388, bottom=194, columns=31, rows=14)
    offsets = mesh.points - (208.0, 120.0)
    turn = np.arctan2(offsets[:, 1], offsets[:, 0])
    edge = 1.0 + 0.16 * np.sin(turn * 3 + 0.6) + 0.10 * np.sin(turn * 2)
    is_selected = np.hypot(offsets[:, 0] / 122.0, offsets[:, 1] / 56.0) < edge

    presses = (1.1, 2.4, 3.7)
    settings = PaintSettings(mode="add", strength=1.0, value=0.33)
    weights = np.zeros(len(turn))
    flash = 0.0
    for press in presses:
        after = painted_values(values=weights, amounts=is_selected.astype(np.float64), settings=settings)
        weights = weights + (after - weights) * ease(time, start=press + 0.08, length=0.35)
        flash = max(flash, pulse(time, start=press + 0.05, length=0.6))
    colours = heat(weights)
    canvas.mesh(
        mesh=mesh,
        colours=mix(colours, WHITE, is_selected * flash * 0.25),
        selected=is_selected * ease(time, start=0.2, length=0.4),
    )

    # -- The button, which goes down with each press
    pressed = max(
        pulse(time, start=press - 0.1, length=0.35)
        for press in presses
    )
    canvas.box(
        area=(190, 203 + pressed * 1.5, 36, 25),
        colour=mix((0.24, 0.24, 0.24), canvas.colour, 0.25 + pressed * 0.6),
        edge=canvas.colour,
    )
    canvas.icon(point=(208, 215.5 + pressed * 1.5), name="flood", colour=mix(canvas.colour, WHITE, 0.3 + pressed * 0.7))
    since = min(
        time - press if time > press else time + 10.0
        for press in presses
    )
    canvas.cursor(point=(214, 217), click=since / 0.5, opacity=ease(time, 0.5, 0.3) - ease(time, 4.6, 0.4))
    canvas.caption(name="Flood", detail="paints every selected vertex at once")
    canvas.ramp()
