"""
The clips of the tools which work through the thickness of a mesh, drawn as a cut through a
thick sheet.
"""
import numpy as np

from canvas import GREY, WHITE, Canvas, heat, mix
from scenes import scene
from shapes import curve, ease, part, path_point, pulse

COUNT = 13
THICKNESS = 44.0

# -- The colours the lines of the depth have in the viewport
FOUND = np.array([0.45, 0.9, 0.45])
MISSED = np.array([1.0, 0.55, 0.15])


# ----------------------------------------------------------------------------------------------------------------------
def cut(lift: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Gives a cut through a thick sheet, which is outside on top.

    Args:
        lift: How far up to move it.

    Returns:
        The points along the outside, along the inside and half way through, and the way
        from the inside to the outside at each.

    """
    path = curve(corners=[(62.0, 168.0), (132.0, 104.0), (208.0, 90.0), (284.0, 104.0), (354.0, 168.0)])
    middle = np.array(
        [
            path_point(path=path, along=along)
            for along in np.linspace(0.0, 1.0, COUNT)
        ],
    ) - (0.0, lift)
    along = np.gradient(middle, axis=0)
    normals = np.column_stack([along[:, 1], -along[:, 0]])
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    return middle + normals * THICKNESS / 2, middle - normals * THICKNESS / 2, middle, normals


# ----------------------------------------------------------------------------------------------------------------------
def draw_row(canvas: Canvas, points: np.ndarray, colours: np.ndarray, opacity: float = 1.0, width: float = 3.0) -> None:
    """
    Draws the edges and the vertices along one side.

    Args:
        canvas: What to draw on.
        points: The points.
        colours: The colour of each.
        opacity: How solid it is.
        width: How thick the edges are.

    """
    for index in range(len(points) - 1):
        canvas.line(
            points=points[index:index + 2],
            colour=mix(colours[index], colours[index + 1], 0.5) * 0.8,
            width=width,
            opacity=opacity,
        )
    for point, colour in zip(points, colours):
        canvas.dot(point=point, radius=4.0, colour=colour, opacity=opacity)


# ----------------------------------------------------------------------------------------------------------------------
def draw_rim(canvas: Canvas, outer: np.ndarray, inner: np.ndarray, colours: np.ndarray, opacity: float = 1.0) -> None:
    """
    Draws the two ends, which join the sides.

    Args:
        canvas: What to draw on.
        outer: The points of the outside.
        inner: The points of the inside.
        colours: The colour of each end.
        opacity: How solid it is.

    """
    for index, colour in zip((0, -1), colours):
        canvas.line(points=[outer[index], inner[index]], colour=colour * 0.8, width=3.0, opacity=opacity)


# ----------------------------------------------------------------------------------------------------------------------
def side_weights() -> tuple[np.ndarray, np.ndarray]:
    """
    Gives weights for the two sides which are not alike.

    Returns:
        Those of the outside and those of the inside.

    """
    along = np.linspace(0.0, 1.0, COUNT)
    return np.clip(1.25 - along * 1.35, 0.0, 1.0), np.clip(0.72 - along * 1.3, 0.0, 1.0)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="match_sides", seconds=7.0, domain="skinning")
def match_sides(canvas: Canvas, time: float) -> None:
    """
    The two sides of a sheet have other weights, and are given the same.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    outer, inner, _, _ = cut()
    above, below = side_weights()
    matched = ease(time, start=2.4, length=1.0)
    middle = (above + below) / 2
    above, below = above + (middle - above) * matched, below + (middle - below) * matched
    for index in range(COUNT):
        shown = pulse(time, start=1.5 + index * 0.05, length=1.6)
        canvas.line(points=[outer[index], inner[index]], width=1.6, opacity=shown)
    draw_rim(canvas=canvas, outer=outer, inner=inner, colours=heat(((above + below) / 2)[[0, -1]]))
    draw_row(canvas=canvas, points=outer, colours=heat(above))
    draw_row(canvas=canvas, points=inner, colours=heat(below))
    canvas.text(point=(208, 52), text="outside", colour=GREY, align="centre")
    canvas.text(point=(208, 130), text="inside", colour=GREY, align="centre")
    canvas.button(point=(208, 212), name="match_sides", presses=(1.4,), time=time)
    if time < 3.2:
        canvas.caption(name="Match Sides", detail="averages what is opposite")
    else:
        canvas.caption(name="Match Sides", detail="and they move together", opacity=ease(time, 3.2, 0.4))
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="match_sides_direction", seconds=9.0, domain="skinning", fade=0.0)
def match_sides_direction(canvas: Canvas, time: float) -> None:
    """
    The sides are matched in each of the three ways.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, along = part(time=time, length=3.0, count=3)
    since = along * 3.0
    outer, inner, _, normals = cut()
    above, below = side_weights()
    wanted = ((above + below) / 2, above, below)[index]
    amount = ease(since, start=0.9, length=0.7) * (1.0 - ease(since, start=2.7, length=0.28))
    above, below = above + (wanted - above) * amount, below + (wanted - below) * amount
    draw_rim(canvas=canvas, outer=outer, inner=inner, colours=heat(((above + below) / 2)[[0, -1]]))
    draw_row(canvas=canvas, points=outer, colours=heat(above))
    draw_row(canvas=canvas, points=inner, colours=heat(below))
    shown = pulse(since, start=0.4, length=1.6)
    for number in range(1, COUNT, 2):
        top, bottom = outer[number] - normals[number] * 8, inner[number] + normals[number] * 8
        middle = (top + bottom) / 2
        if index in (0, 1):
            canvas.arrow(start=top, end=middle if index == 0 else bottom, opacity=shown)
        if index in (0, 2):
            canvas.arrow(start=bottom, end=middle if index == 0 else top, opacity=shown)
    name, detail = (
        ("Average", "both sides give half"),
        ("Outer To Inner", "the outside stays as it is"),
        ("Inner To Outer", "the inside stays as it is"),
    )[index]
    canvas.caption(name=name, detail=detail)
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="thickness_depth", seconds=7.0, domain="skinning", fade=0.0)
def thickness_depth(canvas: Canvas, time: float) -> None:
    """
    The lines go further through as the depth is raised, until they reach the other side.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    outer, inner, _, normals = cut()
    raised = ease(time, start=0.8, length=2.4) - ease(time, start=5.0, length=1.6)
    depth = 0.3 + 1.7 * raised
    grey = np.tile([0.42, 0.45, 0.54], (COUNT, 1))
    draw_rim(canvas=canvas, outer=outer, inner=inner, colours=grey[:2])
    draw_row(canvas=canvas, points=outer, colours=grey)
    draw_row(canvas=canvas, points=inner, colours=grey)
    colour = FOUND if depth >= 1.0 else MISSED
    for points, sign in ((outer, -1.0), (inner, 1.0)):
        starts = (points[:-1] + points[1:]) / 2
        ways = (normals[:-1] + normals[1:]) / 2 * sign

        # -- Beside each other rather than on top, so that both can be seen
        starts = starts + np.column_stack([-ways[:, 1], ways[:, 0]]) * 4.0
        for start, way in zip(starts, ways):
            canvas.line(points=[start, start + way * THICKNESS * min(depth, 1.0)], colour=colour, width=2.0)

    # -- From the middle of the rim it goes along the sheet, where nothing is opposite
    for index, side in ((0, 1), (-1, -2)):
        start = (outer[index] + inner[index]) / 2
        way = (outer[side] + inner[side]) / 2 - start
        way = way / np.linalg.norm(way)
        canvas.line(points=[start, start + way * THICKNESS * depth], colour=MISSED, width=2.0)
    canvas.slider(area=(153, 203, 110, 19), amount=0.15 + 0.55 * raised, text=f"{depth:.2f}")
    if depth >= 1.0:
        canvas.caption(name="Thickness Depth", detail="green reaches the other side")
    else:
        canvas.caption(name="Thickness Depth", detail="orange finds nothing")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mid_surface", seconds=11.0, domain="creation")
def mid_surface(canvas: Canvas, time: float) -> None:
    """
    A sheet is made half way through, painted, and its weights are given to both sides.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    outer, inner, middle, _ = cut()
    above, below = side_weights()
    average = (above + below) / 2
    made = ease(time, start=1.3, length=1.0)
    hidden = ease(time, start=2.3, length=0.5) - ease(time, start=6.6, length=0.5)

    # -- A brush goes along it
    stroke = ease(time, start=3.8, length=2.0)
    along = np.linspace(0.0, 1.0, COUNT)
    painted = np.exp(-((along - 0.6) / 0.24) ** 2)
    weights = average + (painted - average) * np.clip((stroke * 1.2 - along) / 0.2, 0.0, 1.0)
    copied = ease(time, start=7.8, length=0.9)
    above, below = above + (weights - above) * copied, below + (weights - below) * copied

    opacity = 1.0 - 0.88 * hidden
    draw_rim(
        canvas=canvas,
        outer=outer,
        inner=inner,
        colours=heat(((above + below) / 2)[[0, -1]]),
        opacity=opacity,
    )
    draw_row(canvas=canvas, points=outer, colours=heat(above), opacity=opacity)
    draw_row(canvas=canvas, points=inner, colours=heat(below), opacity=opacity)
    if made > 0.0:
        shown = min(made * 2.0, 1.0)
        for side in (outer, inner):
            draw_row(
                canvas=canvas,
                points=side + (middle - side) * made,
                colours=heat(weights),
                opacity=shown if side is outer else shown * (1.0 - made),
                width=4.0,
            )
    for index in range(COUNT):
        sent = pulse(time, start=7.5 + index * 0.03, length=1.0)
        for side in (outer, inner):
            canvas.arrow(start=middle[index], end=middle[index] + (side[index] - middle[index]) * 0.75, opacity=sent)
    if 3.6 < time < 6.0:
        point = middle[0] + (middle[-1] - middle[0]) * stroke
        point = np.array([point[0], np.interp(point[0], middle[:, 0], middle[:, 1])])
        canvas.circle(point=point, radius=17.0, colour=WHITE, width=1.8)
    if time < 6.8:
        canvas.button(point=(208, 212), name="mid_surface", presses=(1.0,), time=time)
    else:
        canvas.button(point=(208, 212), name="mid_surface_copy_back", presses=(7.4,), time=time)
    if time < 3.4:
        canvas.caption(name="Create Mid Surface", detail="half way through")
    elif time < 6.6:
        canvas.caption(name="Mid Surface", detail="paint just the one")
    else:
        canvas.caption(name="Copy Back", detail="and both sides get it")
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mid_surface_topology", seconds=6.4, domain="creation", fade=0.0)
def mid_surface_topology(canvas: Canvas, time: float) -> None:
    """
    The mid surface has as many vertices as the side it is made from.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, along = part(time=time, length=3.2, count=2)
    since = along * 3.2
    outer, inner, middle, _ = cut()

    # -- The inside has half as many
    keep = np.arange(0, COUNT, 2)
    grey = np.tile([0.42, 0.45, 0.54], (COUNT, 1))
    side, wanted = ((outer, middle), (inner[keep], middle[keep]))[index]
    for number, points in enumerate((outer, inner[keep])):
        colours = grey if number != index else np.tile(mix(canvas.colour, WHITE, 0.2), (COUNT, 1))
        draw_row(canvas=canvas, points=points, colours=colours[:len(points)])
    draw_rim(canvas=canvas, outer=outer, inner=inner, colours=grey[:2])
    moved = ease(since, start=0.6, length=0.9)
    shown = min(moved * 3.0, 1.0) * (1.0 - ease(since, start=2.9, length=0.28))
    draw_row(
        canvas=canvas,
        points=side + (wanted - side) * moved,
        colours=np.tile(WHITE, (len(side), 1)),
        opacity=shown,
        width=4.0,
    )
    if index == 0:
        canvas.caption(name="Outer Side", detail="has the polygons of the outside")
    else:
        canvas.caption(name="Inner Side", detail="has the polygons of the inside")
