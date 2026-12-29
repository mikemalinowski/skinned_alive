"""
The rest of the clips about weights, and those of the brush and of selecting which show
the whole of the tool.
"""
import functools

import numpy as np
from PySide6.QtCore import QPointF, Qt

from skinned_alive.extensions.drawables.plugins.mesh_bones_per_vertex import BonesPerVertexDraw
from skinned_alive.extensions.drawables.plugins.mesh_locked_vertices import MeshLockedVerticesDrawable
from skinned_alive.extensions.libraries.plugins.painting import PaintSettings, gradient_shares
from skinned_alive.ui.widgets.supporting import theme

from canvas import BONE_COLOURS, GREY, WHITE, Canvas, heat, mix, rgb
from painting_scenes import at, stroke
from scenes import scene
from shapes import Mesh, curve, ease, neighbour_averages, part, path_point, pulse, sheet, swung, tube
from skinning_scenes import SPINE, UNWEIGHTED, spine_mesh


# ----------------------------------------------------------------------------------------------------------------------
def default_colour(drawable: type) -> np.ndarray:
    """
    Gives the colour something is drawn in, as the preferences have it to begin with.

    Args:
        drawable: What draws it, which has one preference for a colour.

    Returns:
        The colour.

    """
    return next(
        np.array(preference.default_value[:3])
        for preference in drawable.preferences
        if "colour" in preference.preference_id
    )


LOCKED_COLOUR = default_colour(drawable=MeshLockedVerticesDrawable)
OVER_COLOUR = default_colour(drawable=BonesPerVertexDraw)

# -- Enough for a vertex with too many bones
MANY_COLOURS = np.vstack([BONE_COLOURS, rgb(theme.VIEWPORT_CONTENT), rgb(theme.VIEWPORT_STYLE)])


# ----------------------------------------------------------------------------------------------------------------------
def blob(mesh: Mesh, centre: tuple, radii: tuple) -> np.ndarray:
    """
    Picks the vertices in an uneven patch.

    Args:
        mesh: The mesh.
        centre: The middle of the patch.
        radii: How far it goes across and down.

    Returns:
        Whether each vertex is in it.

    """
    offsets = (mesh.points - centre) / radii
    turn = np.arctan2(offsets[:, 1], offsets[:, 0])
    return np.hypot(*offsets.T) < 1.0 + 0.14 * np.sin(turn * 3 + 0.6) + 0.08 * np.sin(turn * 2)


# -- Bones and skins
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="add_all_bones_to_all_skins", seconds=6.4, domain="skinning")
def add_all_bones_to_all_skins(canvas: Canvas, time: float) -> None:
    """
    A table of which skin uses which bone is filled in.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    uses = np.array([(1, 1, 1, 0, 0, 0, 0), (0, 0, 1, 1, 1, 0, 0), (0, 0, 0, 0, 1, 1, 1)], dtype=bool)
    columns, rows = 176.0 + np.arange(7) * 32.0, 88.0 + np.arange(3) * 46.0
    for number, (x, colour) in enumerate(zip(columns, MANY_COLOURS)):
        canvas.bone(start=(x - 7, 62), end=(x + 9, 44), colour=colour, size=5.0)
    for row, (y, name) in enumerate(zip(rows, ("Body", "Shirt", "Boots"))):
        canvas.box(area=(20, y - 19, 376, 38), colour=(0.10, 0.105, 0.12), radius=6)

        # -- A little mesh, whose weights stay as they are
        patch = sheet(left=30, top=y - 13, right=88, bottom=y + 13, columns=9, rows=4, wave=2.0)
        across = patch.places[:, 0]
        used = np.flatnonzero(uses[row])
        shares = gradient_shares(places=across, bone_count=3, curve="smooth")
        canvas.mesh(mesh=patch, colours=shares @ MANY_COLOURS[used], radius=1.8)
        canvas.text(point=(100, y), text=name, size=12)
        for column, x in enumerate(columns):
            if uses[row, column]:
                canvas.dot(point=(x, y), radius=8.0, colour=MANY_COLOURS[column])
                continue
            begins = 1.6 + column * 0.13 + row * 0.22
            added = ease(time, start=begins, length=0.35)
            canvas.circle(point=(x, y), radius=8.0, colour=GREY, width=1.0, opacity=0.35 * (1.0 - added))
            if added > 0.0:
                glow = pulse(time, start=begins, length=0.6)
                canvas.dot(point=(x, y), radius=8.0 * added, colour=(0.16, 0.17, 0.2))
                canvas.circle(point=(x, y), radius=8.0 * added + 4 * glow, colour=MANY_COLOURS[column], width=2.0)
                canvas.text(point=(x, y), text="0", colour=MANY_COLOURS[column], align="centre", opacity=added)
    if time < 3.3:
        canvas.caption(name="Add All Bones", detail="every skin can use every bone")
    else:
        canvas.caption(name="Add All Bones", detail="with no weight, so no mesh changes", opacity=ease(time, 3.3, 0.4))


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="move_weights_to_bone", seconds=7.2, domain="skinning")
def move_weights_to_bone(canvas: Canvas, time: float) -> None:
    """
    The weights of two bones go to a third, and the last keeps its own.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    weights = np.array([0.15, 0.3, 0.2, 0.35])
    colours = np.vstack([rgb(theme.VIEWPORT_CONTENT), BONE_COLOURS[1:4]])
    is_source = np.array([False, True, True, False])
    moved = ease(time, start=2.8, length=1.2)
    now = np.where(is_source, weights * (1.0 - moved), weights)
    now[0] += weights[is_source].sum() * moved

    left, bottom, height = 36.0, 168.0, 140.0
    canvas.box(area=(20, 42, 190, 156), colour=(0.10, 0.105, 0.12), radius=6)
    for number, (value, colour) in enumerate(zip(now, colours)):
        x = left + number * 42.0
        canvas.box(area=(x, bottom - 118, 30, 118), colour=(0.15, 0.155, 0.175), radius=2)
        if value > 0.004:
            canvas.box(area=(x, bottom - value * height, 30, value * height), colour=colour, radius=2)
        canvas.text(point=(x + 15, bottom - 108), text=f"{value:.2f}", align="centre")
        if is_source[number]:
            along = ease(time, start=2.6 + 0.2 * number, length=0.9)
            if 0.0 < along < 1.0:
                point = np.array([x + 15 - number * 42.0 * along, bottom - 40 - 40 * np.sin(np.pi * along)])
                canvas.dot(point=point, radius=5.0, colour=colour)
    canvas.text(point=(left + 15, 181), text="to", align="centre", opacity=ease(time, start=0.4, length=0.4))
    for number in np.flatnonzero(is_source):
        canvas.text(
            point=(left + number * 42.0 + 15, 181),
            text="from",
            align="centre",
            opacity=ease(time, start=1.5, length=0.4),
        )

    mesh = sheet(left=232, top=52, right=394, bottom=192, columns=13, rows=12)
    shares = gradient_shares(places=mesh.places[:, 0], bone_count=4, curve="smooth")
    taken = shares[:, is_source] * moved
    shares[:, is_source] -= taken
    shares[:, 0] += taken.sum(axis=1)
    canvas.mesh(mesh=mesh, colours=shares @ colours, radius=2.4)
    if time < 1.4:
        canvas.caption(name="Move To Bone", detail="set the bone to receive the weight")
    elif time < 2.6:
        canvas.caption(name="Move To Bone", detail="select the bones to take it from")
    else:
        canvas.caption(name="Move To Bone", detail="the other bones keep their own")
    canvas.icon(point=(170, 217), name="weights_to_bone", colour=canvas.colour)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="bone_limit", seconds=7.6, domain="skinning")
def bone_limit(canvas: Canvas, time: float) -> None:
    """
    The smallest weights of a vertex are taken off, and shared between the rest.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    weights = np.array([0.31, 0.22, 0.16, 0.12, 0.08, 0.07, 0.04])
    limit = 4
    taken = ease(time, start=1.9, length=0.6)
    shared = ease(time, start=2.7, length=0.8)
    kept = np.where(np.arange(7) < limit, weights, 0.0)
    now = np.where(np.arange(7) < limit, weights + (kept / kept.sum() - weights) * shared, weights * (1.0 - taken))

    left, bottom, height = 34.0, 178.0, 300.0
    canvas.box(area=(20, 42, 190, 156), colour=(0.10, 0.105, 0.12), radius=6)
    for number, (value, colour) in enumerate(zip(now, MANY_COLOURS)):
        x = left + number * 24.0
        canvas.box(area=(x, bottom - 118, 17, 118), colour=(0.15, 0.155, 0.175), radius=2)
        if value > 0.004:
            canvas.box(area=(x, bottom - value * height, 17, value * height), colour=colour, radius=2)
        if number >= limit:
            warning = pulse(time, start=0.8, length=1.4)
            canvas.box(area=(x - 2, bottom - 120, 21, 122), colour=OVER_COLOUR, opacity=0.25 * warning, radius=3)
            along = ease(time, start=2.1 + 0.1 * (number - limit), length=0.8)
            if 0.0 < along < 1.0:
                aim_at = left + (number - limit + 0.5) * 24.0 + 8
                point = np.array([x + 8 + (aim_at - x - 8) * along, bottom - 30 - 74 * np.sin(np.pi * along)])
                canvas.dot(point=point, radius=5.0, colour=colour)
    edge = left + limit * 24.0 - 3.5
    canvas.line(points=[(edge, 48), (edge, 180)], colour=canvas.colour, width=1.8, dashed=True)
    canvas.text(point=(115, 189), text="one vertex", colour=GREY, align="centre")

    mesh = sheet(left=232, top=52, right=394, bottom=192, columns=13, rows=12)
    is_over = blob(mesh=mesh, centre=(300, 116), radii=(44, 36))
    shares = gradient_shares(places=mesh.places[:, 0], bone_count=3, curve="smooth")
    canvas.mesh(mesh=mesh, colours=shares @ BONE_COLOURS[:3], radius=2.4)
    distances = np.linalg.norm(mesh.points - (300, 116), axis=1)
    for point, distance in zip(mesh.points[is_over], distances[is_over]):
        shown = 1.0 - ease(time, start=2.0 + distance / 90.0, length=0.35)
        if shown > 0.0:
            canvas.dot(point=point, radius=4.2, colour=OVER_COLOUR, opacity=shown)
    if time < 1.8:
        canvas.caption(name="Bone Limit", detail="some vertices have too many bones")
    else:
        canvas.caption(name="Bone Limit", detail="the smallest are shared between the rest")
    canvas.icon(point=(170, 217), name="bone_limit", colour=canvas.colour)
    canvas.slider(area=(184, 207, 56, 19), amount=0.5, text=str(limit))


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="optimise_skin", seconds=8.6, domain="skinning")
def optimise_skin(canvas: Canvas, time: float) -> None:
    """
    Each bone is moved in turn, and those which hardly move the vertex lose their weight.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    weights = np.array([0.55, 0.36, 0.06, 0.03])
    threshold = 0.1
    is_kept = weights >= threshold
    removed = ease(time, start=6.0, length=0.6)
    now = np.where(is_kept, weights * (1.0 + (1.0 / weights[is_kept].sum() - 1.0) * removed), weights)

    # -- A vertex goes this far with a bone which has all of the weight
    bone_x, vertex_x, reach = 40.0, 150.0, 230.0
    edge = vertex_x + threshold * reach
    canvas.text(point=(bone_x, 48), text="bone", colour=GREY, align="centre")
    canvas.text(point=(vertex_x, 48), text="vertex", colour=GREY, align="centre")
    for number, (weight, colour) in enumerate(zip(now, MANY_COLOURS)):
        y = 74.0 + number * 33.0
        opacity = 1.0 if is_kept[number] else 1.0 - removed
        start = 0.5 + number * 1.25
        moved = ease(time, start=start, length=0.45) - ease(time, start=start + 0.75, length=0.35)
        measured = ease(time, start=start, length=0.45)
        canvas.box(area=(20, y - 13, 376, 26), colour=(0.10, 0.105, 0.12), radius=5)
        canvas.line(points=[(bone_x, y), (bone_x + 70, y)], colour=GREY, width=1.0, opacity=0.5 * opacity, dashed=True)
        canvas.dot(point=(bone_x + 70 * moved, y), radius=7.0, colour=colour, opacity=opacity)
        end = vertex_x + weight * reach
        if measured > 0.0:
            canvas.line(
                points=[(vertex_x, y), (vertex_x + weight * reach * measured, y)],
                colour=colour,
                width=4.0,
                opacity=opacity,
            )
            canvas.text(
                point=(max(end, edge) + 10, y),
                text=f"{weight:.2f}",
                colour=WHITE if is_kept[number] else OVER_COLOUR,
                opacity=opacity * measured,
            )
        canvas.dot(point=(vertex_x + weight * reach * moved, y), radius=4.0, colour=WHITE, opacity=opacity)
    canvas.line(points=[(edge, 58), (edge, 190)], colour=canvas.colour, width=1.8, dashed=True)

    if time < 5.6:
        canvas.caption(name="Optimise Skin", detail="how far does the vertex go with each bone?")
    else:
        canvas.caption(name="Optimise Skin", detail="those under the threshold lose their weight")
    canvas.icon(point=(170, 217), name="optimise_skin", colour=canvas.colour)
    canvas.slider(area=(184, 207, 56, 19), amount=0.5, text=f"{threshold:.2f}")


# -- Copying from another mesh
# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def sleeve_meshes() -> tuple[Mesh, Mesh, np.ndarray, np.ndarray]:
    """
    Makes an arm and a sleeve round part of it.

    Returns:
        The arm, the sleeve, the weights of the arm, and those the sleeve is given.

    """
    path = np.array([(34.0, 128.0), (382.0, 128.0)])
    arm = tube(path=path, widths=(24.0, 17.0), columns=30, rows=6)
    sleeve = tube(path=np.array([(84.0, 128.0), (318.0, 128.0)]), widths=(37.0, 31.0), columns=22, rows=7)
    along = np.clip((arm.points[:, 0] - 170.0) / 76.0, 0.0, 1.0)
    weights = along * along * (3.0 - 2.0 * along)
    nearest = np.linalg.norm(sleeve.points[:, np.newaxis] - arm.points[np.newaxis], axis=2).argmin(axis=1)
    return arm, sleeve, weights, weights[nearest]


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="copy_weights_to_target_vertices", seconds=8.8, domain="skinning")
def copy_weights_to_target_vertices(canvas: Canvas, time: float) -> None:
    """
    An arm comes out of its sleeve as it bends, until the sleeve has its weights.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    arm, sleeve, weights, given = sleeve_meshes()
    pivot = np.array([208.0, 128.0])
    first = np.sin(np.pi * np.clip((time - 0.3) / 2.4, 0.0, 1.0)) ** 2
    second = np.sin(np.pi * np.clip((time - 5.6) / 2.7, 0.0, 1.0)) ** 2
    angle = 40.0 * (first + second)
    copied = ease(time, start=3.8, length=1.0) * 1.12
    amounts = np.clip((copied - sleeve.places[:, 0]) / 0.12, 0.0, 1.0)

    def posed(mesh: Mesh, values: np.ndarray) -> np.ndarray:
        """
        Bends a mesh at the elbow.

        Args:
            mesh: The mesh.
            values: How much of the bend each vertex has.

        Returns:
            Where the vertices are.

        """
        moved = swung(points=mesh.points, pivot=pivot, degrees=angle)
        return mesh.points + values[:, np.newaxis] * (moved - mesh.points) + (0.0, 26.0 * angle / 40.0)

    chosen = ease(time, start=2.9, length=0.4) * (1.0 - ease(time, start=5.0, length=0.4))
    arm_points, sleeve_points = posed(mesh=arm, values=weights), posed(mesh=sleeve, values=given * amounts)
    canvas.painter.setOpacity(0.8)
    canvas.mesh(
        mesh=sleeve,
        points=sleeve_points,
        colours=mix(np.tile(UNWEIGHTED * 1.4, (len(given), 1)), heat(given), amounts),
        selected=np.full(len(given), chosen),
        radius=2.4,
    )
    canvas.painter.setOpacity(1.0)
    canvas.mesh(mesh=arm, points=arm_points, colours=heat(weights), radius=2.4, surface=0.6)
    nearest = np.linalg.norm(sleeve.points[:, np.newaxis] - arm.points[np.newaxis], axis=2).argmin(axis=1)
    for index in np.flatnonzero((sleeve.places[:, 1] < 0.01) | (sleeve.places[:, 1] > 0.99)):
        shown = pulse(time, start=3.7 + sleeve.places[index, 0] * 0.9, length=0.5)
        canvas.line(points=[arm_points[nearest[index]], sleeve_points[index]], width=1.8, opacity=shown)
    if time < 2.8:
        canvas.caption(name="Copy From", detail="a sleeve with no weights stays behind")
    elif time < 5.4:
        canvas.caption(name="Copy From", detail="take those of the closest place")
    else:
        canvas.caption(name="Copy From", detail="and it follows the arm")
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="copy_weights_to_target_vertices_method", seconds=9.6, domain="skinning", fade=0.0)
def copy_weights_method(canvas: Canvas, time: float) -> None:
    """
    A vertex moves over another mesh, and takes its weights in each of the ways.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, _ = part(time=time, length=3.2, count=3)
    corners = np.array(
        [
            (60, 62), (134, 50), (214, 60), (292, 48), (362, 64),
            (96, 124), (178, 116), (256, 126), (330, 114),
            (56, 184), (140, 188), (216, 180), (296, 190), (366, 178),
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            (0, 1, 5), (1, 6, 5), (1, 2, 6), (2, 7, 6), (2, 3, 7), (3, 8, 7), (3, 4, 8),
            (0, 5, 9), (5, 10, 9), (5, 6, 10), (6, 11, 10), (6, 7, 11), (7, 12, 11), (7, 8, 12),
            (8, 13, 12), (4, 13, 8),
        ],
    )
    colours = BONE_COLOURS[[0, 1, 2, 3, 0, 2, 3, 4, 1, 1, 4, 0, 2, 3]]
    turn = time / 3.2 * 2.0 * np.pi
    spot = np.array([208.0 + 104.0 * np.sin(turn), 118.0 + 34.0 * np.sin(turn * 2.0)])

    # -- How much of each vertex of the other mesh it takes
    distances = np.linalg.norm(corners - spot, axis=1)
    shares = np.zeros(len(corners))
    inside = None
    if index == 0:
        for face in faces:
            first, second, third = corners[face]
            parts = np.linalg.solve(np.column_stack([second - first, third - first]), spot - first)
            if (parts >= -1e-9).all() and parts.sum() <= 1.0 + 1e-9:
                shares[face] = [1.0 - parts.sum(), *parts]
                inside = face
                break
    elif index == 1:
        near = np.argsort(distances)[:5]
        shares[near] = np.maximum(1.0 - distances[near] / (distances[near].max() + 6.0), 0.02) ** 1.5
        shares /= shares.sum()
    else:
        shares[distances.argmin()] = 1.0

    for face in faces:
        colour = colours[face].mean(axis=0)
        is_inside = inside is not None and (face == inside).all()
        canvas.pen(colour=mix(colour, WHITE, 0.2), width=1.0, opacity=0.8)
        canvas.painter.setBrush(canvas.brush_for(colour=mix((0.10, 0.105, 0.12), colour, 0.62 if is_inside else 0.24)))
        canvas.painter.drawPolygon(canvas.polygon(points=corners[face]))
    for corner, colour, share in zip(corners, colours, shares):
        if share > 0.0:
            canvas.line(points=[corner, spot], width=1.0 + 6.0 * share, opacity=0.85, colour=mix(colour, WHITE, 0.35))
        canvas.dot(point=corner, radius=4.5 + 5.0 * share, colour=colour)
    result = shares @ colours
    canvas.dot(point=spot, radius=13.5, colour=(0.05, 0.05, 0.07))
    canvas.dot(point=spot, radius=11.0, colour=result)
    canvas.circle(point=spot, radius=12.0, width=2.0)

    names = ("Surface", "Point Cloud", "Closest Vertex")
    details = ("blends the corners of the triangle", "blends the closest vertices", "takes one, with no blending")
    canvas.caption(name=names[index], detail=details[index])
    icons = ("sample_surface", "sample_point_cloud", "sample_closest_vertex")
    canvas.options(choices=list(zip(icons, names)), active=[index], labels=True)


# -- Lines, tubes and blends
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="flood_line", seconds=8.4, domain="skinning")
def flood_line(canvas: Canvas, time: float) -> None:
    """
    A line is built from vertex to vertex, and bones are spread along it.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    columns, rows = 25, 12
    mesh = sheet(left=30, top=48, right=386, bottom=196, columns=columns, rows=rows)

    # -- The corners as (column, row), and every vertex on the way
    picks = [(2, 9), (9, 9), (9, 3), (17, 3), (17, 7), (22, 7)]
    route = [picks[0]]
    for column, row in picks[1:]:
        while route[-1] != (column, row):
            last_column, last_row = route[-1]
            route.append((last_column + np.sign(column - last_column), last_row + np.sign(row - last_row)))
    route = np.array(
        [
            row * columns + column
            for column, row in route
        ],
    )
    line = mesh.points[route]
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    along /= along[-1]

    spread = ease(time, start=5.0, length=1.6) * 1.1
    shares = gradient_shares(places=along, bone_count=4, curve="smooth") @ BONE_COLOURS[:4]
    amounts = np.clip((spread - along) / 0.1, 0.0, 1.0)
    colours = np.tile(UNWEIGHTED, (len(mesh.points), 1))
    colours[route] = mix(colours[route], shares, amounts)
    canvas.mesh(mesh=mesh, colours=colours, radius=2.4)

    clicks = [
        0.6 + index * 0.65
        for index in range(len(picks))
    ]
    spots = np.array(
        [
            mesh.points[row * columns + column]
            for column, row in picks
        ],
    )
    reached = max(
        along[np.flatnonzero((line == spot).all(axis=1))[0]] * ease(time, start=click, length=0.35)
        for spot, click in zip(spots, clicks)
    )
    drawn = [
        path_point(path=line, along=step)
        for step in np.linspace(0.0, reached, 80)
    ]
    if reached > 0.0:
        canvas.line(points=drawn, colour=(0.0, 0.0, 0.0), width=6.5, opacity=0.4)
        canvas.line(points=drawn, colour=WHITE, width=2.4, opacity=1.0 - 0.75 * ease(time, 5.0, 1.5))
    for point, colour, amount in zip(line, shares, amounts):
        if amount > 0.0:
            canvas.dot(point=point, radius=2.4 + 3.0 * amount, colour=colour)
    for spot, click in zip(spots, clicks):
        shown = ease(time, start=click, length=0.2) * (1.0 - ease(time, start=5.0, length=0.8))
        canvas.circle(point=spot, radius=6.0 + 9.0 * pulse(time, click, 0.5), width=2.2, opacity=shown)
    pointer = spots[0] + (-20.0, 26.0)
    for spot, click in zip(spots, clicks):
        pointer = pointer + (spot - pointer) * ease(time, start=click - 0.45, length=0.42)
    canvas.cursor(point=pointer, opacity=1.0 - ease(time, start=4.5, length=0.4))
    if time < 4.6:
        canvas.caption(name="Add To Line", detail="one vertex for each corner")
    else:
        canvas.caption(name="Flood Line", detail="the bones are spread from end to end")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="tube_skin", seconds=8.8, domain="skinning")
def tube_skin(canvas: Canvas, time: float) -> None:
    """
    A tube which crumples as it bends, until each ring has the same weights.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = tube(path=np.array([(40.0, 124.0), (376.0, 124.0)]), widths=(33.0, 33.0), columns=28, rows=9)
    across, down = mesh.places.T
    along = np.clip((across - 0.3) / 0.4, 0.0, 1.0)
    even = along * along * (3.0 - 2.0 * along)

    # -- Right along one line, and more wrong further from it
    noise = np.random.default_rng(seed=7).uniform(-1.0, 1.0, len(across))
    is_line = np.abs(down - 0.125) < 0.01
    wrongness = 0.55 * ~is_line * np.minimum(even * 4.0, 1.0) * np.minimum((1.0 - even) * 4.0 + 0.35, 1.0)
    wrong = np.clip(even + noise * wrongness, 0.0, 1.0)
    front = ease(time, start=3.9, length=1.3) * 1.1
    amounts = np.clip((front - across) / 0.06, 0.0, 1.0)
    weights = wrong + (even - wrong) * amounts

    first = np.sin(np.pi * np.clip((time - 0.3) / 2.4, 0.0, 1.0)) ** 2
    second = np.sin(np.pi * np.clip((time - 5.7) / 2.6, 0.0, 1.0)) ** 2
    angle = -38.0 * (first + second)
    moved = swung(points=mesh.points, pivot=np.array([208.0, 124.0]), degrees=angle)
    points = mesh.points + weights[:, np.newaxis] * (moved - mesh.points) + (0.0, angle * 0.45)
    chosen = is_line * ease(time, start=2.9, length=0.4) * (1.0 - ease(time, start=5.2, length=0.4))
    canvas.mesh(mesh=mesh, points=points, colours=heat(weights), selected=chosen, radius=2.4)

    # -- The ring which is being filled
    if 0.0 < front < 1.08:
        turn = np.linspace(0.0, 2.0 * np.pi, 50)
        x = 40.0 + min(front, 1.0) * 336.0
        ring = np.column_stack([x + 9.0 * np.cos(turn), 124.0 + 35.0 * np.sin(turn)])
        canvas.line(points=ring, colour=canvas.colour, width=3.0)
    if time < 2.8:
        canvas.caption(name="Tube Skin", detail="uneven weights crumple the tube")
    elif time < 5.5:
        canvas.caption(name="Tube Skin", detail="each ring takes those of the line")
    else:
        canvas.caption(name="Tube Skin", detail="and it keeps its shape")
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="skin_lerp", seconds=7.2, domain="skinning")
def skin_lerp(canvas: Canvas, time: float) -> None:
    """
    A slider goes between the weights of two vertices.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = sheet(left=26, top=50, right=344, bottom=206, columns=25, rows=13)
    sources = [4 * 25 + 2, 8 * 25 + 22]
    shares = gradient_shares(places=mesh.places[:, 0], bone_count=2, curve="smoother")
    bones = BONE_COLOURS[[0, 2]]
    is_selected = blob(mesh=mesh, centre=(188, 128), radii=(58, 44))

    # -- Up to the first, down to the second, and half way
    level = 0.5 + 0.5 * ease(time, 1.4, 1.0) - 1.0 * ease(time, 2.9, 1.5) + 0.62 * ease(time, 5.0, 1.0)
    began = ease(time, start=1.2, length=0.3)
    blended = level * bones[0] + (1.0 - level) * bones[1]
    colours = mix(shares @ bones * 0.62, blended, is_selected * began)
    canvas.mesh(mesh=mesh, colours=colours, selected=is_selected * ease(time, 0.8, 0.3), radius=2.5, surface=0.5)
    for number, (source, colour) in enumerate(zip(sources, bones)):
        point = mesh.points[source]
        strength = level if number == 0 else 1.0 - level
        edge = mesh.points[is_selected][
            np.linalg.norm(mesh.points[is_selected] - point, axis=1).argmin()
        ]
        canvas.line(points=[point, edge], colour=colour, width=1.0 + 5.0 * strength, opacity=began * 0.9)
        shown = ease(time, start=0.1 + number * 0.3, length=0.3)
        canvas.dot(point=point, radius=11.0 * shown, colour=(0.05, 0.05, 0.07))
        canvas.dot(point=point, radius=9.5 * shown, colour=colour)
        canvas.text(
            point=point,
            text=str(number + 1),
            colour=(0.08, 0.08, 0.1),
            size=12,
            bold=True,
            align="centre",
            opacity=shown,
        )

    # -- The slider, as it is beside the viewport
    top, bottom = 66.0, 186.0
    y = bottom - level * (bottom - top)
    canvas.box(area=(362, 42, 34, 168), colour=(0.19, 0.19, 0.19), edge=canvas.colour * 0.6, radius=6)
    canvas.text(point=(379, 53), text="1", colour=bones[0], size=12, bold=True, align="centre")
    canvas.text(point=(379, 199), text="2", colour=bones[1], size=12, bold=True, align="centre")
    canvas.line(points=[(379, top), (379, bottom)], colour=GREY, width=2.5, opacity=0.6)
    canvas.box(area=(368, y - 7, 22, 14), colour=blended, edge=WHITE, radius=5)
    canvas.cursor(point=(381, y + 2), opacity=ease(time, 0.9, 0.3) - ease(time, 6.2, 0.3))
    details = "choose two vertices, then those to change" if time < 1.3 else "drag between their weights"
    canvas.caption(name="Skin Lerp", detail=details)


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def rough_sheet() -> tuple[Mesh, np.ndarray, list[np.ndarray]]:
    """
    Makes a sheet with rough weights, and smooths part of it a few times.

    Returns:
        The mesh, which vertices are selected, and the weights after each time.

    """
    mesh = sheet(left=28, top=46, right=388, bottom=194, columns=31, rows=14)
    is_selected = blob(mesh=mesh, centre=(208, 120), radii=(124, 58))
    edge = 0.5 + 0.5 * np.tanh((mesh.places[:, 0] - 0.5) * 5.0)
    noise = np.random.default_rng(seed=11).uniform(-0.5, 0.5, len(edge))
    weights = np.clip(edge + noise * is_selected, 0.0, 1.0)
    averages = neighbour_averages(mesh=mesh)
    steps = [weights]
    for _ in range(4):
        smoothed = steps[-1]
        for _ in range(2):
            smoothed = np.where(is_selected, averages @ smoothed, smoothed)
        steps.append(smoothed)
    return mesh, is_selected, steps


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="smooth_selected", seconds=6.8, domain="painting")
def smooth_selected(canvas: Canvas, time: float) -> None:
    """
    Rough weights are smoothed a little more with each press.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh, is_selected, steps = rough_sheet()
    presses = (1.0, 2.1, 3.2, 4.3)
    weights = steps[0]
    for press, after in zip(presses, steps[1:]):
        weights = weights + (after - weights) * ease(time, start=press + 0.08, length=0.5)
    canvas.mesh(
        mesh=mesh,
        colours=heat(weights),
        selected=is_selected * (1.0 - ease(time, 5.0, 0.4)),
        radius=2.5,
    )
    canvas.button(point=(208, 216), name="smooth", presses=presses, time=time)
    canvas.caption(name="Smooth Selected", detail="towards their neighbours")
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def lock_stroke() -> tuple[Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """
    Paints a line across a sheet which has a locked patch.

    Returns:
        The mesh, which vertices are locked, the line, and the weights through it.

    """
    mesh = sheet(left=28, top=46, right=388, bottom=196, columns=31, rows=14)
    is_locked = blob(mesh=mesh, centre=(216, 122), radii=(56, 46))
    path = curve(corners=[(50, 96), (140, 142), (220, 116), (300, 104), (368, 146)])
    history = stroke(
        mesh=mesh,
        weights=np.zeros(len(mesh.points)),
        path=path,
        radius=48.0,
        settings=PaintSettings(mode="replace", strength=0.5, value=1.0),
    )
    return mesh, is_locked, path, history * ~is_locked


# ----------------------------------------------------------------------------------------------------------------------
def draw_padlock(canvas: Canvas, point: np.ndarray, is_locked: bool, opacity: float) -> None:
    """
    Draws a padlock on a dark circle.

    Args:
        canvas: What to draw on.
        point: The middle of it.
        is_locked: Whether it is shut.
        opacity: How solid it is.

    """
    if opacity <= 0.0:
        return
    canvas.painter.setOpacity(opacity)
    canvas.dot(point=point, radius=17.0, colour=(0.08, 0.085, 0.10))
    canvas.circle(point=point, radius=17.0, colour=LOCKED_COLOUR if is_locked else GREY, width=2.0)
    canvas.icon(point=point, name="lock" if is_locked else "unlock", colour=WHITE, size=20)
    canvas.painter.setOpacity(1.0)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="vertex_locks", seconds=8.4, domain="skinning")
def vertex_locks(canvas: Canvas, time: float) -> None:
    """
    A brush goes over locked vertices, which do not change.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh, is_locked, path, history = lock_stroke()
    along = ease(time, start=2.4, length=2.8)
    weights = at(history=history, along=along)
    locked = ease(time, start=1.2, length=0.4) * (1.0 - ease(time, start=6.6, length=0.5))
    chosen = is_locked * (ease(time, start=0.3, length=0.4) - ease(time, start=1.5, length=0.4))
    canvas.mesh(mesh=mesh, colours=heat(weights), radius=2.5, selected=chosen)
    for point in mesh.points[is_locked]:
        if locked > 0.0:
            canvas.dot(point=point, radius=2.0 + 2.0 * locked, colour=LOCKED_COLOUR, opacity=locked)
    middle = np.array([216.0, 122.0])
    burst = pulse(time, start=1.2, length=0.9)
    canvas.circle(point=middle, radius=20 + 50 * ease(time, 1.2, 0.9), colour=LOCKED_COLOUR, opacity=burst, width=2.5)
    canvas.brush(
        point=path_point(path=path, along=along),
        radius=48.0,
        opacity=ease(time, 2.0, 0.3) - ease(time, 5.3, 0.3),
    )
    shown = ease(time, 1.2, 0.3) - ease(time, 2.0, 0.3) + ease(time, 6.1, 0.3) - ease(time, 7.6, 0.3)
    draw_padlock(canvas=canvas, point=middle, is_locked=time < 6.6, opacity=shown)
    if time < 2.2:
        canvas.caption(name="Lock Selected", detail="protects what is finished")
    elif time < 6.0:
        canvas.caption(name="Locked", detail="nothing changes their weights")
    else:
        canvas.caption(name="Unlock All", detail="they can be edited again", opacity=ease(time, 6.0, 0.4))
    canvas.ramp()


# -- Files
# ----------------------------------------------------------------------------------------------------------------------
def draw_file(canvas: Canvas, point: np.ndarray, fill: float) -> None:
    """
    Draws a file with rows of colours in it.

    Args:
        canvas: What to draw on.
        point: The middle of it.
        fill: How much has been written, from 0 to 1.

    """
    x, y = point
    corner = 14.0
    canvas.pen(colour=canvas.colour, width=1.8)
    canvas.painter.setBrush(canvas.brush_for(colour=(0.13, 0.135, 0.155)))
    left, right, top, bottom = x - 30, x + 30, y - 40, y + 40
    canvas.painter.drawPolygon(
        canvas.polygon(
            points=[(left, top), (right - corner, top), (right, top + corner), (right, bottom), (left, bottom)],
        ),
    )
    fold = [(right - corner, top), (right - corner, top + corner), (right, top + corner)]
    canvas.line(points=fold, colour=canvas.colour)
    for row in range(5):
        for column in range(5):
            shown = np.clip(fill * 25 - (row * 5 + column), 0.0, 1.0)
            if shown > 0.0:
                value = np.clip((column + row * 0.6) / 6.4, 0.0, 1.0)
                canvas.dot(point=(x - 20 + column * 10, y - 18 + row * 11), radius=3.4 * shown, colour=heat(value))


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_files", seconds=8.4, domain="skinning")
def weight_files(canvas: Canvas, time: float) -> None:
    """
    The weights of a mesh go to a file, and come back on a new layer.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    first = sheet(left=22, top=62, right=142, bottom=178, columns=11, rows=10)
    second = sheet(left=274, top=62, right=394, bottom=178, columns=11, rows=10)
    across, down = first.places.T
    weights = np.clip(across * 0.9 + down * 0.35 - 0.1, 0.0, 1.0)
    canvas.mesh(mesh=first, colours=heat(weights), radius=2.7)
    old = np.clip(0.3 * (1.0 - across), 0.0, 1.0)
    arrive = ease(time, start=4.7, length=1.2) * 1.15
    amounts = np.clip((arrive - across) / 0.15, 0.0, 1.0)
    canvas.mesh(mesh=second, colours=heat(old + (weights - old) * amounts), radius=2.7)

    middle = np.array([208.0, 116.0])
    fill = ease(time, start=1.2, length=1.3)
    draw_file(canvas=canvas, point=middle, fill=fill)
    canvas.text(point=(208, 168), text=".weights", colour=mix(canvas.colour, WHITE, 0.3), align="centre", bold=True)
    for index in range(0, len(weights), 3):
        for start, end, begins in (
            (first.points[index], middle, 0.7 + 0.8 * (1.0 - across[index])),
            (middle, second.points[index], 4.1 + 0.8 * across[index]),
        ):
            along = ease(time, start=begins, length=0.7)
            if 0.0 < along < 1.0:
                point = start + (end - start) * along - (0.0, 22.0 * np.sin(np.pi * along))
                canvas.dot(point=point, radius=2.8, colour=heat(weights[index]))

    # -- The layers of the second mesh
    added = ease(time, start=3.9, length=0.5)
    canvas.box(area=(290, 210, 88, 15), colour=(0.22, 0.22, 0.22), edge=(0.32, 0.32, 0.32), radius=3)
    canvas.text(point=(334, 217.5), text="base layer", colour=GREY, align="centre")
    if added > 0.0:
        canvas.painter.setOpacity(added)
        y = 192.0 - 12.0 * (1.0 - added)
        canvas.box(area=(290, y, 88, 15), colour=canvas.colour * 0.55, edge=canvas.colour, radius=3)
        canvas.text(point=(334, y + 7.5), text="new layer", colour=WHITE, align="centre")
        canvas.painter.setOpacity(1.0)
    if time < 3.6:
        canvas.caption(name="Save", detail="the weights of the mesh, to a file")
    else:
        canvas.caption(name="Load", detail="onto a new layer", opacity=ease(time, 3.6, 0.4))
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_files_method", seconds=8.4, domain="skinning", fade=0.0)
def weight_files_method(canvas: Canvas, time: float) -> None:
    """
    Weights are loaded onto a mesh which has changed, by position and by order.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.2, count=2)
    first = sheet(left=24, top=52, right=180, bottom=176, columns=9, rows=8)
    second = sheet(left=236, top=52, right=392, bottom=176, columns=12, rows=9)

    # -- A patch, which is easy to tell from a scrambled one
    weights = np.clip(1.25 - np.linalg.norm((first.places - (0.42, 0.45)) / (0.62, 0.62), axis=1) * 1.35, 0.0, 1.0)
    distances = np.linalg.norm(second.places[:, np.newaxis] - first.places[np.newaxis], axis=2)
    if index == 0:
        shares = np.maximum(0.2 - distances, 1e-6) ** 2
        given = shares @ weights / shares.sum(axis=1)
        sources = distances.argmin(axis=1)
    else:
        sources = np.minimum(np.arange(len(second.points)), len(weights) - 1)
        given = np.where(np.arange(len(second.points)) < len(weights), weights[sources], 0.0)

    order = np.arange(len(given)) / len(given)
    amounts = np.clip((ease(since, start=0.4, length=1.9) * 1.06 - order) / 0.05, 0.0, 1.0)
    amounts = amounts * (1.0 - ease(since, start=3.85, length=0.3))
    canvas.mesh(mesh=first, colours=heat(weights), radius=3.2)
    canvas.mesh(mesh=second, colours=mix(np.tile(UNWEIGHTED, (len(given), 1)), heat(given), amounts), radius=3.0)
    for vertex in range(len(given)):
        begins = 0.4 + 1.55 * order[vertex]
        shown = pulse(since, start=begins, length=0.35)
        if shown > 0.0 and (index == 0 or vertex < len(weights)):
            canvas.line(
                points=[first.points[sources[vertex]], second.points[vertex]],
                colour=mix(heat(weights[sources[vertex]]), WHITE, 0.25),
                width=1.4,
                opacity=shown * 0.8,
            )
    canvas.text(point=(102, 192), text="in the file", colour=GREY, align="centre")
    canvas.text(point=(314, 192), text="the mesh now", colour=GREY, align="centre")
    names = ("Auto", "Forced Vertex Id")
    details = ("by position, as the mesh has changed", "always by order, so this is scrambled")
    canvas.caption(name=names[index], detail=details[index])
    canvas.options(choices=list(zip(("load_auto", "load_vertex_id"), names)), active=[index], labels=True)


# -- The brush, and selecting
# -- Where the brush goes to hide the left of a layer
MASK_PATH = np.array([(40.0, 78.0), (40.0, 172.0), (84.0, 172.0), (84.0, 78.0)])


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def brush_strokes() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Paints one bone of the spine, and then the next.

    Returns:
        The joints, and the line and the weights of each stroke. The weights are those
        of the bone which is painted.

    """
    mesh = spine_mesh()
    joints = np.array(
        [
            path_point(path=SPINE, along=along)
            for along in (0.04, 0.34, 0.66, 0.97)
        ],
    )
    along = mesh.places[:, 0]
    middle = np.exp(-((along - 0.40) / 0.12) ** 2) * 0.5
    paths = [
        curve(corners=[(108, 172), (150, 116), (184, 152), (222, 96), (250, 128)]),
        curve(corners=[(258, 138), (276, 78), (310, 112), (336, 66), (360, 90)]),
    ]
    settings = PaintSettings(mode="replace", strength=0.45, value=1.0)
    first = stroke(mesh=mesh, weights=middle, path=paths[0], radius=36.0, settings=settings)

    # -- What the one has, the other does not
    start = np.exp(-((along - 0.78) / 0.12) ** 2) * 0.45 * (1.0 - first[-1])
    second = stroke(mesh=mesh, weights=start, path=paths[1], radius=36.0, settings=settings)
    return joints, paths, [first, second]


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush", seconds=8.6, domain="painting")
def weight_brush(canvas: Canvas, time: float) -> None:
    """
    A bone is painted, and then another is picked and painted as well.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = spine_mesh()
    joints, paths, strokes = brush_strokes()
    first, second = ease(time, start=0.6, length=2.4), ease(time, start=5.0, length=2.4)
    changed = ease(time, start=4.1, length=0.5)
    weights = at(history=strokes[0], along=first) * (1.0 - changed) + at(history=strokes[1], along=second) * changed
    down = np.array([0.0, 8.0])
    canvas.mesh(mesh=mesh, points=mesh.points + down, colours=heat(weights), radius=2.5)
    for number in range(3):
        chosen = {1: 1.0 - changed, 2: changed}.get(number, 0.0)
        canvas.bone(
            start=joints[number] + down,
            end=joints[number + 1] + down,
            colour=mix(GREY, canvas.colour, chosen),
            size=5.5 + chosen,
            glow=pulse(time, start=4.1, length=0.7) if number == 2 else 0.0,
        )

    # -- To the bone, a click, and on to where the next stroke begins
    spot = path_point(path=paths[0], along=first)
    joint = joints[2] + (joints[3] - joints[2]) * 0.25
    spot = spot + (joint - spot) * ease(time, start=3.2, length=0.7)
    spot = spot + (path_point(path=paths[1], along=second) - spot) * ease(time, start=4.4, length=0.55)
    canvas.brush(point=spot + down, radius=36.0, opacity=1.0 - 0.6 * pulse(time, 3.3, 1.5) - ease(time, 7.6, 0.3))
    picking = pulse(time, start=3.3, length=1.5)
    canvas.cursor(point=spot + down, click=(time - 4.0) / 0.5, opacity=min(picking * 3.0, 1.0))
    is_painting = 0.6 < time < 3.0 or 5.0 < time < 7.4
    canvas.mouse(
        point=(392, 204),
        button="middle" if 3.2 < time < 4.8 else "left",
        amount=1.0 if is_painting or 3.9 < time < 4.4 else 0.3,
    )
    if time < 3.2:
        canvas.caption(name="Brush", detail="paints the selected bone")
    elif time < 4.9:
        canvas.caption(name="Brush", detail="middle click picks another")
    else:
        canvas.caption(name="Brush", detail="and paints that one")
    canvas.ramp()


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def target_strokes() -> tuple[Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """
    Paints the weights of a layer, and then its mask.

    Returns:
        The mesh, the line, the weights through the first stroke, and the mask through
        the second.

    """
    mesh = sheet(left=22, top=62, right=196, bottom=186, columns=16, rows=12)
    path = curve(corners=[(46, 92), (152, 90), (172, 126), (66, 126), (52, 160), (168, 160)], count=120)
    weights = stroke(
        mesh=mesh,
        weights=np.zeros(len(mesh.points)),
        path=path,
        radius=32.0,
        settings=PaintSettings(mode="replace", strength=0.6, value=1.0),
    )
    mask = stroke(
        mesh=mesh,
        weights=np.ones(len(mesh.points)),
        path=MASK_PATH,
        radius=34.0,
        settings=PaintSettings(target="mask", mode="replace", strength=0.7, value=0.0),
    )
    return mesh, path, weights, mask


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="weight_brush_target", seconds=9.6, domain="painting", fade=0.0)
def weight_brush_target(canvas: Canvas, time: float) -> None:
    """
    The weights of a layer are painted, and then where the layer shows.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, since = part(time=time, length=4.8, count=2)
    mesh, path, weights, mask = target_strokes()
    along = ease(since, start=0.5, length=3.0)
    layer = at(history=weights, along=along if index == 0 else 1.0)
    shown = at(history=mask, along=along if index == 1 else 0.0)
    below = 0.62 * np.clip(1.0 - mesh.places[:, 1], 0.0, 1.0)

    # -- Back to how it began
    if index == 1:
        ending = ease(since, start=4.35, length=0.4)
        shown = shown + (1.0 - shown) * ending
        layer = layer * (1.0 - ending)
    result = below * (1.0 - shown) + np.where(layer > 0.02, layer, below) * shown
    grey = np.repeat(shown[:, np.newaxis], 3, axis=1) * 0.92 + 0.02
    changed = ease(since, start=0.0, length=0.35)
    if index == 0:
        painted = heat(layer)
    else:
        painted = mix(heat(layer), grey, changed * (1.0 - ease(since, start=4.35, length=0.4)))
    canvas.mesh(mesh=mesh, colours=painted, radius=3.0)
    canvas.mesh(mesh=mesh, points=mesh.points + (198.0, 0.0), colours=heat(result), radius=3.0)
    line = path if index == 0 else MASK_PATH
    canvas.brush(
        point=path_point(path=line, along=along),
        radius=32.0,
        opacity=ease(since, 0.1, 0.3) - ease(since, 3.6, 0.3),
    )
    canvas.text(point=(109, 44), text=("the layer", "its mask")[index], colour=GREY, size=12, align="centre")
    canvas.text(point=(307, 44), text="what you get", colour=GREY, size=12, align="centre")
    canvas.arrow(start=(200, 124), end=(217, 124), colour=canvas.colour, width=2.2)
    names = ("Weights", "Mask")
    details = ("how much the bone moves it", "where the layer shows")
    canvas.caption(name=names[index], detail=details[index])
    canvas.ramp()
    canvas.options(choices=list(zip(("skin", "mask"), names)), active=[index], labels=True)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="select", seconds=7.6, domain="selection")
def select(canvas: Canvas, time: float) -> None:
    """
    The left button selects vertices, and the middle one selects bones.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    mesh = spine_mesh()
    points = mesh.points + (0.0, 6.0)
    joints = np.array(
        [
            path_point(path=SPINE, along=along)
            for along in (0.04, 0.29, 0.53, 0.77, 0.985)
        ],
    ) + (0.0, 6.0)

    # -- A lasso with the left button
    lasso = curve(
        corners=[(146, 112), (196, 84), (244, 96), (238, 140), (190, 168), (150, 154), (146, 112)],
        count=70,
    )
    drag = ease(time, start=0.7, length=1.6)
    region = canvas.polygon(points=lasso)
    inside = np.array(
        [
            region.containsPoint(QPointF(*point), Qt.OddEvenFill)
            for point in points
        ],
    )
    chosen = inside * ease(time, start=2.4, length=0.25)
    colours = mix(np.tile([0.24, 0.27, 0.35], (len(points), 1)), canvas.colour, chosen * 0.8)
    canvas.mesh(mesh=mesh, points=points, colours=colours, selected=chosen, radius=2.4)

    # -- And then two bones with the middle one, the second as well as the first
    clicks = {2: 4.1, 3: 5.3}
    for number in range(4):
        amount = ease(time, start=clicks.get(number, 99.0), length=0.25)
        canvas.bone(
            start=joints[number],
            end=joints[number + 1],
            colour=mix(GREY, canvas.colour, amount),
            size=6.0 + amount,
            glow=pulse(time, start=clicks.get(number, 99.0), length=0.7),
        )
    path = lasso[:max(int(len(lasso) * drag), 1)]
    if 0.0 < drag and time < 2.5:
        canvas.fill(colour=canvas.colour, opacity=0.14)
        canvas.painter.drawPolygon(canvas.polygon(points=path))
        canvas.line(points=path, width=1.6, dashed=True)
    spot = path[-1]
    for number, click in clicks.items():
        target = joints[number] + (joints[number + 1] - joints[number]) * 0.3
        spot = spot + (target - spot) * ease(time, start=click - 0.8, length=0.7)
    since = min(
        time - click if time > click else 10.0
        for click in clicks.values()
    )
    canvas.cursor(point=spot, click=since / 0.5, opacity=ease(time, 0.1, 0.3))
    is_left = time < 3.0
    canvas.mouse(
        point=(392, 204),
        button="left" if is_left else "middle",
        amount=1.0 if 0.6 < time < 2.4 or since < 0.3 else 0.3,
    )
    if is_left:
        canvas.caption(name="Left button", detail="click or drag for vertices")
    else:
        canvas.caption(name="Middle button", detail="bones, transforms and other items")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="resize_selection", seconds=6.8, domain="selection", fade=0.0)
def resize_selection(canvas: Canvas, time: float) -> None:
    """
    One vertex grows along the edges, and then shrinks back.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    columns, rows = 17, 9
    mesh = sheet(left=38, top=46, right=378, bottom=190, columns=columns, rows=rows)
    across, down = np.meshgrid(np.arange(columns), np.arange(rows))
    distances = (np.abs(across - columns // 2) + np.abs(down - rows // 2)).ravel()

    # -- How many edges from the middle it reaches after each press
    presses = (0.8, 1.7, 2.6, 4.0, 4.9, 5.8)
    chosen = (distances <= 0).astype(np.float64)
    for press, reach in zip(presses, (1, 2, 3, 2, 1, 0)):
        chosen = chosen + ((distances <= reach) - chosen) * ease(time, start=press + 0.08, length=0.3)
    colours = mix(np.tile([0.24, 0.27, 0.35], (len(mesh.points), 1)), canvas.colour, chosen * 0.8)
    canvas.mesh(mesh=mesh, colours=colours, selected=chosen, radius=2.8)

    is_expanding = time < 3.4 or time > 6.5
    name, detail = (
        ("Expand", "to the vertices beside")
        if is_expanding
        else ("Contract", "from the edge inwards")
    )
    canvas.button(
        point=(208, 216),
        name="expand_selection" if is_expanding else "contract_selection",
        presses=presses,
        time=time,
    )
    canvas.caption(name=name, detail=detail)


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="isolate", seconds=6.4, domain="selection", fade=0.0)
def isolate(canvas: Canvas, time: float) -> None:
    """
    Everything round the selected vertices goes, and then comes back.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    columns, rows = 17, 9
    mesh = sheet(left=38, top=46, right=378, bottom=190, columns=columns, rows=rows)
    across, down = np.meshgrid(np.arange(columns), np.arange(rows))
    chosen = ((np.abs(across - 8) + np.abs(down - 4) <= 5) & (np.abs(across - 8) <= 4)).ravel()
    colours = mix(np.tile([0.24, 0.27, 0.35], (len(mesh.points), 1)), canvas.colour, chosen * 0.8)

    # -- The whole mesh fades over what stays
    presses = (1.4, 4.4)
    hidden = ease(time, start=presses[0] + 0.08, length=0.35) - ease(time, start=presses[1] + 0.08, length=0.35)
    numbers = np.cumsum(chosen) - 1
    kept = Mesh(
        points=mesh.points[chosen],
        faces=numbers[mesh.faces[chosen[mesh.faces].all(axis=1)]],
        places=mesh.places[chosen],
    )
    canvas.mesh(mesh=kept, colours=colours[chosen], selected=np.ones(len(kept.points)), radius=2.8)
    if hidden < 1.0:
        canvas.painter.setOpacity(1.0 - hidden)
        canvas.mesh(mesh=mesh, colours=colours, selected=chosen.astype(np.float64), radius=2.8)
        canvas.painter.setOpacity(1.0)

    canvas.button(
        point=(208, 216),
        name="isolate",
        presses=presses,
        time=time,
    )
    if presses[0] < time < presses[1]:
        canvas.caption(name="Isolated", detail="only polygons with every vertex selected")
    else:
        canvas.caption(name="Isolate", detail="hides what is not selected")
