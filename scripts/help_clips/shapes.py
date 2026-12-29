"""
The meshes which the clips are drawn with, and the maths of moving things smoothly.
Everything is in the pixels of the panel, with y going down.
"""
from collections.abc import Callable
from typing import NamedTuple

import numpy as np


# ----------------------------------------------------------------------------------------------------------------------
class Mesh(NamedTuple):
    """
    A flat mesh.
    """

    # -- Where the vertices are, shape (N, 2), and the corners of the faces, shape (M, 4)
    points: np.ndarray
    faces: np.ndarray

    # -- Where each vertex is on the grid it was made from, from 0 to 1, shape (N, 2)
    places: np.ndarray


# ----------------------------------------------------------------------------------------------------------------------
def ease(time: float, start: float = 0.0, length: float = 1.0) -> float:
    """
    Goes smoothly from 0 to 1.

    Args:
        time: The time now, in seconds.
        start: When it begins.
        length: How long it takes.

    Returns:
        How far it has got, which stays at 0 before and 1 after.

    """
    along = min(max((time - start) / length, 0.0), 1.0)
    return along * along * (3.0 - 2.0 * along)


# ----------------------------------------------------------------------------------------------------------------------
def pulse(time: float, start: float, length: float) -> float:
    """
    Goes up to 1 and back down to 0.

    Args:
        time: The time now, in seconds.
        start: When it begins.
        length: How long it takes to go up and down.

    Returns:
        How high it is.

    """
    along = min(max((time - start) / length, 0.0), 1.0)
    return float(np.sin(np.pi * along)) if 0.0 < along < 1.0 else 0.0


# ----------------------------------------------------------------------------------------------------------------------
def part(time: float, length: float, count: int) -> tuple[int, float]:
    """
    Finds which of the parts of a clip it is in, where each is as long as the others.

    Args:
        time: The time now, in seconds.
        length: How long each part is.
        count: How many there are.

    Returns:
        Which part, from 0, and how long since it began.

    """
    index = min(int(time / length + 1e-6), count - 1)
    return index, time - index * length


# ----------------------------------------------------------------------------------------------------------------------
def swung(points: np.ndarray, pivot: np.ndarray, degrees: float) -> np.ndarray:
    """
    Turns places about another.

    Args:
        points: The places, with x and y last.
        pivot: What to turn about.
        degrees: How far, where more than 0 lifts what is to the right of it.

    Returns:
        Where they end up.

    """
    cos, sin = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return (np.asarray(points) - pivot) @ np.array([[cos, -sin], [sin, cos]]) + pivot


# ----------------------------------------------------------------------------------------------------------------------
def path_point(path: np.ndarray, along: float) -> np.ndarray:
    """
    Finds a place on a line with corners, by how far along it is.

    Args:
        path: The corners, shape (N, 2).
        along: How far, from 0 to 1.

    Returns:
        The x and the y.

    """
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    return np.array(
        [
            np.interp(along * lengths[-1], lengths, path[:, axis])
            for axis in (0, 1)
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def curve(corners: list[tuple[float, float]], count: int = 80) -> np.ndarray:
    """
    Rounds off a line, so that it goes smoothly through each of its corners.

    Args:
        corners: The corners.
        count: How many points to give.

    Returns:
        The points, shape (count, 2).

    """
    from scipy.interpolate import PchipInterpolator, CubicSpline
    corners = np.asarray(corners, dtype=np.float64)
    along = np.linspace(0.0, 1.0, len(corners))
    kind = CubicSpline if len(corners) > 2 else PchipInterpolator
    return kind(along, corners)(np.linspace(0.0, 1.0, count))


# ----------------------------------------------------------------------------------------------------------------------
def grid_faces(columns: int, rows: int) -> np.ndarray:
    """
    Joins the vertices of a grid, which go along each row in turn.

    Args:
        columns: How many vertices there are across.
        rows: How many there are down.

    Returns:
        The corners of each face, shape (M, 4).

    """
    first = (np.arange(rows - 1)[:, np.newaxis] * columns + np.arange(columns - 1)).ravel()
    return np.column_stack([first, first + 1, first + columns + 1, first + columns])


# ----------------------------------------------------------------------------------------------------------------------
def grid(columns: int, rows: int, shape: Callable[[np.ndarray, np.ndarray], tuple]) -> Mesh:
    """
    Makes a mesh by bending a grid.

    Args:
        columns: How many vertices there are across.
        rows: How many there are down.
        shape: Given how far across and down each vertex is, from 0 to 1, gives its x
            and y.

    Returns:
        The mesh.

    """
    across, down = (
        values.ravel()
        for values in np.meshgrid(np.linspace(0.0, 1.0, columns), np.linspace(0.0, 1.0, rows))
    )
    return Mesh(
        points=np.column_stack(np.broadcast_arrays(*shape(across, down))).astype(np.float64),
        faces=grid_faces(columns=columns, rows=rows),
        places=np.column_stack([across, down]),
    )


# ----------------------------------------------------------------------------------------------------------------------
def sheet(left: float, top: float, right: float, bottom: float, columns: int, rows: int, wave: float = 6.0) -> Mesh:
    """
    Makes a gently waving sheet.

    Args:
        left: Its left edge.
        top: Its top edge.
        right: Its right edge.
        bottom: Its bottom edge.
        columns: How many vertices there are across.
        rows: How many there are down.
        wave: How far it goes up and down.

    Returns:
        The mesh.

    """
    return grid(
        columns=columns,
        rows=rows,
        shape=lambda across, down: (
            left + across * (right - left) + np.sin(down * 3.0) * wave * 0.5,
            top + down * (bottom - top) - np.sin(across * 5.2 - 0.6) * wave,
        ),
    )


# ----------------------------------------------------------------------------------------------------------------------
def tube(path: np.ndarray, widths: tuple[float, float], columns: int, rows: int) -> Mesh:
    """
    Makes a limb which follows a line.

    Args:
        path: The line, shape (N, 2).
        widths: How far the edge is from the line, at its start and at its end.
        columns: How many vertices there are along it.
        rows: How many there are across it.

    Returns:
        The mesh.

    """
    steps = np.linspace(0.0, 1.0, columns)
    middle = np.array(
        [
            path_point(path=path, along=step)
            for step in steps
        ],
    )
    along = np.gradient(middle, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    sideways = np.column_stack([-along[:, 1], along[:, 0]])

    # -- Rounded off at the ends
    width = np.interp(steps, [0.0, 1.0], widths) * np.minimum(
        np.sqrt(np.clip(steps * 9.0 + 0.45, 0.0, 1.0)),
        np.sqrt(np.clip((1.0 - steps) * 9.0 + 0.35, 0.0, 1.0)),
    )
    sides = np.linspace(-1.0, 1.0, rows)
    points = middle[np.newaxis] + sideways[np.newaxis] * width[np.newaxis, :, np.newaxis] * sides[:, None, None]
    across, down = np.meshgrid(steps, np.linspace(0.0, 1.0, rows))
    return Mesh(
        points=points.reshape(-1, 2),
        faces=grid_faces(columns=columns, rows=rows),
        places=np.column_stack([across.ravel(), down.ravel()]),
    )


# ----------------------------------------------------------------------------------------------------------------------
def body_distance(points: np.ndarray) -> np.ndarray:
    """
    Says how far places are from the edge of a simple character with its arms out. It
    is about one unit tall, with its hips at the origin.

    Args:
        points: The places, shape (N, 2).

    Returns:
        How far outside each is, which is less than zero inside.

    """
    # -- [x and y of one end, x and y of the other, how thick each end is]
    parts = (
        (0.0, -0.02, 0.0, -0.27, 0.105, 0.130),
        (0.0, -0.36, 0.0, -0.46, 0.048, 0.042),
        (0.0, -0.565, 0.0, -0.595, 0.098, 0.112),
        (0.12, -0.325, 0.33, -0.30, 0.062, 0.050),
        (0.33, -0.30, 0.54, -0.27, 0.050, 0.038),
        (0.55, -0.27, 0.62, -0.26, 0.050, 0.046),
        (0.088, 0.03, 0.125, 0.24, 0.074, 0.054),
        (0.125, 0.24, 0.140, 0.44, 0.054, 0.040),
    )

    # -- Both sides are the same
    points = np.column_stack([np.abs(points[:, 0]), points[:, 1]])
    distances = []
    for x, y, end_x, end_y, width, end_width in parts:
        start, line = np.array([x, y]), np.array([end_x - x, end_y - y])
        along = np.clip((points - start) @ line / (line @ line), 0.0, 1.0)
        nearest = start + along[:, np.newaxis] * line
        distances.append(np.linalg.norm(points - nearest, axis=1) - (width + along * (end_width - width)))

    # -- Joined smoothly, so there are no creases at the shoulders
    sharpness = 85.0
    return -np.log(np.exp(-sharpness * np.array(distances)).sum(axis=0)) / sharpness


# ----------------------------------------------------------------------------------------------------------------------
def body(centre: tuple[float, float], size: float, spacing: float = 0.0415) -> Mesh:
    """
    Makes a simple character with its arms out, whose two sides match.

    Args:
        centre: Where its hips are.
        size: How tall it is, near enough.
        spacing: How far apart the vertices are, where 1 is the size.

    Returns:
        The mesh. Its places are the vertices with the hips at the origin, where 1 is
        the size, rather than from 0 to 1.

    """
    xs = np.arange(-18, 19) * spacing
    ys = np.arange(-19, 14) * spacing
    points = np.column_stack(
        [
            values.ravel()
            for values in np.meshgrid(xs, ys)
        ],
    )
    distance = body_distance(points=points)
    is_kept = distance < spacing * 0.55

    # -- Those just outside are pulled in to the edge, so that it is not made of steps
    step = 1e-4
    slope = np.column_stack(
        [
            (body_distance(points=points + offset) - distance) / step
            for offset in ((step, 0.0), (0.0, step))
        ],
    )
    is_outside = is_kept & (distance > -spacing * 0.3)
    points[is_outside] -= (distance[:, np.newaxis] * slope)[is_outside]

    faces = grid_faces(columns=len(xs), rows=len(ys))
    faces = faces[is_kept[faces].all(axis=1)]
    used, corners = np.unique(faces, return_inverse=True)
    places = points[used]
    return Mesh(
        points=places * size + centre,
        faces=corners.reshape(-1, 4),
        places=places,
    )


# ----------------------------------------------------------------------------------------------------------------------
def neighbour_averages(mesh: Mesh) -> np.ndarray:
    """
    Makes the matrix which gives each vertex the average of it and its neighbours.

    Args:
        mesh: The mesh.

    Returns:
        The matrix, shape (N, N).

    """
    joined = np.eye(len(mesh.points))
    for corner in range(4):
        first, second = mesh.faces[:, corner], mesh.faces[:, (corner + 1) % 4]
        joined[first, second] = joined[second, first] = 1.0
    return joined / joined.sum(axis=1, keepdims=True)
