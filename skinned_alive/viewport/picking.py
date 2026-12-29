"""
Reads which triangles can be seen, for many pixels at once. Asking the renderer about
one pixel at a time is too slow for a brush.
"""
from typing import Any, NamedTuple

import numpy as np

# -- How pygfx packs what is at a pixel into 64 bits, from the lowest: which object it
# -- is, and then which of its triangles
_OBJECT_BITS = 20
_TRIANGLE_BITS = 26


# ----------------------------------------------------------------------------------------------------------------------
class SeenTriangles(NamedTuple):
    """
    The triangle in front at each pixel of part of the view.
    """
    # -- The id of the pygfx object at each pixel, which is 0 for nothing, and which
    # -- of its triangles is there. Both have a row for each row of pixels.
    objects: np.ndarray
    triangles: np.ndarray

    # -- The pixel in the view which the first one is, as (x, y), and how many pixels
    # -- there are to a logical one
    origin: np.ndarray
    scale: np.ndarray

    # ------------------------------------------------------------------------------------------------------------------
    def at(self, screen_positions: np.ndarray, offset: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, np.ndarray]:
        """
        Looks up what is at some positions.

        Args:
            screen_positions: The positions in logical pixels, shape (N, 2).
            offset: How many pixels across and down to look from each.

        Returns:
            The ids of the objects, and of their triangles. Outside of the pixels
            which were read there is nothing.

        """
        pixels = np.floor(screen_positions * self.scale).astype(np.int64) - self.origin + np.asarray(offset)
        height, width = self.objects.shape
        inside = ((pixels >= 0) & (pixels < (width, height))).all(axis=1)

        objects = np.zeros(len(pixels), dtype=np.int64)
        triangles = np.zeros(len(pixels), dtype=np.int64)
        columns, rows = pixels[inside].T
        objects[inside] = self.objects[rows, columns]
        triangles[inside] = self.triangles[rows, columns]
        return objects, triangles


# ----------------------------------------------------------------------------------------------------------------------
def seen_triangles(viewport: Any, low: np.ndarray, high: np.ndarray) -> SeenTriangles:
    """
    Draws only the meshes, out of sight, and reads which triangle is in front at each
    pixel of a rectangle.

    Args:
        viewport: The Viewport.
        low: The corner of the rectangle nearest the top left, in logical pixels.
        high: The opposite corner.

    Returns:
        The SeenTriangles.

    """
    hidden = []
    for world_object in viewport.drawn.children:
        drawable = viewport.drawable_for_world_object(world_object=world_object)
        if world_object.visible and (drawable is None or drawable.identifier != "mesh"):
            world_object.visible = False
            hidden.append(world_object)

    renderer = viewport.renderer
    try:
        # -- Drawn into the renderer's own buffers, not to the screen
        renderer.render(
            viewport.gfx_scene,
            viewport.camera,
            flush=False,
        )
    finally:
        for world_object in hidden:
            world_object.visible = True
        viewport.request_draw()

    # -- pygfx only gives a pixel at a time itself, so this reads its texture
    texture = renderer._blender.get_texture("pick")
    size = np.array(texture.size[:2])
    scale = size / np.asarray(renderer.logical_size)
    first = np.clip(np.floor(np.asarray(low) * scale).astype(np.int64) - 1, 0, size - 1)
    last = np.clip(np.ceil(np.asarray(high) * scale).astype(np.int64) + 2, first + 1, size)
    width, height = (last - first).tolist()

    data = renderer.device.queue.read_texture(
        {
            "texture": texture,
            "origin": (*first.tolist(), 0),
        },
        {
            "bytes_per_row": width * 8,
            "rows_per_image": height,
        },
        (width, height, 1),
    )
    packed = np.frombuffer(data, dtype=np.uint64).reshape(height, width)
    return SeenTriangles(
        objects=(packed & np.uint64((1 << _OBJECT_BITS) - 1)).astype(np.int64),
        triangles=((packed >> np.uint64(_OBJECT_BITS)) & np.uint64((1 << _TRIANGLE_BITS) - 1)).astype(np.int64),
        origin=first,
        scale=scale,
    )
