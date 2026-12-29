"""
Writes an animated WebP from pictures made with Qt, which can only write still ones.

Each frame holds just what changed since the one before. Nothing is lost from most of
them, so lines and text stay sharp. Where a lot moves at once that would be too large, so
those are compressed like a photograph, and only in the blocks which changed. What that
got wrong is put right as soon as less is moving.
"""
import struct
from collections.abc import Iterable

import numpy as np
from PySide6 import QtCore, QtGui
from scipy import ndimage

# -- What the header says there is
HAS_ALPHA = 0x10
IS_ANIMATED = 0x02

# -- What Qt takes to mean that nothing is lost, and what the largest frames are given
LOSSLESS = 100
LOSSY = 78

# -- A frame of no more than this many bytes never loses anything, and a larger one only
# -- does when that makes it this much smaller
LARGE_FRAME = 9_000
WORTH_LOSING = 0.7

# -- How wide the blocks which can change are, which is what the compression works in
BLOCK = 8

# -- How far a colour can be from what it should be before it is put right, out of 255
TOLERANCE = 12

# -- How solid the blocks round those which changed are, out of 255. They can not be seen,
# -- but their colours are kept, so that nothing darker spreads in from them.
MARGIN_ALPHA = 1


# ----------------------------------------------------------------------------------------------------------------------
def chunk(name: bytes, body: bytes) -> bytes:
    """
    Builds one block of a WebP file.

    Args:
        name: The four letters which say what it is.
        body: What is in it.

    Returns:
        The block, padded to an even length.

    """
    return name + struct.pack("<I", len(body)) + body + b"\0" * (len(body) % 2)


# ----------------------------------------------------------------------------------------------------------------------
def three_bytes(value: int) -> bytes:
    """
    Packs a number the way WebP holds sizes and times.

    Args:
        value: The number.

    Returns:
        Its three lowest bytes, with the lowest first.

    """
    return struct.pack("<I", value)[:3]


# ----------------------------------------------------------------------------------------------------------------------
def encoded(pixels: np.ndarray, quality: int = LOSSLESS) -> tuple[bytes, np.ndarray]:
    """
    Compresses a picture.

    Args:
        pixels: Blue, green, red and alpha for each pixel, shape (H, W, 4).
        quality: How much of it is kept, up to LOSSLESS.

    Returns:
        The blocks of the picture, without the header of the file, and the pixels as they
        come out of it.

    """
    pixels = np.ascontiguousarray(pixels)
    height, width = pixels.shape[:2]
    image = QtGui.QImage(pixels.data, width, height, width * 4, QtGui.QImage.Format_ARGB32)
    buffer = QtCore.QBuffer()
    buffer.open(QtCore.QIODevice.WriteOnly)
    writer = QtGui.QImageWriter(buffer, b"webp")
    writer.setQuality(quality)
    if not writer.write(image):
        raise RuntimeError(writer.errorString())

    # -- After the header of the file, and that of a picture in more than one block
    file = bytes(buffer.data())
    decoded = QtGui.QImage.fromData(file, "webp").convertToFormat(QtGui.QImage.Format_ARGB32)
    result = np.frombuffer(decoded.constBits(), dtype=np.uint8).reshape(height, width, 4).copy()
    data = file[12:]
    if data[:4] == b"VP8X":
        data = data[18:]
    if data[:4] not in (b"VP8L", b"VP8 ", b"ALPH"):
        raise RuntimeError(f"Qt wrote a WebP with {data[:4]} in it")
    return data, result


# ----------------------------------------------------------------------------------------------------------------------
def changed_blocks(is_changed: np.ndarray, margin: int = 0) -> np.ndarray:
    """
    Grows what changed to whole blocks.

    Args:
        is_changed: Whether each pixel changed, shape (H, W).
        margin: How many blocks round those to give as well.

    Returns:
        Whether each pixel is in one of the blocks.

    """
    height, width = is_changed.shape
    rows, columns = -(-height // BLOCK), -(-width // BLOCK)
    padded = np.zeros((rows * BLOCK, columns * BLOCK), dtype=bool)
    padded[:height, :width] = is_changed
    blocks = padded.reshape(rows, BLOCK, columns, BLOCK).any(axis=(1, 3))
    if margin:
        blocks = ndimage.binary_dilation(blocks, structure=np.ones((3, 3)), iterations=margin)
    return blocks.repeat(BLOCK, axis=0).repeat(BLOCK, axis=1)[:height, :width]


# ----------------------------------------------------------------------------------------------------------------------
def write_webp(path: str, frames: Iterable[np.ndarray], milliseconds: int) -> int:
    """
    Writes frames to a file which plays over and over.

    Args:
        path: The file to write.
        frames: The pixels of each, as given to encoded.
        milliseconds: How long each shows for.

    Returns:
        The size of the file, in bytes.

    """
    # -- [left, top, width, height, how long it shows, the picture] of each frame
    parts = []

    # -- The frame before, and what the file has on the screen by then
    previous = shown = None
    for frame in frames:
        if previous is None:
            picture, shown = encoded(pixels=frame)
            parts.append([0, 0, frame.shape[1], frame.shape[0], milliseconds, picture])
            previous = frame
            continue

        is_moving = (frame != previous).any(axis=2)
        is_wrong = np.abs(frame.astype(np.int16) - shown).max(axis=2) > TOLERANCE
        previous = frame
        if not is_moving.any() and not is_wrong.any():
            parts[-1][4] += milliseconds
            continue

        def cut(alpha: np.ndarray) -> tuple[tuple, np.ndarray]:
            """
            Cuts out the part of the frame which there is anything of.

            Args:
                alpha: How solid each pixel is.

            Returns:
                Where the part is, and its pixels.

            """
            in_block = changed_blocks(is_changed=alpha > 0)
            rows, columns = np.flatnonzero(in_block.any(axis=1)), np.flatnonzero(in_block.any(axis=0))
            area = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
            pixels = np.where(alpha[..., np.newaxis] > 0, frame, 0)[area]
            pixels[..., 3] = alpha[area]
            return area, pixels

        area, pixels = cut(alpha=np.where(is_moving | is_wrong, 255, 0).astype(np.uint8))
        picture, result = encoded(pixels=pixels)
        if is_moving.any() and len(picture) > LARGE_FRAME:
            alpha = np.where(changed_blocks(is_changed=is_moving, margin=1), MARGIN_ALPHA, 0).astype(np.uint8)
            alpha[changed_blocks(is_changed=is_moving)] = 255
            lossy_area, pixels = cut(alpha=alpha)
            smaller, lossy_result = encoded(pixels=pixels, quality=LOSSY)
            if len(smaller) < len(picture) * WORTH_LOSING:
                area, picture, result = lossy_area, smaller, lossy_result

        shown[area] = np.where(result[..., 3:] > MARGIN_ALPHA, result, shown[area])
        parts.append(
            [
                area[1].start,
                area[0].start,
                area[1].stop - area[1].start,
                area[0].stop - area[0].start,
                milliseconds,
                picture,
            ],
        )

    height, width = previous.shape[:2]
    canvas = three_bytes(width - 1) + three_bytes(height - 1)
    body = b"WEBP" + chunk(name=b"VP8X", body=bytes([HAS_ALPHA | IS_ANIMATED, 0, 0, 0]) + canvas)

    # -- The background, and how many times to play, where 0 is for ever
    body += chunk(name=b"ANIM", body=struct.pack("<IH", 0, 0))
    for left, top, width, height, duration, picture in parts:
        header = b"".join(
            three_bytes(int(value))
            for value in (left // 2, top // 2, width - 1, height - 1, duration)
        )
        body += chunk(name=b"ANMF", body=header + b"\0" + picture)

    data = chunk(name=b"RIFF", body=body)
    with open(path, "wb") as file:
        file.write(data)
    return len(data)
