"""
Helpers for building pixmaps which the widgets draw.
"""
from Qt import QtCore
from Qt import QtGui

# -- The shadow behind an icon: how far below the icon it is, and how far its edge
# -- is blurred, in logical pixels
DROP_SHADOW_COLOUR = QtGui.QColor(0, 0, 0, 220)
DROP_SHADOW_DROP = 1.0
DROP_SHADOW_BLUR = 1.0

# -- How much darker the blurred shadow is made, as blurring all but loses the
# -- thin lines which most icons are made of
DROP_SHADOW_STRENGTH = 2.0

# -- The space added on every side of an icon to fit its shadow, in logical pixels
DROP_SHADOW_MARGIN = 2

# -- How much each of the moved copies counts, along one axis, when blurring
BLUR_WEIGHTS = (1, 4, 6, 4, 1)


# ----------------------------------------------------------------------------------------------------------------------
def tinted_pixmap(
        path: str,
        size: QtCore.QSize,
        colour: QtGui.QColor = None,
        device_pixel_ratio: float = 1.0,
) -> QtGui.QPixmap:
    """
    Loads the icon at the given path, scaled to fit the given size, and fills every
    visible pixel of it with the given colour while keeping its alpha.

    Args:
        path: The file path of the icon image.
        size: The size, in logical pixels, which the icon should fit within.
        colour: The colour to tint the icon with. When None the icon is left as it is.
        device_pixel_ratio: The pixel ratio of the screen being drawn to, so that the
            icon stays sharp on high dpi screens.

    Returns:
        The tinted pixmap. This is a null pixmap if the icon could not be loaded.

    """
    # -- Going through QIcon means svg files are rendered at the requested size
    # -- rather than being scaled up from a small bitmap. It has to be told the ratio,
    # -- as it otherwise uses that of the application on top of the size it is given
    pixmap = QtGui.QIcon(path).pixmap(size, device_pixel_ratio)

    if pixmap.isNull():
        return pixmap

    pixmap.setDevicePixelRatio(device_pixel_ratio)

    if colour is None:
        return pixmap

    # -- Paint the colour over the icon, only where the icon already has pixels
    painter = QtGui.QPainter(pixmap)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    painter.fillRect(pixmap.rect(), colour)
    painter.end()

    return pixmap


# ----------------------------------------------------------------------------------------------------------------------
def drop_shadowed_pixmap(pixmap: QtGui.QPixmap) -> QtGui.QPixmap:
    """
    Draws a soft dark shadow behind an icon, in the shape of whatever is visible in
    it. The icon itself stays the same size, so the result is larger than the given
    pixmap by DROP_SHADOW_MARGIN on every side.

    Args:
        pixmap: The icon, already in the colour it should be.

    Returns:
        The icon with its shadow. A null pixmap is returned as it is.

    """
    if pixmap.isNull():
        return pixmap

    # -- Everything here is in the pixels of the pixmap, not in logical pixels
    ratio = pixmap.devicePixelRatio()
    growth = int(2 * DROP_SHADOW_MARGIN * ratio)
    size = pixmap.size() + QtCore.QSize(growth, growth)
    source = QtCore.QRectF(pixmap.rect())
    target = source.translated(growth // 2, growth // 2)

    # -- Blur the icon by adding up faint copies of it, each moved a little
    shadow = QtGui.QImage(size, QtGui.QImage.Format_ARGB32_Premultiplied)
    shadow.fill(QtCore.Qt.transparent)

    step = DROP_SHADOW_BLUR * ratio / (len(BLUR_WEIGHTS) // 2)
    middle = len(BLUR_WEIGHTS) // 2
    total = sum(BLUR_WEIGHTS) ** 2

    painter = QtGui.QPainter(shadow)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_Plus)

    for row, row_weight in enumerate(BLUR_WEIGHTS):
        for column, column_weight in enumerate(BLUR_WEIGHTS):
            painter.setOpacity(DROP_SHADOW_STRENGTH * row_weight * column_weight / total)
            painter.drawPixmap(
                target.translated(
                    (column - middle) * step,
                    (row - middle) * step + DROP_SHADOW_DROP * ratio,
                ),
                pixmap,
                source,
            )

    # -- Only the alpha of the copies is wanted, not their colour
    painter.setOpacity(1.0)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    painter.fillRect(shadow.rect(), DROP_SHADOW_COLOUR)
    painter.end()

    result = QtGui.QPixmap.fromImage(shadow)
    painter = QtGui.QPainter(result)
    painter.drawPixmap(target, pixmap, source)
    painter.end()

    result.setDevicePixelRatio(ratio)
    return result
