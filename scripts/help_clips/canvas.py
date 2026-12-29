"""
Draws the parts which the clips are made of: meshes, bones, brushes, the mouse, and what
is written round them. The colours are those of the application, so the clips match what
the viewport and the tools look like.
"""
import functools
from collections.abc import Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui

from skinned_alive import resources
from skinned_alive.extensions.libraries.plugins.skinning import HEAT_RAMP_PREFERENCES
from skinned_alive.extensions.tools.plugins.weight_brush import RING_COLOUR
from skinned_alive.ui.widgets.supporting import theme

from shapes import Mesh

# -- The size of the panel's clip, and how many pixels are drawn for each of its own
WIDTH, HEIGHT = 416, 234
SCALE = 2

# -- The background, from the middle to the corners
BACKGROUND = (0.175, 0.182, 0.200)
BACKGROUND_EDGE = (0.128, 0.132, 0.146)

WHITE = (1.0, 1.0, 1.0)
GREY = (0.52, 0.54, 0.58)
WIRE = (0.44, 0.47, 0.55)

# -- Where the row of options is, and where the pictures end above it
OPTIONS_TOP = 205


# ----------------------------------------------------------------------------------------------------------------------
def rgb(colour: Any) -> np.ndarray:
    """
    Gives a colour as numbers.

    Args:
        colour: A QColor, or anything which makes one.

    Returns:
        Its red, green and blue, from 0 to 1.

    """
    return np.array(QtGui.QColor(colour).getRgbF()[:3])


# -- What stands for each bone where several are shown at once, which are teal and the colours of
# -- some of the domains
BONE_COLOURS = np.array(
    [
        rgb("#6cbcae"),
        *(
            rgb(theme.domain_colour([domain]))
            for domain in ("transformation", "painting", "creation", "selection")
        ),
    ],
)

RAMP = np.array(
    [
        preference.default_value[:3]
        for preference in HEAT_RAMP_PREFERENCES
    ],
)


# ----------------------------------------------------------------------------------------------------------------------
def heat(values: Any) -> np.ndarray:
    """
    Gives the colour which the viewport shows for a weight.

    Args:
        values: The weights, from 0 to 1.

    Returns:
        A row of red, green and blue for each.

    """
    stops = np.linspace(0.0, 1.0, len(RAMP))
    return np.stack(
        [
            np.interp(values, stops, channel)
            for channel in RAMP.T
        ],
        axis=-1,
    )


# ----------------------------------------------------------------------------------------------------------------------
def mix(first: Any, second: Any, amount: Any) -> np.ndarray:
    """
    Goes from one colour, or list of colours, to another.

    Args:
        first: What there is at 0.
        second: What there is at 1.
        amount: How far to go, which can be one for each.

    Returns:
        The colours.

    """
    amount = np.asarray(amount, dtype=np.float64)
    if amount.ndim:
        amount = amount[:, np.newaxis]
    return np.asarray(first) * (1.0 - amount) + np.asarray(second) * amount


# ----------------------------------------------------------------------------------------------------------------------
def qcolour(colour: Any, opacity: float = 1.0) -> QtGui.QColor:
    """
    Makes a QColor.

    Args:
        colour: Red, green and blue, from 0 to 1.
        opacity: How solid it is, from 0 to 1.

    Returns:
        The QColor.

    """
    red, green, blue = (
        float(min(max(part, 0.0), 1.0))
        for part in colour
    )
    return QtGui.QColor.fromRgbF(red, green, blue, min(max(float(opacity), 0.0), 1.0))


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def icon(name: str, colour: str, size: int) -> QtGui.QImage:
    """
    Draws an icon of the application in one colour.

    Args:
        name: The name of the icon.
        colour: The colour, such as "#ffffff".
        size: How large it is.

    Returns:
        The picture.

    """
    from PySide6 import QtSvg
    image = QtGui.QImage(size * SCALE, size * SCALE, QtGui.QImage.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QtGui.QPainter(image)
    QtSvg.QSvgRenderer(resources.icon(name)).render(painter)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    painter.fillRect(image.rect(), QtGui.QColor(colour))
    painter.end()
    return image


# ----------------------------------------------------------------------------------------------------------------------
class Canvas:
    """
    One picture of a clip, in the pixels of the panel.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, domain: str):
        """
        Starts a picture with only the background.

        Args:
            domain: The domain of the tool, whose colour is used for what stands out.

        """
        self.colour = rgb(theme.domain_colour([domain]))
        self.image = QtGui.QImage(WIDTH * SCALE, HEIGHT * SCALE, QtGui.QImage.Format_ARGB32_Premultiplied)
        self.painter = QtGui.QPainter(self.image)
        self.painter.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        self.painter.scale(SCALE, SCALE)

        shade = QtGui.QRadialGradient(WIDTH / 2, HEIGHT / 2, WIDTH * 0.6)
        shade.setColorAt(0.0, qcolour(BACKGROUND))
        shade.setColorAt(1.0, qcolour(BACKGROUND_EDGE))
        self.painter.fillRect(QtCore.QRectF(0, 0, WIDTH, HEIGHT), shade)

    # ------------------------------------------------------------------------------------------------------------------
    def pixels(self) -> np.ndarray:
        """
        Finishes the picture.

        Returns:
            Blue, green, red and alpha for each pixel.

        """
        self.painter.end()
        pixels = np.frombuffer(self.image.constBits(), dtype=np.uint8)
        return pixels.reshape(HEIGHT * SCALE, WIDTH * SCALE, 4).copy()

    # -- Simple shapes
    # ------------------------------------------------------------------------------------------------------------------
    def pen(self, colour: Any, width: float = 1.0, opacity: float = 1.0, dashed: bool = False) -> None:
        """
        Sets how lines are drawn, with nothing filled in.

        Args:
            colour: The colour.
            width: How thick they are.
            opacity: How solid they are.
            dashed: Whether they are dashed.

        """
        pen = QtGui.QPen(qcolour(colour, opacity), width)
        pen.setCapStyle(QtCore.Qt.FlatCap if dashed else QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        if dashed:
            pen.setDashPattern([4.0 / width, 3.0 / width])
        self.painter.setPen(pen)
        self.painter.setBrush(QtCore.Qt.NoBrush)

    # ------------------------------------------------------------------------------------------------------------------
    def fill(self, colour: Any, opacity: float = 1.0) -> None:
        """
        Sets how shapes are filled in, with no line round them.

        Args:
            colour: The colour.
            opacity: How solid they are.

        """
        self.painter.setPen(QtCore.Qt.NoPen)
        self.painter.setBrush(qcolour(colour, opacity))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def brush_for(colour: Any, opacity: float = 1.0) -> QtGui.QBrush:
        """
        Makes what fills in a shape, for one which has a line round it as well.

        Args:
            colour: The colour.
            opacity: How solid it is.

        Returns:
            The brush.

        """
        return QtGui.QBrush(qcolour(colour, opacity))

    # ------------------------------------------------------------------------------------------------------------------
    def line(self, points: Any, colour: Any = WHITE, width: float = 1.5, opacity: float = 1.0, dashed: bool = False):
        """
        Draws a line through some points.

        Args:
            points: The points.
            colour: The colour.
            width: How thick it is.
            opacity: How solid it is.
            dashed: Whether it is dashed.

        """
        if opacity <= 0.0 or len(points) < 2:
            return
        self.pen(colour=colour, width=width, opacity=opacity, dashed=dashed)
        self.painter.drawPolyline(self.polygon(points=points))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def polygon(points: Any) -> QtGui.QPolygonF:
        """
        Turns points into what Qt draws.

        Args:
            points: The x and y of each.

        Returns:
            The polygon.

        """
        return QtGui.QPolygonF(
            [
                QtCore.QPointF(float(x), float(y))
                for x, y in points
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def dot(self, point: Any, radius: float, colour: Any, opacity: float = 1.0) -> None:
        """
        Draws a filled circle.

        Args:
            point: The middle.
            radius: How large it is.
            colour: The colour.
            opacity: How solid it is.

        """
        self.fill(colour=colour, opacity=opacity)
        self.painter.drawEllipse(QtCore.QPointF(*map(float, point)), radius, radius)

    # ------------------------------------------------------------------------------------------------------------------
    def circle(self, point: Any, radius: float, colour: Any = WHITE, width: float = 1.5, opacity: float = 1.0) -> None:
        """
        Draws the outline of a circle.

        Args:
            point: The middle.
            radius: How large it is.
            colour: The colour.
            width: How thick the line is.
            opacity: How solid it is.

        """
        if opacity <= 0.0:
            return
        self.pen(colour=colour, width=width, opacity=opacity)
        self.painter.drawEllipse(QtCore.QPointF(*map(float, point)), radius, radius)

    # ------------------------------------------------------------------------------------------------------------------
    def box(self, area: Sequence[float], colour: Any, opacity: float = 1.0, radius: float = 4.0, edge: Any = None):
        """
        Draws a filled box with round corners.

        Args:
            area: The left, top, width and height.
            colour: The colour.
            opacity: How solid it is.
            radius: How round the corners are.
            edge: The colour of the line round it, or None for no line.

        """
        self.painter.setPen(QtCore.Qt.NoPen if edge is None else QtGui.QPen(qcolour(edge, opacity), 1.0))
        self.painter.setBrush(qcolour(colour, opacity))
        self.painter.drawRoundedRect(QtCore.QRectF(*map(float, area)), radius, radius)

    # ------------------------------------------------------------------------------------------------------------------
    def arrow(self, start: Any, end: Any, colour: Any = WHITE, width: float = 2.0, opacity: float = 1.0) -> None:
        """
        Draws an arrow.

        Args:
            start: Where it comes from.
            end: Where its point is.
            colour: The colour.
            width: How thick it is.
            opacity: How solid it is.

        """
        start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
        length = np.linalg.norm(end - start)
        if opacity <= 0.0 or length < 1.0:
            return
        along = (end - start) / length
        sideways = np.array([-along[1], along[0]])
        head = min(width * 3.4, length)
        self.line(points=[start, end - along * head * 0.8], colour=colour, width=width, opacity=opacity)
        self.fill(colour=colour, opacity=opacity)
        self.painter.drawPolygon(
            self.polygon(
                points=[
                    end,
                    end - along * head + sideways * head * 0.55,
                    end - along * head - sideways * head * 0.55,
                ],
            ),
        )

    # -- Text
    # ------------------------------------------------------------------------------------------------------------------
    def text(
        self,
        point: Any,
        text: str,
        colour: Any = None,
        size: int = 11,
        bold: bool = False,
        align: str = "left",
        opacity: float = 1.0,
    ) -> float:
        """
        Writes some text.

        Args:
            point: Where the left, middle or right of its line is, by align, with y in
                the middle of the text.
            text: What to write.
            colour: The colour, or None for that of plain text.
            size: How tall the font is, in pixels.
            bold: Whether it is bold.
            align: "left", "centre" or "right".
            opacity: How solid it is.

        Returns:
            How wide it is.

        """
        font = QtGui.QFont("Segoe UI")
        font.setPixelSize(size)
        font.setWeight(QtGui.QFont.DemiBold if bold else QtGui.QFont.Normal)
        font.setHintingPreference(QtGui.QFont.PreferNoHinting)
        metrics = QtGui.QFontMetricsF(font)
        width = metrics.horizontalAdvance(text)
        x = float(point[0]) - {"left": 0.0, "centre": width / 2, "right": width}[align]
        y = float(point[1]) + (metrics.ascent() - metrics.descent()) / 2
        self.painter.setFont(font)
        self.painter.setPen(qcolour(rgb(theme.TEXT) if colour is None else colour, opacity))
        self.painter.drawText(QtCore.QPointF(x, y), text)
        return width

    # ------------------------------------------------------------------------------------------------------------------
    def caption(self, name: str, detail: str = "", opacity: float = 1.0) -> None:
        """
        Writes what is going on in the top left.

        Args:
            name: The name of it, which stands out.
            detail: What to say about it.
            opacity: How solid the detail is, for fading it in.

        """
        width = self.text(point=(12, 17), text=name, colour=mix(self.colour, WHITE, 0.25), size=13, bold=True)
        if detail:
            self.text(point=(12 + width + 8, 17), text=detail, size=12, opacity=opacity)

    # ------------------------------------------------------------------------------------------------------------------
    def tag(self, point: Any, text: str, colour: Any, opacity: float = 1.0) -> None:
        """
        Writes a name on a coloured background.

        Args:
            point: The middle of it.
            text: The name.
            colour: The colour of the background.
            opacity: How solid it is.

        """
        if opacity <= 0.0:
            return
        font = QtGui.QFont("Segoe UI")
        font.setPixelSize(11)
        font.setWeight(QtGui.QFont.DemiBold)
        width = QtGui.QFontMetricsF(font).horizontalAdvance(text) + 12
        self.box(area=(point[0] - width / 2, point[1] - 8, width, 16), colour=colour, opacity=opacity)
        self.text(
            point=point,
            text=text,
            colour=(0.08, 0.08, 0.10),
            size=11,
            bold=True,
            align="centre",
            opacity=opacity,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def options(self, choices: Sequence[tuple[str, str]], active: Sequence[int], labels: bool = False) -> None:
        """
        Draws the choices of a setting along the bottom, as the buttons of the tools
        look, with those which are on lit up.

        Args:
            choices: The name of the icon, and the label, of each.
            active: Which are on.
            labels: Whether to write the labels.

        """
        font = QtGui.QFont("Segoe UI")
        font.setPixelSize(11)
        metrics = QtGui.QFontMetricsF(font)
        widths = [
            30.0 + (metrics.horizontalAdvance(label) + 6.0 if labels else 0.0)
            for _, label in choices
        ]
        x = (WIDTH - sum(widths) - 4.0 * (len(widths) - 1)) / 2
        for index, ((name, label), width) in enumerate(zip(choices, widths)):
            is_active = index in active
            colour = self.colour if is_active else rgb(theme.TEXT_DIM)
            self.box(
                area=(x, OPTIONS_TOP, width, 22),
                colour=mix(rgb(theme.BUTTON), self.colour, 0.28 if is_active else 0.0),
                edge=mix(rgb(theme.BUTTON), self.colour, 0.85) if is_active else rgb(theme.LINE),
            )
            self.icon(point=(x + 15, OPTIONS_TOP + 11), name=name, colour=colour)
            if labels:
                self.text(
                    point=(x + 27, OPTIONS_TOP + 11),
                    text=label,
                    colour=WHITE if is_active else rgb(theme.TEXT_DIM),
                )
            x += width + 4.0

    # ------------------------------------------------------------------------------------------------------------------
    def icon(self, point: Any, name: str, colour: Any = WHITE, size: int = 16) -> None:
        """
        Draws an icon of the application.

        Args:
            point: The middle of it.
            name: The name of the icon.
            colour: The colour.
            size: How large it is.

        """
        image = icon(name=name, colour=qcolour(colour).name(), size=size)
        self.painter.drawImage(
            QtCore.QRectF(float(point[0]) - size / 2, float(point[1]) - size / 2, size, size),
            image,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def ramp(self, point: Any = (404, 17), width: float = 70.0) -> None:
        """
        Draws what the colours of weights mean.

        Args:
            point: The right hand end, and the middle of its height.
            width: How wide it is, without the numbers.

        """
        right, y = point
        number = self.text(point=(right, y), text="1", colour=GREY, size=11, align="right")
        area = QtCore.QRectF(right - number - 5 - width, y - 3, width, 6)
        shade = QtGui.QLinearGradient(area.topLeft(), area.topRight())
        for index, colour in enumerate(RAMP):
            shade.setColorAt(index / (len(RAMP) - 1), qcolour(colour))
        self.painter.setPen(QtCore.Qt.NoPen)
        self.painter.setBrush(shade)
        self.painter.drawRoundedRect(area, 3, 3)
        self.text(point=(area.left() - 5, y), text="0", colour=GREY, size=11, align="right")

    # ------------------------------------------------------------------------------------------------------------------
    def slider(self, area: Sequence[float], amount: float, text: str) -> None:
        """
        Draws a setting which is a number, filled up to its value.

        Args:
            area: The left, top, width and height.
            amount: How full it is, from 0 to 1.
            text: The value, as it is written.

        """
        left, top, width, height = area
        self.box(area=area, colour=rgb(theme.FIELD), edge=mix(rgb(theme.FIELD), self.colour, 0.6))
        self.painter.save()
        self.painter.setClipRect(QtCore.QRectF(left, top, width * amount, height))
        self.box(area=area, colour=mix(rgb(theme.FIELD), self.colour, 0.6))
        self.painter.restore()
        self.text(point=(left + width / 2, top + height / 2), text=text, colour=WHITE, bold=True, align="centre")

    # -- What is in the viewport
    # ------------------------------------------------------------------------------------------------------------------
    def mesh(
        self,
        mesh: Mesh,
        colours: np.ndarray,
        points: np.ndarray | None = None,
        radius: float = 2.6,
        selected: Any = None,
        surface: float = 0.42,
    ) -> None:
        """
        Draws a mesh, with a dim surface and a bright dot for each vertex.

        Args:
            mesh: The mesh.
            colours: The colour of each vertex.
            points: Where the vertices are, if they have moved.
            radius: How large the dots are.
            selected: How selected each vertex is, from 0 to 1, which gives it a white
                ring. None is for none of them.
            surface: How bright the surface is.

        """
        points = mesh.points if points is None else points
        faces = mix((0.10, 0.105, 0.12), colours[mesh.faces].mean(axis=1), surface)
        lines = mix(faces, WIRE, 0.32)
        for corners, colour, line in zip(points[mesh.faces], faces, lines):
            self.painter.setPen(QtGui.QPen(qcolour(line), 0.6))
            self.painter.setBrush(qcolour(colour))
            self.painter.drawPolygon(self.polygon(points=corners))

        for index, (point, colour) in enumerate(zip(points, colours)):
            self.dot(point=point, radius=radius, colour=colour)
            if selected is not None and selected[index] > 0.0:
                self.circle(
                    point=point,
                    radius=radius + 1.3 + (1.0 - selected[index]) * 3.0,
                    width=1.1,
                    opacity=selected[index],
                )

    # ------------------------------------------------------------------------------------------------------------------
    def bone(self, start: Any, end: Any, colour: Any, size: float = 6.0, glow: float = 0.0) -> None:
        """
        Draws a bone, from its joint to the next.

        Args:
            start: Where its joint is.
            end: Where it points.
            colour: The colour.
            size: How large the joint is.
            glow: How much it stands out, from 0 to 1.

        """
        start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
        line = end - start
        sideways = np.array([-line[1], line[0]]) / max(np.linalg.norm(line), 1e-6)
        widest = start + line * 0.16
        self.painter.setPen(QtGui.QPen(qcolour((0.05, 0.05, 0.07), 0.9), 1.0))
        for side, shade in ((1.0, 1.0), (-1.0, 0.72)):
            self.painter.setBrush(qcolour(np.asarray(colour) * shade))
            self.painter.drawPolygon(self.polygon(points=[start, widest + sideways * size * side, end]))
        if glow > 0.0:
            self.circle(point=start, radius=size + 2 + glow * 9, colour=colour, width=2.0, opacity=1.0 - glow * 0.8)
        self.dot(point=start, radius=size * 0.85, colour=(0.05, 0.05, 0.07))
        self.dot(point=start, radius=size * 0.85 - 1.0, colour=colour)
        self.dot(point=start, radius=size * 0.34, colour=WHITE)

    # ------------------------------------------------------------------------------------------------------------------
    def brush(self, point: Any, radius: float, opacity: float = 1.0) -> None:
        """
        Draws the circle of the brush.

        Args:
            point: The middle of it.
            radius: How large it is.
            opacity: How solid it is.

        """
        self.circle(point=point, radius=radius, colour=(0.0, 0.0, 0.0), width=3.4, opacity=opacity * 0.45)
        self.circle(point=point, radius=radius, colour=rgb(RING_COLOUR), width=1.8, opacity=opacity)

    # ------------------------------------------------------------------------------------------------------------------
    def cursor(self, point: Any, click: float = 0.0, opacity: float = 1.0) -> None:
        """
        Draws the mouse.

        Args:
            point: Where it points.
            click: How far through a click it is, from 0 to 1, where both ends are not
                clicking.
            opacity: How solid it is.

        """
        if opacity <= 0.0:
            return
        if 0.0 < click < 1.0:
            self.circle(point=point, radius=3 + click * 15, colour=self.colour, width=2.2, opacity=1.0 - click)
        shape = np.array([(0, 0), (0, 14.5), (3.4, 11.4), (5.8, 16.8), (8.3, 15.7), (6.0, 10.4), (10.6, 10.2)])
        self.painter.setPen(QtGui.QPen(qcolour((0.05, 0.05, 0.07), opacity), 1.2))
        self.painter.setBrush(qcolour(WHITE, opacity))
        self.painter.drawPolygon(self.polygon(points=shape + np.asarray(point, dtype=np.float64)))

    # ------------------------------------------------------------------------------------------------------------------
    def mouse(self, point: Any, button: str, amount: float) -> None:
        """
        Draws a mouse with one of its buttons lit up.

        Args:
            point: The middle of it.
            button: "left", "middle" or "right".
            amount: How lit up it is, from 0 to 1.

        """
        x, y = map(float, point)
        width, height, split = 22.0, 32.0, y - 4.0
        outline = QtGui.QPainterPath()
        outline.addRoundedRect(QtCore.QRectF(x - width / 2, y - height / 2, width, height), 10.0, 10.0)
        self.painter.fillPath(outline, qcolour((0.13, 0.135, 0.155)))

        self.painter.save()
        self.painter.setClipPath(outline)
        self.fill(colour=self.colour, opacity=amount)
        if button != "middle":
            left = x - width / 2 if button == "left" else x
            self.painter.drawRect(QtCore.QRectF(left, y - height / 2, width / 2, height / 2 - 4.0))
        self.painter.restore()

        self.pen(colour=GREY, width=1.3)
        self.painter.drawPath(outline)
        self.painter.drawLine(QtCore.QPointF(x - width / 2, split), QtCore.QPointF(x + width / 2, split))
        self.painter.drawLine(QtCore.QPointF(x, y - height / 2), QtCore.QPointF(x, split))
        self.box(area=(x - 2.5, y - 13.0, 5.0, 8.0), colour=(0.13, 0.135, 0.155), radius=2.5, edge=GREY)
        if button == "middle":
            self.box(area=(x - 2.5, y - 13.0, 5.0, 8.0), colour=self.colour, opacity=amount, radius=2.5)

    # ------------------------------------------------------------------------------------------------------------------
    def button(self, point: Any, name: str, presses: Sequence[float], time: float) -> None:
        """
        Draws a button of a tool, and the mouse which presses it.

        Args:
            point: The middle of it.
            name: The name of its icon.
            presses: When it is pressed, in seconds.
            time: The time now.

        """
        since = min(
            time - press if time >= press else 10.0
            for press in presses
        )
        lit = max(1.0 - since / 0.5, 0.0)
        x, y = point
        self.box(
            area=(x - 17, y - 12, 34, 24),
            colour=mix(rgb(theme.BUTTON), self.colour, 0.25 + 0.55 * lit),
            edge=mix(rgb(theme.BUTTON), self.colour, 0.85),
        )
        self.icon(point=point, name=name, colour=mix(self.colour, WHITE, lit))
        self.cursor(point=(x + 5, y + 2), click=since / 0.5)
