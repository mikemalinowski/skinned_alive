"""
This holds the LayeredIconButton, which is the base class for the small square tool
buttons. Whatever a subclass paints as its background is drawn first, and then every
layered icon is drawn over the top of it in the order they were added.

Icons are tinted with the colour of the button, unless an icon was given a colour of
its own when it was added.
"""
from Qt import QtCore
from Qt import QtGui
from Qt import QtWidgets

from ..supporting import pixmaps, theme


# ----------------------------------------------------------------------------------------------------------------------
class LayeredIcon:
    """
    A single icon which is drawn over a LayeredIconButton.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, path: str, colour: QtGui.QColor = None):
        """
        Stores the icon path and the bespoke colour of the icon, if it has one.

        Args:
            path: The file path of the icon image (png, svg etc).
            colour: The bespoke colour for this icon. When None the colour of the
                button is used instead.

        """
        self.path = path
        self.colour = QtGui.QColor(colour) if colour is not None else None


# ----------------------------------------------------------------------------------------------------------------------
class LayeredIconButton(QtWidgets.QAbstractButton):
    """
    A square button which draws a stack of icons over whatever its background is.
    Subclasses paint their own background by re-implementing _paint_background and
    _paint_content, and the layered icons are always drawn last.
    """

    # -- The size of the button when nothing else decides it
    DEFAULT_SIZE = 32

    # -- The gap between the edge of the button and its icons
    ICON_MARGIN = 5

    # -- How rounded the corners of the button are
    CORNER_RADIUS = 4

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, colour: QtGui.QColor = None, parent: QtWidgets.QWidget = None):
        """
        Sets up the button with no layered icons.

        Args:
            colour: The colour which every icon is tinted with, unless the icon has a
                bespoke colour. When None the icons are drawn untinted.
            parent: The parent widget.

        """
        super(LayeredIconButton, self).__init__(parent)

        self._colour = QtGui.QColor(colour) if colour is not None else None
        self._layered_icons = list()
        self._flat = False

        # -- Tinting is not free, so the result is kept until something changes
        self._pixmap_cache = dict()

        self.setAttribute(QtCore.Qt.WA_Hover, True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Fixed,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def colour(self) -> QtGui.QColor:
        """
        The colour which the icons are tinted with.

        Returns:
            The colour of the button, or None if the icons are untinted.

        """
        return self._colour

    # ------------------------------------------------------------------------------------------------------------------
    def set_colour(self, colour: QtGui.QColor):
        """
        Sets the colour which the icons are tinted with and redraws the button.

        Args:
            colour: The new colour, or None to draw the icons untinted.

        """
        self._colour = QtGui.QColor(colour) if colour is not None else None
        self._pixmap_cache.clear()
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def set_flat(self, flat: bool):
        """
        Sets whether the button is a plain body with no outline.

        Args:
            flat: True for no outline.

        """
        self._flat = bool(flat)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def layered_icons(self) -> list:
        """
        The icons which are drawn over the button, in the order they are drawn.

        Returns:
            A copy of the list of LayeredIcon objects.

        """
        return list(self._layered_icons)

    # ------------------------------------------------------------------------------------------------------------------
    def add_layered_icon(self, icon_path: str, colour: QtGui.QColor = None) -> LayeredIcon:
        """
        Adds an icon which is drawn over the top of the button. Icons are drawn in the
        order they are added, so the last one added is on top.

        Args:
            icon_path: The file path of the icon image.
            colour: A bespoke colour for this icon. When None the icon uses the colour
                of the button.

        Returns:
            The LayeredIcon which was added.

        """
        icon = LayeredIcon(path=icon_path, colour=colour)
        self._layered_icons.append(icon)
        self.update()

        return icon

    # ------------------------------------------------------------------------------------------------------------------
    def remove_layered_icon(self, icon: LayeredIcon):
        """
        Removes a layered icon from the button.

        Args:
            icon: The LayeredIcon to remove, as returned by add_layered_icon.

        """
        if icon not in self._layered_icons:
            return

        self._layered_icons.remove(icon)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def clear_layered_icons(self):
        """
        Removes every layered icon from the button.

        """
        self._layered_icons = list()
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def icon_colour(self, icon: LayeredIcon) -> QtGui.QColor:
        """
        Works out which colour an icon should be drawn in.

        Args:
            icon: The LayeredIcon being drawn.

        Returns:
            The bespoke colour of the icon if it has one, otherwise the colour of
            the button. None means the icon is drawn untinted.

        """
        if icon.colour is not None:
            return icon.colour

        return self._colour

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:
        """
        The size the button would like to be.

        Returns:
            A square size of DEFAULT_SIZE.

        """
        return QtCore.QSize(self.DEFAULT_SIZE, self.DEFAULT_SIZE)

    # ------------------------------------------------------------------------------------------------------------------
    def resizeEvent(self, event: QtGui.QResizeEvent):
        """
        Throws away the cached icons, as they were drawn for the old size.

        Args:
            event: The resize event.

        """
        self._pixmap_cache.clear()
        super(LayeredIconButton, self).resizeEvent(event)

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent):
        """
        Paints the background, then any content of the subclass, and then the layered
        icons over the top of all of it.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

        self._paint_background(painter)
        self._paint_content(painter)

        for icon in self._layered_icons:
            self._paint_icon(
                painter=painter,
                path=icon.path,
                colour=self.icon_colour(icon),
            )

        painter.end()

    # ------------------------------------------------------------------------------------------------------------------
    def _button_rect(self) -> QtCore.QRectF:
        """
        The rectangle the body of the button is drawn in. It is inset by half a pixel
        so that a one pixel outline lands on whole pixels.

        Returns:
            The rectangle of the button body.

        """
        return QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

    # ------------------------------------------------------------------------------------------------------------------
    def _background_colour(self) -> QtGui.QColor:
        """
        The fill colour of the button, which reacts to hovering and pressing.

        Returns:
            The fill colour to use.

        """
        colour = self.palette().color(QtGui.QPalette.Button)

        if self.isDown():
            return colour.darker(120)

        if self.underMouse():
            return colour.lighter(125)

        return colour

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter):
        """
        Paints the rounded body of the button. Subclasses can re-implement this to
        draw something else underneath the icons.

        Args:
            painter: The painter, already active on this widget.

        """
        if self._flat:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(theme.BUTTON_HOVER if self.underMouse() or self.isDown() else theme.BUTTON)
            painter.drawRoundedRect(
                self._button_rect(),
                self.CORNER_RADIUS,
                self.CORNER_RADIUS,
            )
            return

        outline = self.palette().color(QtGui.QPalette.Mid)

        painter.setPen(QtGui.QPen(outline, 1))
        painter.setBrush(self._background_colour())
        painter.drawRoundedRect(
            self._button_rect(),
            self.CORNER_RADIUS,
            self.CORNER_RADIUS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter):
        """
        Paints anything that sits between the background and the layered icons. This
        does nothing here, it is there for subclasses to re-implement.

        Args:
            painter: The painter, already active on this widget.

        """
        pass

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_icon(
            self,
            painter: QtGui.QPainter,
            path: str,
            colour: QtGui.QColor = None,
    ):
        """
        Paints a single icon, tinted and centred within the button.

        Args:
            painter: The painter, already active on this widget.
            path: The file path of the icon.
            colour: The colour to tint the icon with, or None to leave it untinted.

        """
        # -- The icon fits within the button, less the margin on each side
        icon_rect = self.rect().adjusted(
            self.ICON_MARGIN,
            self.ICON_MARGIN,
            -self.ICON_MARGIN,
            -self.ICON_MARGIN,
        )

        if icon_rect.width() <= 0 or icon_rect.height() <= 0:
            return

        pixmap = self._cached_pixmap(
            path=path,
            size=icon_rect.size(),
            colour=colour,
        )

        if pixmap.isNull():
            return

        # -- The pixmap keeps its aspect ratio, so centre it within the space
        ratio = pixmap.devicePixelRatio()
        width = pixmap.width() / ratio
        height = pixmap.height() / ratio

        target = QtCore.QRectF(
            icon_rect.x() + (icon_rect.width() - width) * 0.5,
            icon_rect.y() + (icon_rect.height() - height) * 0.5,
            width,
            height,
        )
        painter.drawPixmap(target, pixmap, QtCore.QRectF(pixmap.rect()))

    # ------------------------------------------------------------------------------------------------------------------
    def _cached_pixmap(
            self,
            path: str,
            size: QtCore.QSize,
            colour: QtGui.QColor = None,
    ) -> QtGui.QPixmap:
        """
        Gets the tinted pixmap for an icon with its drop shadow, building it only if
        it has not been built at this size and colour before.

        Args:
            path: The file path of the icon.
            size: The size the icon should fit within, without its shadow.
            colour: The colour to tint the icon with, or None to leave it untinted.

        Returns:
            The tinted pixmap, which is larger than the size by the shadow margin.

        """
        device_pixel_ratio = self.devicePixelRatioF()

        key = (
            path,
            size.width(),
            size.height(),
            colour.rgba() if colour is not None else None,
            device_pixel_ratio,
        )

        if key not in self._pixmap_cache:
            self._pixmap_cache[key] = pixmaps.drop_shadowed_pixmap(
                pixmap=pixmaps.tinted_pixmap(
                    path=path,
                    size=size,
                    colour=colour,
                    device_pixel_ratio=device_pixel_ratio,
                ),
            )

        return self._pixmap_cache[key]
