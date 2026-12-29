"""
This holds the BorderedContainer, which groups a set of widgets inside a rounded
border. Each widget is added with a label so that it can be found, shown or hidden
again later. The container can also be given a label of its own, which is written
outside of the border.
"""
from Qt import QtCore
from Qt import QtGui
from Qt import QtWidgets


# ----------------------------------------------------------------------------------------------------------------------
class ContainerLabel(QtWidgets.QWidget):
    """
    The text beside a BorderedContainer. It is written along the top or bottom, or
    turned to read upwards when it is on the left or right.
    """

    # -- The gap between the text and the border
    GAP = 4

    # -- How far below the top of the border turned text ends, which is past its
    # -- rounded corner
    TOP_INSET = 3

    FONT_SIZE = 8

    # -- The sides on which the text is turned
    VERTICAL_LOCATIONS = (
        QtCore.Qt.AlignLeft,
        QtCore.Qt.AlignRight,
    )

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget = None):
        """
        Sets up the label with no text, along the top.

        Args:
            parent: The parent widget.

        """
        super(ContainerLabel, self).__init__(parent)

        font = self.font()
        font.setPointSize(self.FONT_SIZE)
        self.setFont(font)

        self._text = ""
        self._location = QtCore.Qt.AlignTop

    # ------------------------------------------------------------------------------------------------------------------
    def text(self) -> str:
        """
        What the label says.

        Returns:
            The text.

        """
        return self._text

    # ------------------------------------------------------------------------------------------------------------------
    def set_text(self, text: str):
        """
        Changes what the label says.

        Args:
            text: The new text.

        """
        self._text = text
        self.updateGeometry()
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def location(self) -> QtCore.Qt.AlignmentFlag:
        """
        The side of the border the label is on.

        Returns:
            The location.

        """
        return self._location

    # ------------------------------------------------------------------------------------------------------------------
    def set_location(self, location: QtCore.Qt.AlignmentFlag):
        """
        Changes which side of the border the label is written for. This turns the
        text, it does not move the widget.

        Args:
            location: The side of the border.

        """
        self._location = location

        # -- It can be longer than its text, but is only ever as thick as it
        along = QtWidgets.QSizePolicy.Minimum
        across = QtWidgets.QSizePolicy.Fixed

        if self.is_vertical():
            self.setSizePolicy(across, along)
        else:
            self.setSizePolicy(along, across)

        self.updateGeometry()
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def is_vertical(self) -> bool:
        """
        Whether the text is turned.

        Returns:
            True if the text reads upwards, False if it is written as normal.

        """
        return self._location in self.VERTICAL_LOCATIONS

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:
        """
        The space the text needs, along with the gap between it and the border.

        Returns:
            The size.

        """
        metrics = self.fontMetrics()
        length = metrics.horizontalAdvance(self._text)
        thickness = metrics.height() + self.GAP

        if self.is_vertical():
            return QtCore.QSize(thickness, length + self.TOP_INSET)

        return QtCore.QSize(length, thickness)

    # ------------------------------------------------------------------------------------------------------------------
    def minimumSizeHint(self) -> QtCore.QSize:
        """
        The text is never cut short, so this is the same as the size hint.

        Returns:
            The size.

        """
        return self.sizeHint()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent):
        """
        Writes the text against the outer edge, starting from the left or ending
        just below the top.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))

        metrics = self.fontMetrics()
        length = metrics.horizontalAdvance(self._text)

        # -- The gap is on whichever side of the text the border is
        offset = 0
        if self._location in (QtCore.Qt.AlignRight, QtCore.Qt.AlignBottom):
            offset = self.GAP

        # -- Turned about the point where the text starts, so it ends near the top
        if self.is_vertical():
            painter.translate(0, self.TOP_INSET + length)
            painter.rotate(-90)

        painter.drawText(
            QtCore.QPointF(0, offset + metrics.ascent()),
            self._text,
        )

        painter.end()


# ----------------------------------------------------------------------------------------------------------------------
class BorderedContainer(QtWidgets.QWidget):
    """
    A widget which lays out other widgets in a row (or column) and draws a rounded
    border around them. It can have a label on any side of the border.

    With a depth of more than one there are that many widgets beside each other
    before the next row (or column) of them begins. In a vertical container with a
    depth of two the third widget is below the first:

        1 2
        3 4
        5

    Hiding a widget moves those after it up to close the gap.
    """

    # -- How rounded the corners of the border are
    CORNER_RADIUS = 6

    # -- The (row, column, row span, column span) of the label in the grid, for each
    # -- location. The border is always at 1, 1. The row and column after it take up
    # -- the slack when the label is longer than the border
    LABEL_CELLS = {
        QtCore.Qt.AlignLeft: (1, 0, 2, 1),
        QtCore.Qt.AlignRight: (1, 3, 2, 1),
        QtCore.Qt.AlignTop: (0, 1, 1, 2),
        QtCore.Qt.AlignBottom: (3, 1, 1, 2),
    }

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
            self,
            border_colour: QtGui.QColor = None,
            background_colour: QtGui.QColor = None,
            border_width: float = 1.0,
            orientation: QtCore.Qt.Orientation = QtCore.Qt.Horizontal,
            spacing: int = 4,
            margin: int = 4,
            label: str = None,
            label_location: QtCore.Qt.AlignmentFlag = QtCore.Qt.AlignTop,
            depth: int = 1,
            parent: QtWidgets.QWidget = None,
    ):
        """
        Sets up the container with no widgets in it.

        Args:
            border_colour: The colour of the border. When None the mid colour of the
                palette is used.
            background_colour: The colour inside the border. When None the window
                colour of the palette, slightly darkened, is used.
            border_width: The thickness of the border in pixels.
            orientation: Whether the widgets are laid out in a row or a column.
            spacing: The gap between each widget.
            margin: The gap between the border and the widgets.
            label: The text to show beside the border. When None or empty there is no
                label.
            label_location: The side of the border the label is on, which is one of
                Qt.AlignLeft, Qt.AlignRight, Qt.AlignTop or Qt.AlignBottom. On the
                left and right the text is turned by 90 degrees and the widgets are
                aligned to the top. Otherwise they are aligned to the left.
            depth: How many widgets to put beside each other, across the orientation.
            parent: The parent widget.

        """
        super(BorderedContainer, self).__init__(parent)

        self._border_colour = QtGui.QColor(border_colour) if border_colour is not None else None
        self._background_colour = QtGui.QColor(background_colour) if background_colour is not None else None
        self._border_width = float(border_width)

        # -- The widgets are stored in the order they were added
        self._widgets = dict()
        self._orientation = orientation
        self._depth = max(1, int(depth))

        # -- The labels of those which take up the whole depth
        self._whole_depth_labels = set()

        direction = QtWidgets.QBoxLayout.LeftToRight
        if orientation == QtCore.Qt.Vertical:
            direction = QtWidgets.QBoxLayout.TopToBottom

        self._layout = QtWidgets.QGridLayout() if self._depth > 1 else QtWidgets.QBoxLayout(direction)
        self._layout.setSpacing(spacing)
        self._layout.setContentsMargins(margin, margin, margin, margin)

        # -- The widgets are laid out within a grid, which has room for the label
        # -- on each side of them
        self._grid = QtWidgets.QGridLayout()
        self._grid.setSpacing(0)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.addLayout(self._layout, 1, 1)
        self.setLayout(self._grid)

        self._label = ContainerLabel(parent=self)
        self._label.set_text(label or "")
        self.set_label_location(label_location)

        self.setSizePolicy(
            QtWidgets.QSizePolicy.Maximum,
            QtWidgets.QSizePolicy.Maximum,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def label(self) -> str:
        """
        The label of the container itself. See labels for those of its widgets.

        Returns:
            The label, which is empty if there is none.

        """
        return self._label.text()

    # ------------------------------------------------------------------------------------------------------------------
    def set_label(self, label: str):
        """
        Changes the label of the container.

        Args:
            label: The new label, or None for no label.

        """
        self._label.set_text(label or "")
        self._update_label()

    # ------------------------------------------------------------------------------------------------------------------
    def label_location(self) -> QtCore.Qt.AlignmentFlag:
        """
        The side of the border the label is on.

        Returns:
            Qt.AlignLeft, Qt.AlignRight, Qt.AlignTop or Qt.AlignBottom.

        """
        return self._label.location()

    # ------------------------------------------------------------------------------------------------------------------
    def set_label_location(self, location: QtCore.Qt.AlignmentFlag):
        """
        Moves the label to another side of the border.

        Args:
            location: Qt.AlignLeft, Qt.AlignRight, Qt.AlignTop or Qt.AlignBottom.

        """
        if location not in self.LABEL_CELLS:
            raise ValueError(f"The label can not be at {location!r}, only the left, right, top or bottom")

        self._label.set_location(location)
        self._grid.removeWidget(self._label)
        self._grid.addWidget(self._label, *self.LABEL_CELLS[location])
        self._update_label()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_label(self):
        """
        Shows the label if there is one, and aligns the widgets to suit it.

        """
        has_label = bool(self._label.text())
        is_vertical = self._label.is_vertical()
        self._label.setVisible(has_label)

        # -- Any space left over goes after the border, below it or to its right
        self._grid.setRowStretch(2, int(has_label and is_vertical))
        self._grid.setColumnStretch(2, int(has_label and not is_vertical))
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def border_colour(self) -> QtGui.QColor:
        """
        The colour the border is drawn in.

        Returns:
            The border colour.

        """
        if self._border_colour is not None:
            return QtGui.QColor(self._border_colour)

        return self.palette().color(QtGui.QPalette.Mid)

    # ------------------------------------------------------------------------------------------------------------------
    def set_border_colour(self, colour: QtGui.QColor):
        """
        Changes the colour of the border.

        Args:
            colour: The new border colour, or None to use the palette.

        """
        self._border_colour = QtGui.QColor(colour) if colour is not None else None
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def background_colour(self) -> QtGui.QColor:
        """
        The colour inside the border.

        Returns:
            The background colour.

        """
        if self._background_colour is not None:
            return QtGui.QColor(self._background_colour)

        return self.palette().color(QtGui.QPalette.Window).darker(115)

    # ------------------------------------------------------------------------------------------------------------------
    def set_background_colour(self, colour: QtGui.QColor):
        """
        Changes the colour inside the border.

        Args:
            colour: The new background colour, or None to use the palette.

        """
        self._background_colour = QtGui.QColor(colour) if colour is not None else None
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def border_width(self) -> float:
        """
        The thickness of the border.

        Returns:
            The border width in pixels.

        """
        return self._border_width

    # ------------------------------------------------------------------------------------------------------------------
    def set_border_width(self, width: float):
        """
        Changes the thickness of the border.

        Args:
            width: The new border width in pixels.

        """
        self._border_width = float(width)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def depth(self) -> int:
        """
        How many widgets are beside each other.

        Returns:
            The depth, which is at least 1.

        """
        return self._depth

    # ------------------------------------------------------------------------------------------------------------------
    def add_widget(self, widget: QtWidgets.QWidget, label: str, whole_depth: bool = False) -> QtWidgets.QWidget:
        """
        Adds a widget to the end of the container.

        Args:
            widget: The widget to add.
            label: The label the widget can be found by. It must be unique within
                this container.
            whole_depth: Whether it has a row (or column) of its own.

        Returns:
            The widget which was added.

        """
        if label in self._widgets:
            raise ValueError(f"A widget with the label {label!r} has already been added")

        self._widgets[label] = widget
        if self._depth == 1:
            self._layout.addWidget(widget)
            return widget

        if whole_depth:
            self._whole_depth_labels.add(label)
        widget.installEventFilter(self)
        self._arrange()

        return widget

    # ------------------------------------------------------------------------------------------------------------------
    def remove_widget_by_label(self, label: str) -> QtWidgets.QWidget:
        """
        Takes a widget out of the container. The widget is not deleted, it is just
        un-parented from the container.

        Args:
            label: The label the widget was added with.

        Returns:
            The widget which was removed, or None if there was no widget with that
            label.

        """
        widget = self._widgets.pop(label, None)

        if widget is None:
            return None

        self._layout.removeWidget(widget)
        widget.removeEventFilter(self)
        widget.setParent(None)
        self._whole_depth_labels.discard(label)
        self._arrange()

        return widget

    # ------------------------------------------------------------------------------------------------------------------
    def widgets(self) -> list:
        """
        All the widgets in the container.

        Returns:
            The widgets, in the order they were added.

        """
        return list(self._widgets.values())

    # ------------------------------------------------------------------------------------------------------------------
    def labels(self) -> list:
        """
        The labels of all the widgets in the container.

        Returns:
            The labels, in the order the widgets were added.

        """
        return list(self._widgets.keys())

    # ------------------------------------------------------------------------------------------------------------------
    def widget_by_label(self, label: str) -> QtWidgets.QWidget:
        """
        Finds a widget by the label it was added with.

        Args:
            label: The label the widget was added with.

        Returns:
            The widget, or None if there is no widget with that label.

        """
        return self._widgets.get(label)

    # ------------------------------------------------------------------------------------------------------------------
    def show_widget_by_label(self, label: str) -> bool:
        """
        Shows the widget with the given label.

        Args:
            label: The label the widget was added with.

        Returns:
            True if a widget was found, False otherwise.

        """
        return self._set_widget_visible(label=label, visible=True)

    # ------------------------------------------------------------------------------------------------------------------
    def hide_widget_by_label(self, label: str) -> bool:
        """
        Hides the widget with the given label. The container shrinks to close the gap.

        Args:
            label: The label the widget was added with.

        Returns:
            True if a widget was found, False otherwise.

        """
        return self._set_widget_visible(label=label, visible=False)

    # ------------------------------------------------------------------------------------------------------------------
    def _set_widget_visible(self, label: str, visible: bool) -> bool:
        """
        Shows or hides the widget with the given label.

        Args:
            label: The label the widget was added with.
            visible: Whether the widget should be shown.

        Returns:
            True if a widget was found, False otherwise.

        """
        widget = self._widgets.get(label)

        if widget is None:
            return False

        widget.setVisible(visible)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """
        Moves the widgets up when one of them is hidden, and back when it is shown.

        Args:
            watched: The widget.
            event: What happened to it.

        Returns:
            False, as the widget still gets the event.

        """
        if event.type() in (QtCore.QEvent.ShowToParent, QtCore.QEvent.HideToParent):
            self._arrange()
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def _arrange(self):
        """
        Puts the widgets which are not hidden in their places, when there is more
        than one beside another. With too few of them to fill the depth, there is
        still room for the others.

        """
        if self._depth == 1:
            return

        for widget in self._widgets.values():
            self._layout.removeWidget(widget)

        along, across = 0, 0
        used, widest = 0, QtCore.QSize(0, 0)
        for label, widget in self._widgets.items():
            if widget.isHidden() and widget.testAttribute(QtCore.Qt.WA_WState_ExplicitShowHide):
                continue

            span = self._depth if label in self._whole_depth_labels else 1
            if across + span > self._depth:
                along, across = along + 1, 0

            if self._orientation == QtCore.Qt.Vertical:
                self._layout.addWidget(widget, along, across, 1, span)
            else:
                self._layout.addWidget(widget, across, along, span, 1)
            across += span
            used = max(used, across)
            if span == 1:
                size = widget.sizeHint().expandedTo(widget.minimumSize()).boundedTo(widget.maximumSize())
                widest = widest.expandedTo(size)

        # -- Qt leaves out the space beside a place with nothing in it
        widest += QtCore.QSize(self._layout.spacing(), self._layout.spacing())
        for place in range(self._depth):
            room = widest if place >= used > 0 else QtCore.QSize(0, 0)
            if self._orientation == QtCore.Qt.Vertical:
                self._layout.setColumnMinimumWidth(place, room.width())
            else:
                self._layout.setRowMinimumHeight(place, room.height())

    # ------------------------------------------------------------------------------------------------------------------
    def _border_rect(self) -> QtCore.QRect:
        """
        Where the border goes, which is around the widgets but not the label.

        Returns:
            The rectangle, which is the whole container when there is no label.

        """
        if not self._label.text():
            return self.rect()

        return self._layout.geometry()

    # ------------------------------------------------------------------------------------------------------------------
    def event(self, event: QtCore.QEvent) -> bool:
        """
        Repaints when the widgets are laid out again. The border can change size
        while the container does not, if the label is the longer of the two.

        Args:
            event: The event.

        Returns:
            True if the event was handled.

        """
        if event.type() == QtCore.QEvent.LayoutRequest:
            self.update()

        return super(BorderedContainer, self).event(event)

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent):
        """
        Paints the rounded background and border behind the widgets.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        # -- Inset by half the pen so the whole border sits inside the widget
        inset = self._border_width * 0.5
        rect = QtCore.QRectF(self._border_rect()).adjusted(inset, inset, -inset, -inset)

        pen = QtGui.QPen(self.border_colour(), self._border_width)
        if self._border_width <= 0:
            pen = QtGui.QPen(QtCore.Qt.NoPen)

        painter.setPen(pen)
        painter.setBrush(self.background_colour())
        painter.drawRoundedRect(
            rect,
            self.CORNER_RADIUS,
            self.CORNER_RADIUS,
        )

        painter.end()
