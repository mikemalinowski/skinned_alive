"""
The panel which shows a page of help beside a widget. It is only given what to show.
See skinned_alive/ui/rich_tool_tips.py for when that is, and where it comes from.
"""
from collections.abc import Sequence
from dataclasses import dataclass

from Qt import QtCore, QtGui, QtWidgets

from .supporting import pixmaps, theme
from .supporting.clip_player import ClipPlayer


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class KeyRow:
    """
    A key, and what it does.
    """
    # -- The names of the keys which are held together, such as ("Ctrl", "Z")
    keys: tuple[str, ...]
    label: str

    # -- What to do besides pressing them, such as "drag"
    action: str = ""


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RichToolTipContent:
    """
    What a RichToolTip shows. Anything which is empty is left out.
    """
    title: str
    colour: QtGui.QColor

    # -- Markdown, and the folder which its images are in
    text: str = ""
    folder: str = ""

    # -- The file paths of a video, of which the first that plays is used
    clips: tuple[str, ...] = ()

    # -- Written beside the title
    value: str = ""
    icon_path: str = ""

    # -- What the tool is set to, the keys, and what the mouse does
    status: str = ""
    key_rows: tuple[KeyRow, ...] = ()
    hint: str = ""

    # -- Lines about the page itself, for whoever is writing it
    details: tuple[str, ...] = ()


# ----------------------------------------------------------------------------------------------------------------------
class RichToolTip(QtWidgets.QFrame):
    """
    A frameless window with a video above some text. It is never given the focus, and
    the mouse goes through it, so it can not get in the way.

    It is a window as the viewport can be drawn straight to the screen, and nothing
    but another window can be on top of that.
    """

    # -- The size of the video, and so how wide the panel is
    CLIP_SIZE = QtCore.QSize(416, 234)

    # -- The space at the sides of the text
    MARGIN = 14

    # -- How thick the line in the colour of the domain is, and the line round the rest
    BAR_HEIGHT = 3
    BORDER = 1

    ICON_SIZE = QtCore.QSize(16, 16)

    # -- The space between it and the widget it is for
    GAP = 8

    # -- How long to wait before opening a video, in milliseconds, so that passing over
    # -- a column of buttons does not open one for each
    CLIP_DELAY = 150

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        """
        Creates the panel, which is empty and hidden.

        Args:
            parent: The widget whose window it stays in front of.

        """
        super().__init__(
            parent,
            QtCore.Qt.ToolTip
            | QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowDoesNotAcceptFocus
            | QtCore.Qt.WindowTransparentForInput,
        )
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(QtCore.Qt.NoFocus)

        # -- A window does not take the palette of its parent
        self.setPalette(theme.dark_palette())
        self._content: RichToolTipContent | None = None

        self.clip_player = ClipPlayer(parent=self)
        self.clip_player.setFixedSize(self.CLIP_SIZE)
        self.clip_player.hide()
        self.clip_player.failed.connect(self._on_clip_failed)
        self._clip_timer = QtCore.QTimer(self)
        self._clip_timer.setSingleShot(True)
        self._clip_timer.setInterval(self.CLIP_DELAY)
        self._clip_timer.timeout.connect(self._play_clip)

        # -- What is below the video is made again for each page
        self._body: QtWidgets.QWidget | None = None
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(self.BORDER, self.BAR_HEIGHT, self.BORDER, self.BORDER)
        self._layout.setSpacing(0)
        self._layout.setSizeConstraint(QtWidgets.QLayout.SetFixedSize)
        self._layout.addWidget(self.clip_player)

    # ------------------------------------------------------------------------------------------------------------------
    def content(self) -> RichToolTipContent | None:
        """
        Gives what it shows.

        Returns:
            The content, or None before it is given any.

        """
        return self._content

    # ------------------------------------------------------------------------------------------------------------------
    def set_content(self, content: RichToolTipContent) -> None:
        """
        Changes what it shows. A video which is already playing goes on.

        Args:
            content: What to show.

        """
        if content == self._content:
            return

        old_clips = self._content.clips if self._content is not None else ()
        self._content = content
        if content.clips != old_clips:
            self.clip_player.stop()
            self.clip_player.setVisible(bool(content.clips))
            self._clip_timer.stop()
            if self.isVisible() and content.clips:
                self._clip_timer.start()

        if self._body is not None:
            self._layout.removeWidget(self._body)
            self._body.hide()
            self._body.deleteLater()
        self._body = self._create_body(content=content)
        self._layout.addWidget(self._body)
        self._body.show()
        self._layout.activate()
        self.adjustSize()
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def show_beside(self, area: QtCore.QRect, top: int, goes_below: bool = False) -> None:
        """
        Shows it next to something, and never over it: to its left if there is room on
        the screen, or else to its right, below or above.

        Args:
            area: What to stay clear of, on the screen.
            top: Where the top would best be, on the screen.
            goes_below: Whether to try below it before the other sides.

        """
        screen = QtGui.QGuiApplication.screenAt(area.center()) or QtGui.QGuiApplication.primaryScreen()
        self.move(
            place_beside(
                size=self.size(),
                area=area,
                top=top,
                screen=screen.availableGeometry(),
                gap=self.GAP,
                goes_below=goes_below,
            ),
        )
        if not self.isVisible():
            self.show()

    # ------------------------------------------------------------------------------------------------------------------
    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802
        """
        Starts the video after a moment.

        Args:
            event: The show event.

        """
        super().showEvent(event)
        if self._content is not None and self._content.clips:
            self._clip_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def hideEvent(self, event: QtGui.QHideEvent) -> None:  # noqa: N802
        """
        Stops the video, and lets go of its file.

        Args:
            event: The hide event.

        """
        super().hideEvent(event)
        self._clip_timer.stop()
        self.clip_player.stop()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Draws the background, and the line in the colour of the domain.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtCore.Qt.black)
        inside = self.rect().adjusted(self.BORDER, self.BAR_HEIGHT, -self.BORDER, -self.BORDER)
        painter.fillRect(inside, theme.TOOL_TIP)
        if self._content is not None:
            painter.fillRect(0, 0, self.width(), self.BAR_HEIGHT, self._content.colour)
        painter.end()

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _play_clip(self) -> None:
        """
        Starts the video.

        """
        self.clip_player.play(paths=self._content.clips)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_clip_failed(self) -> None:
        """
        Leaves out a video which does not play. The top of the panel stays where it is.

        """
        self.clip_player.hide()
        self._layout.activate()
        self.adjustSize()

    # ------------------------------------------------------------------------------------------------------------------
    def _create_body(self, content: RichToolTipContent) -> QtWidgets.QWidget:
        """
        Lays out everything below the video.

        Args:
            content: What to show.

        Returns:
            The widget.

        """
        body = QtWidgets.QWidget(self)
        body.setFixedWidth(self.CLIP_SIZE.width())
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(self.MARGIN, 10, self.MARGIN, 12)
        layout.setSpacing(8)
        layout.addLayout(self._create_heading(content=content))

        text_width = self.CLIP_SIZE.width() - self.MARGIN * 2
        if content.text:
            layout.addWidget(
                MarkdownText(
                    text=content.text,
                    folder=content.folder,
                    colour=content.colour,
                    width=text_width,
                ),
            )
        if content.status:
            layout.addWidget(_label(text=content.status, colour=theme.TEXT_STRONG, wraps=True))
        if content.key_rows:
            layout.addWidget(_line())
            layout.addLayout(self._create_keys(rows=content.key_rows))
        if content.hint:
            layout.addWidget(_label(text=content.hint, colour=theme.TEXT_DIM, wraps=True))
        if content.details:
            layout.addWidget(_line())
            layout.addWidget(_label(text="\n".join(content.details), colour=theme.TEXT_DIM, wraps=True))

        # -- A label which wraps only knows its height once it has a width. With none of
        # -- those the layout has no answer for a width.
        if layout.hasHeightForWidth():
            body.setFixedHeight(layout.totalHeightForWidth(body.width()))
        else:
            body.setFixedHeight(layout.totalSizeHint().height())
        return body

    # ------------------------------------------------------------------------------------------------------------------
    def _create_heading(self, content: RichToolTipContent) -> QtWidgets.QHBoxLayout:
        """
        Lays out the icon, the title and the value.

        Args:
            content: What to show.

        Returns:
            The layout.

        """
        layout = QtWidgets.QHBoxLayout()
        layout.setSpacing(8)
        if content.icon_path:
            icon = QtWidgets.QLabel()
            icon.setPixmap(
                pixmaps.tinted_pixmap(
                    path=content.icon_path,
                    size=self.ICON_SIZE,
                    colour=content.colour,
                    device_pixel_ratio=self.devicePixelRatioF(),
                ),
            )
            layout.addWidget(icon)

        title = _label(text=content.title, colour=theme.TEXT_STRONG)
        value = _label(text=content.value, colour=content.colour)
        font = title.font()
        font.setPointSizeF(font.pointSizeF() * 1.15)
        value.setFont(font)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        layout.addStretch(1)
        layout.addWidget(value)
        return layout

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _create_keys(rows: Sequence[KeyRow]) -> QtWidgets.QGridLayout:
        """
        Lays out the keys, with what they do lined up beside them.

        Args:
            rows: The keys.

        Returns:
            The layout.

        """
        layout = QtWidgets.QGridLayout()
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(5)
        layout.setColumnStretch(1, 1)
        for index, row in enumerate(rows):
            keys = QtWidgets.QHBoxLayout()
            keys.setSpacing(4)
            for name in row.keys:
                keys.addWidget(_key_box(name=name))
            if row.action:
                keys.addWidget(_label(text=row.action, colour=theme.TEXT))
            keys.addStretch(1)
            layout.addLayout(keys, index, 0)
            layout.addWidget(_label(text=row.label, colour=theme.TEXT), index, 1)
        return layout


# ----------------------------------------------------------------------------------------------------------------------
class MarkdownText(QtWidgets.QWidget):
    """
    Some Markdown, with what is bold in a colour. Any html in it is shown as it was
    written.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        text: str,
        folder: str,
        colour: QtGui.QColor,
        width: int,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Lays out the text, which sets how tall it is.

        Args:
            text: The Markdown.
            folder: The folder which the images are in.
            colour: The colour for what is bold.
            width: How wide it is.
            parent: The parent widget.

        """
        super().__init__(parent)
        self.document = QtGui.QTextDocument(self)
        self.document.setDocumentMargin(0)
        self.document.setDefaultFont(self.font())
        self.document.setIndentWidth(22)
        self.document.setBaseUrl(QtCore.QUrl.fromLocalFile(f"{folder}/"))
        self.document.setMarkdown(
            text,
            QtGui.QTextDocument.MarkdownDialectGitHub | QtGui.QTextDocument.MarkdownNoHTML,
        )
        self._style(colour=theme.mixed(colour=colour, background=theme.TEXT_STRONG, amount=0.6), width=width)
        self.document.setTextWidth(width)
        self.setFixedSize(width, round(self.document.size().height() + 0.5))

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Draws the text.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        context = QtGui.QAbstractTextDocumentLayout.PaintContext()
        context.palette.setColor(QtGui.QPalette.Text, theme.TEXT)
        self.document.documentLayout().draw(painter, context)
        painter.end()

    # ------------------------------------------------------------------------------------------------------------------
    def _style(self, colour: QtGui.QColor, width: int) -> None:
        """
        Colours what is bold, and makes any image which is too wide fit.

        Args:
            colour: The colour.
            width: How wide an image can be.

        """
        # -- Found first, as changing them changes what there is to go through
        changes = []
        block = self.document.begin()
        while block.isValid():
            iterator = block.begin()
            while not iterator.atEnd():
                fragment = iterator.fragment()
                character_format = fragment.charFormat()
                if character_format.isImageFormat():
                    image_format = character_format.toImageFormat()
                    image = QtGui.QImage(
                        self.document.baseUrl().resolved(QtCore.QUrl(image_format.name())).toLocalFile(),
                    )
                    if image.width() > width:
                        image_format.setWidth(width)
                        image_format.setHeight(image.height() * width / image.width())
                        changes.append((fragment.position(), fragment.length(), image_format))
                elif character_format.fontWeight() > QtGui.QFont.Normal:
                    character_format.setForeground(colour)
                    changes.append((fragment.position(), fragment.length(), character_format))
                iterator += 1
            block = block.next()

        cursor = QtGui.QTextCursor(self.document)
        for position, length, character_format in changes:
            cursor.setPosition(position)
            cursor.setPosition(position + length, QtGui.QTextCursor.KeepAnchor)
            cursor.setCharFormat(character_format)


# ----------------------------------------------------------------------------------------------------------------------
def place_beside(
    size: QtCore.QSize,
    area: QtCore.QRect,
    top: int,
    screen: QtCore.QRect,
    gap: int,
    goes_below: bool = False,
) -> QtCore.QPoint:
    """
    Finds where to put something next to something else, without covering it.

    Args:
        size: How big it is.
        area: What not to cover.
        top: Where its top would best be, if it goes to the left or the right.
        screen: Where it has to stay inside of.
        gap: The space between the two.
        goes_below: Whether to try below it before the other sides.

    Returns:
        Where its top left corner goes. When it fits on no side it goes to the left,
        and is moved onto the screen.

    """
    # -- A QRect says it ends a pixel before it does
    right, bottom = area.x() + area.width(), area.y() + area.height()
    screen_right, screen_bottom = screen.x() + screen.width(), screen.y() + screen.height()

    x, y = area.x() - gap - size.width(), top
    if goes_below and bottom + gap + size.height() <= screen_bottom:
        x, y = area.x(), bottom + gap
    elif x < screen.x():
        if right + gap + size.width() <= screen_right:
            x = right + gap
        elif bottom + gap + size.height() <= screen_bottom:
            x, y = area.x(), bottom + gap
        elif area.y() - gap - size.height() >= screen.y():
            x, y = area.x(), area.y() - gap - size.height()

    return QtCore.QPoint(
        max(screen.x(), min(x, screen_right - size.width())),
        max(screen.y(), min(y, screen_bottom - size.height())),
    )


# ----------------------------------------------------------------------------------------------------------------------
def _label(text: str, colour: QtGui.QColor, wraps: bool = False) -> QtWidgets.QLabel:
    """
    Makes a label for text which has no formatting.

    Args:
        text: What it says.
        colour: The colour of the text.
        wraps: Whether it can go on to another line.

    Returns:
        The label.

    """
    label = QtWidgets.QLabel(text)
    label.setTextFormat(QtCore.Qt.PlainText)
    label.setWordWrap(wraps)
    palette = label.palette()
    palette.setColor(QtGui.QPalette.WindowText, colour)
    label.setPalette(palette)
    return label


# ----------------------------------------------------------------------------------------------------------------------
def _key_box(name: str) -> QtWidgets.QLabel:
    """
    Makes something which looks like a key.

    Args:
        name: What is written on it.

    Returns:
        The widget.

    """
    box = QtWidgets.QLabel(name)
    box.setAlignment(QtCore.Qt.AlignCenter)
    box.setMinimumWidth(22)
    box.setStyleSheet(
        f"color: {theme.TEXT_STRONG.name()};"
        f"background: {theme.BUTTON.name()};"
        f"border: 1px solid {theme.LINE_STRONG.name()};"
        "border-bottom-width: 2px;"
        "border-radius: 3px;"
        "padding: 1px 5px;",
    )
    return box


# ----------------------------------------------------------------------------------------------------------------------
def _line() -> QtWidgets.QFrame:
    """
    Makes a thin line across the panel.

    Returns:
        The widget.

    """
    line = QtWidgets.QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background: {theme.LINE.name()}; border: none;")
    return line
