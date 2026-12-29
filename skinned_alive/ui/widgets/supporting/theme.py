"""
The colours of the application, by what they are for, so that no widget has
numbers of its own. What belongs to a domain, such as skinning, is in the colour
of that domain instead of ACCENT. See domain_colour.

Each colour is given as red, green, blue and alpha, from 0.0 to 1.0, the same
as colour preferences.
"""
from collections.abc import Iterable

from Qt import QtGui

from ....extensions.domains.base import domain_factory


# ----------------------------------------------------------------------------------------------------------------------
def rgba(red: float, green: float, blue: float, alpha: float = 1.0) -> QtGui.QColor:
    """
    Makes a colour from red, green, blue and alpha, from 0.0 to 1.0. They are
    rounded to the 256 steps a screen shows, so the colour is equal to what Qt
    draws with it, which QColor.fromRgbF on its own would not be.

    Args:
        red: How much red, from 0.0 to 1.0.
        green: How much green, from 0.0 to 1.0.
        blue: How much blue, from 0.0 to 1.0.
        alpha: How opaque it is, from 0.0 to 1.0.

    Returns:
        The colour.

    """
    return QtGui.QColor(
        round(red * 255),
        round(green * 255),
        round(blue * 255),
        round(alpha * 255),
    )


# -- Backgrounds, from the back to the front
APP = rgba(0.157, 0.157, 0.157)
PANEL = rgba(0.188, 0.188, 0.188)
HEADER = rgba(0.22, 0.22, 0.22)
SECTION = rgba(0.227, 0.227, 0.227)
SECTION_HOVER = rgba(0.267, 0.267, 0.267)
ROW = rgba(0.212, 0.212, 0.212)
FIELD = rgba(0.157, 0.157, 0.157)

# -- The panel with help for a widget, which is over all of those
TOOL_TIP = rgba(0.125, 0.125, 0.125)

# -- The body of a button, only just lighter than PANEL, and while the mouse is on
# -- it. The border is for those which have one.
BUTTON = rgba(0.239, 0.239, 0.239)
BUTTON_HOVER = rgba(0.29, 0.29, 0.29)
BUTTON_BORDER = rgba(0.15, 0.15, 0.15)

# -- The lines round and between things
LINE = rgba(0.267, 0.267, 0.267)
LINE_STRONG = rgba(0.361, 0.361, 0.361)

# -- Text and icons
TEXT = rgba(0.8, 0.8, 0.8)
TEXT_STRONG = rgba(0.925, 0.925, 0.925)
TEXT_DIM = rgba(0.6, 0.6, 0.6)
TEXT_DISABLED = rgba(0.408, 0.408, 0.408)

# -- What is selected, in lists and trees: a muted blue
SELECTION = rgba(0.247, 0.4, 0.565)

# -- What can be used, and what is being dragged or edited, where there is no
# -- domain to give the colour: a warm orange
ACCENT = rgba(0.89, 0.667, 0.396)

# -- Buttons for the viewport, which is not a domain: those for what is drawn in
# -- it, in light blue, and those for how that is drawn, in yellow
VIEWPORT_CONTENT = rgba(0.424, 0.659, 0.902)
VIEWPORT_STYLE = rgba(0.886, 0.839, 0.4)

# -- A thin scroll bar with no arrows, to set as the style sheet of one
SCROLL_BAR_STYLE = f"""
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {LINE_STRONG.name()};
    border-radius: 3px;
    min-height: 20px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
"""


# ----------------------------------------------------------------------------------------------------------------------
def domain_colour(identifiers: Iterable[str]) -> QtGui.QColor:
    """
    Gives the colour for something which belongs to these domains.

    Args:
        identifiers: The identifiers of the domains with the main one first,
            such as the expose_to_domains of a tool or panel.

    Returns:
        The colour of the first of them which there is, or ACCENT.

    """
    colours = {
        domain.identifier: domain.colour
        for domain in domain_factory().domains()
    }
    for identifier in identifiers:
        if identifier in colours:
            return QtGui.QColor(colours[identifier])
    return QtGui.QColor(ACCENT)


# ----------------------------------------------------------------------------------------------------------------------
def mixed(colour: QtGui.QColor, background: QtGui.QColor, amount: float) -> QtGui.QColor:
    """
    Mixes a colour into another, such as for a dimmer accent.

    Args:
        colour: The colour.
        background: What to mix it into.
        amount: How much of the colour there is, from 0 to 1.

    Returns:
        The mixed colour.

    """
    return QtGui.QColor.fromRgbF(
        *(
            part * amount + background_part * (1.0 - amount)
            for part, background_part in zip(colour.getRgbF()[:3], background.getRgbF()[:3])
        ),
    )


# ----------------------------------------------------------------------------------------------------------------------
def dark_palette() -> QtGui.QPalette:
    """
    Builds the palette for the application's windows, for the widgets which
    draw themselves from it.

    Returns:
        The palette.

    """
    palette = QtGui.QPalette()

    for role, colour in (
        (QtGui.QPalette.Window, PANEL),
        (QtGui.QPalette.WindowText, TEXT),
        (QtGui.QPalette.Base, FIELD),
        (QtGui.QPalette.AlternateBase, PANEL),
        (QtGui.QPalette.Text, TEXT),
        (QtGui.QPalette.PlaceholderText, TEXT_DIM),
        (QtGui.QPalette.Button, BUTTON),
        (QtGui.QPalette.ButtonText, TEXT),
        (QtGui.QPalette.BrightText, TEXT_STRONG),
        (QtGui.QPalette.ToolTipBase, HEADER),
        (QtGui.QPalette.ToolTipText, TEXT),
        (QtGui.QPalette.Mid, LINE_STRONG),
        (QtGui.QPalette.Highlight, SELECTION),
        (QtGui.QPalette.HighlightedText, TEXT_STRONG),
    ):
        palette.setColor(role, colour)

    for role in (
        QtGui.QPalette.WindowText,
        QtGui.QPalette.Text,
        QtGui.QPalette.ButtonText,
    ):
        palette.setColor(
            QtGui.QPalette.Disabled,
            role,
            TEXT_DISABLED,
        )
    return palette
