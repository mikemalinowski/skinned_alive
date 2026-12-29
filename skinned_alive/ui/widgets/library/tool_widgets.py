"""
What the ui of most tools is made of: a container in the colour of a domain, and
buttons which show and change a preference. A tool may use as much of this as it
likes, as Tool.ui can give any widget at all.

    container = library.tool_container(label="Tube", colour=colour)
    container.add_widget(
        library.number_setting(
            preference_id="internal.seam_copy.tolerance",
            label="Tolerance",
            colour=colour,
            min_value=0.00001,
            max_value=10.0,
            logarithmic=True,
        ),
        label="tolerance",
    )

A button changes when the preference does, however that came about, so a key and a
button for the same setting need nothing to keep them the same.
"""
import functools

from Qt import QtCore, QtGui

from .bordered_container import BorderedContainer
from .choice_button import ChoiceButton
from .colour_button import ColourButton
from .number_button import NumberButton
from ..supporting import theme
from .... import preferences


# ----------------------------------------------------------------------------------------------------------------------
def tool_container(label: str, colour: QtGui.QColor, depth: int = 1) -> BorderedContainer:
    """
    Makes the container which the tools in the tools column are in.

    Args:
        label: The name to write up its left side.
        colour: The colour of the domain.
        depth: How many widgets there are beside each other.

    Returns:
        The container, which is empty.

    """
    return BorderedContainer(
        border_colour=theme.mixed(colour=colour, background=theme.PANEL, amount=0.4),
        background_colour=theme.PANEL,
        orientation=QtCore.Qt.Vertical,
        spacing=2,
        margin=2,
        label=label,
        label_location=QtCore.Qt.AlignLeft,
        depth=depth,
    )


# ----------------------------------------------------------------------------------------------------------------------
def switch_setting(
    preference_id: str,
    label: str,
    colour: QtGui.QColor,
    icon_path: str | None = None,
    tool_tip: str = "",
    help_page: str = "",
) -> ColourButton:
    """
    Makes a button which turns a preference on and off.

    Args:
        preference_id: The preference, which is True or False.
        label: What it is called.
        colour: The colour of the icon.
        icon_path: The file path of the icon.
        tool_tip: More about it.
        help_page: The page of help to show for it, see extensions/help/base.py.
            Without one it shows that of what it is in.

    Returns:
        The button.

    """
    button = ColourButton(
        label=label,
        colour=colour,
        icon_path=icon_path,
        tool_tip=tool_tip,
        is_switch=True,
    )
    get_value = functools.partial(preferences.get_preference, preference_id=preference_id)
    button.clicked.connect(
        lambda *args: preferences.set_preference(preference_id=preference_id, value=not get_value()),
    )
    button.follow(is_active=get_value, changed=preferences.Preferences.changed)
    button.setProperty("skinned_alive_tooltip", help_page)
    return button


# ----------------------------------------------------------------------------------------------------------------------
def choice_setting(
    preference_id: str,
    label: str,
    choices: dict[str, str],
    colour: QtGui.QColor,
    icon_paths: dict[str, str] | None = None,
    tool_tip: str = "",
    help_page: str = "",
) -> ChoiceButton:
    """
    Makes a button which chooses the value of a preference. With two choices a
    click swaps them, and with more it lists them.

    Args:
        preference_id: The preference.
        label: What it is called.
        choices: {value: what the user sees it called}.
        colour: The colour of the icons.
        icon_paths: {value: file path of its icon}. A choice without one is
            written on the button instead, so its label must be short.
        tool_tip: More about it.
        help_page: The page of help to show for it, see extensions/help/base.py.
            Without one it shows that of what it is in.

    Returns:
        The button.

    """
    button = ChoiceButton(
        choices=list(choices),
        choice_labels=list(choices.values()),
        choice_icons=icon_paths or {},
        colour=colour,
        label=label,
        tool_tip=tool_tip,
        click_lists=len(choices) > 2,
    )
    button.set_flat(True)
    button.setFixedSize(NumberButton.DEFAULT_SIZE, NumberButton.DEFAULT_SIZE)
    button.setAccessibleName(label)
    button.setFocusPolicy(QtCore.Qt.NoFocus)
    button.active_choice_changed.connect(
        lambda value: preferences.set_preference(preference_id=preference_id, value=value),
    )
    button.follow(
        changed=preferences.Preferences.changed,
        get_choice=functools.partial(preferences.get_preference, preference_id=preference_id),
    )
    button.setProperty("skinned_alive_tooltip", help_page)
    return button


# ----------------------------------------------------------------------------------------------------------------------
def number_setting(
    preference_id: str,
    label: str,
    colour: QtGui.QColor,
    min_value: float,
    max_value: float,
    icon_path: str | None = None,
    tool_tip: str = "",
    logarithmic: bool = False,
    whole: bool = False,
    help_page: str = "",
    reset_value: float | None = None,
    decimals: int | None = None,
) -> NumberButton:
    """
    Makes a button which changes a number when dragged. It is only stored when
    the drag ends, as each change to a preference writes a file.

    Args:
        preference_id: The preference.
        label: What it is called.
        colour: The colour of the icon.
        min_value: The lowest it can be.
        max_value: The highest it can be.
        icon_path: The file path of the icon.
        tool_tip: More about it.
        logarithmic: Whether dragging multiplies the number.
        whole: Whether it is a whole number, which is then stored as one.
        help_page: The page of help to show for it, see extensions/help/base.py.
            Without one it shows that of what it is in.
        reset_value: What a double click goes back to, or None for it to do nothing.
        decimals: How many decimal places to show at most, see NumberButton.

    Returns:
        The button.

    """
    get_value = functools.partial(preferences.get_preference, preference_id=preference_id)
    button = NumberButton(
        label=label,
        value=get_value(),
        min_value=min_value,
        max_value=max_value,
        icon_path=icon_path,
        tool_tip=tool_tip,
        logarithmic=logarithmic,
        whole=whole,
        reset_value=reset_value,
        decimals=decimals,
        colour=colour,
    )

    def store(value: float) -> None:
        """
        Keeps the number.

        Args:
            value: The number.

        """
        preferences.set_preference(preference_id=preference_id, value=int(value) if whole else value)

    button.drag_finished.connect(store)
    button.value_reset.connect(store)
    button.follow(changed=preferences.Preferences.changed, get_value=get_value)
    button.setProperty("skinned_alive_tooltip", help_page)
    return button
