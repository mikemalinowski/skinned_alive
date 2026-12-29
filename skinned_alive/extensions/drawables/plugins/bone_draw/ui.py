"""
The controls for bones in the bar over the viewport.
"""
from typing import Any

from Qt import QtCore, QtWidgets

from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

from .draw_style import available_draw_styles, draw_style_for_identifier


# ----------------------------------------------------------------------------------------------------------------------
class BoneControls(QtWidgets.QWidget):
    """
    A button which shows the bones and sets their opacity, and one which chooses
    the style they are drawn in. The first is for one viewport, and the style is
    a preference, so it is for them all.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        display_settings: Any,
        visible_key: str,
        opacity_key: str,
        draw_style_preference: str,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the buttons, which follow what they change however it is changed.

        Args:
            display_settings: The DisplaySettings of the viewport.
            visible_key: The display setting for whether bones are drawn.
            opacity_key: The display setting for how opaque they are.
            draw_style_preference: The id of the preference which holds the
                identifier of the style.
            parent: The parent widget.

        """
        super().__init__(parent)
        self.opacity_button = self._build_opacity_button(
            display_settings=display_settings,
            visible_key=visible_key,
            opacity_key=opacity_key,
        )
        self.draw_style_button = self._build_draw_style_button(draw_style_preference=draw_style_preference)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.opacity_button)
        layout.addWidget(self.draw_style_button)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _build_opacity_button(display_settings: Any, visible_key: str, opacity_key: str) -> library.OpacityButton:
        """
        Builds the button which shows the bones, and sets their opacity.

        Args:
            display_settings: The DisplaySettings of the viewport.
            visible_key: The display setting for whether bones are drawn.
            opacity_key: The display setting for how opaque they are.

        Returns:
            The button.

        """
        button = library.OpacityButton(
            label="Bones",
            icon_path=resources.icon("bone"),
            colour=theme.VIEWPORT_CONTENT,
        )
        button.setProperty("skinned_alive_tooltip", "viewport_bones")
        button.setProperty("skinned_alive_colour", theme.VIEWPORT_CONTENT)
        button.switched.connect(
            lambda on: display_settings.set(key=visible_key, value=on),
        )
        button.value_changed.connect(
            lambda opacity: display_settings.set(key=opacity_key, value=opacity),
        )
        button.follow(
            changed=display_settings.changed,
            get_state=lambda: (
                display_settings.get(key=visible_key, default=True),
                display_settings.get(key=opacity_key, default=1.0),
            ),
        )
        return button

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _build_draw_style_button(draw_style_preference: str) -> library.ChoiceButton:
        """
        Builds the button which chooses the style. The choices are whichever
        styles the factory finds, so a new one needs nothing here.

        Args:
            draw_style_preference: The id of the preference to change.

        Returns:
            The button.

        """
        draw_styles = available_draw_styles()
        button = library.ChoiceButton(
            choices=[
                draw_style.identifier
                for draw_style in draw_styles
            ],
            choice_icons=[
                draw_style.icon or resources.icon("bone")
                for draw_style in draw_styles
            ],
            choice_labels=[
                draw_style.label or draw_style.identifier
                for draw_style in draw_styles
            ],
            choice_help_pages=[
                f"bone_style_{draw_style.identifier}"
                for draw_style in draw_styles
            ],
            colour=theme.VIEWPORT_STYLE,
        )
        button.setProperty("skinned_alive_colour", theme.VIEWPORT_STYLE)
        button.set_flat(True)
        button.setFixedSize(26, 26)
        button.setAccessibleName("Bone Style")
        button.setFocusPolicy(QtCore.Qt.NoFocus)

        button.active_choice_changed.connect(
            lambda identifier: preferences.set_preference(
                preference_id=draw_style_preference,
                value=identifier,
            ),
        )

        # -- Shows the style in use, which is not the one asked for if that is
        # -- missing
        button.follow(
            changed=preferences.Preferences.changed,
            get_choice=lambda: draw_style_for_identifier(
                identifier=preferences.get_preference(preference_id=draw_style_preference),
            ).identifier,
        )
        return button
