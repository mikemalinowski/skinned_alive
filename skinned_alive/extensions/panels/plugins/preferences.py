"""
The Preferences panel, which shows every declared preference that has a
ui_type, and stores the changes the user makes when they press Save.

Where a preference appears comes from its id, split at each period:

    viewport.bones.colour       the Viewport tab, the Bones group, "Bone Colour"

The first part is the tab, the last part is the row, which is called by the
label of the preference or else by that last part, and every part between
is a group box inside the one before. Ids which start with "internal." or
which have no period are never shown.
"""
import logging
from typing import Any

from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets.supporting import theme

log = logging.getLogger(__name__)

# -- Ids which start with this are for the application itself, not the user
INTERNAL_PREFIX = "internal."


# ----------------------------------------------------------------------------------------------------------------------
def is_shown(declaration: preferences.Preference) -> bool:
    """
    Says whether the preferences panel shows a preference: it needs a ui_type
    and a period in its id, and must not be internal.

    Args:
        declaration: The declaration of the preference.

    Returns:
        True if the panel shows it, False otherwise.

    """
    if not declaration.ui_type:
        return False

    if "." not in declaration.preference_id:
        return False

    return not declaration.preference_id.startswith(INTERNAL_PREFIX)


# ----------------------------------------------------------------------------------------------------------------------
def readable(part: str) -> str:
    """
    Turns one part of a preference id into text to show, such as "Locked
    Vertices" for "locked_vertices".

    Args:
        part: The part of the id.

    Returns:
        The text.

    """
    return part.replace("_", " ").title()


# ----------------------------------------------------------------------------------------------------------------------
def placement_of(declaration: preferences.Preference) -> tuple[str, list[str], str]:
    """
    Works out where a preference appears in the panel from its id.

    Args:
        declaration: The declaration of the preference.

    Returns:
        The title of its tab, the title of each group box it is inside from
        the outside in, and the label of its row.

    """
    parts = declaration.preference_id.split(".")
    label = declaration.label or readable(part=parts[-1])

    groups = [
        readable(part=part)
        for part in parts[1:-1]
    ]
    return readable(part=parts[0]), groups, label


# ----------------------------------------------------------------------------------------------------------------------
class PreferencesPanel(skinned_alive.Panel):
    """
    Shows each preference in the widget its ui_type names, with a tab for the
    first part of its id and a group box for each part between that and the
    last. Nothing is stored until Save is pressed, and Cancel closes it with
    nothing stored.
    """

    identifier = "preferences"
    label = "Preferences"
    icon = resources.icon("preferences")
    menu_path = "Edit/Preferences"

    # -- It edits a copy of the values until Save, so nothing else may change
    # -- them while it is open
    placement = skinned_alive.Placement.MODAL
    floating_size = QtCore.QSize(460, 560)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any, parent: QtWidgets.QWidget | None = None):
        """
        Builds a widget for every preference which is shown, holding the value
        it has now.

        Args:
            application: The App the panel belongs to.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )

        # -- The widget of each preference shown, by its id
        self.widgets: dict[str, skinned_alive.PreferenceWidget] = {}

        # -- The page of each tab and each group box, by its titles from the
        # -- tab inwards, so preferences which share them share the widget
        self._form_layouts: dict[tuple[str, ...], QtWidgets.QFormLayout] = {}

        self.tabs = QtWidgets.QTabWidget(self)

        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        self.button_box.accepted.connect(self.save)
        self.button_box.rejected.connect(self.cancel)

        # -- What there is to say when there is nothing to show
        self._message = QtWidgets.QLabel("There are no preferences to show.", self)
        self._message.setAlignment(QtCore.Qt.AlignCenter)
        self._message.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.tabs)
        layout.addWidget(self._message)
        layout.addWidget(self.button_box)

        self._build()

    # ------------------------------------------------------------------------------------------------------------------
    def save(self) -> None:
        """
        Stores every value the user changed, then closes the panel.

        """
        for preference_id, widget in self.widgets.items():
            value = widget.get_value()

            # -- set_preference does nothing for a value which has not changed,
            # -- so leaving the rest alone keeps defaults out of the file
            if value != preferences.get_preference(preference_id=preference_id):
                preferences.set_preference(preference_id=preference_id, value=value)

        self.request_close()

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """
        Closes the panel without storing anything.

        """
        self.request_close()

    # ------------------------------------------------------------------------------------------------------------------
    def _build(self) -> None:
        """
        Adds a row for every preference which is shown, sorted by id so that
        those which share a tab or group box sit together.

        """
        declarations = preferences.preference_declarations()

        for preference_id in sorted(declarations):
            declaration = declarations[preference_id]
            if not is_shown(declaration=declaration):
                continue

            widget = self._create_widget(declaration=declaration)
            if widget is None:
                continue

            tab, groups, label = placement_of(declaration=declaration)
            form_layout = self._form_layout(titles=(tab, *groups))
            form_layout.addRow(label, widget)
            self.widgets[preference_id] = widget

        # -- Only one of the tabs and the message is shown
        self.tabs.setVisible(bool(self.widgets))
        self._message.setVisible(not self.widgets)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_widget(self, declaration: preferences.Preference) -> skinned_alive.PreferenceWidget | None:
        """
        Creates the widget the ui_type of a preference names, showing the value
        it has now. A value the widget cannot show, such as one stored by an
        older version, is shown as the default instead.

        Args:
            declaration: The declaration of the preference.

        Returns:
            The widget, or None when there is no widget for its ui_type.

        """
        widget_class = skinned_alive.get_preference_widget(declaration.ui_type)
        if widget_class is None:
            log.warning(
                f"The preference {declaration.preference_id!r} is not shown, as there is no "
                f"preference widget for its ui_type {declaration.ui_type!r}"
            )
            return None

        widget = widget_class(options=declaration.options)
        widget.setToolTip(declaration.preference_id)

        try:
            widget.set_value(preferences.get_preference(preference_id=declaration.preference_id))

        except (TypeError, ValueError):
            log.warning(
                f"The stored value of {declaration.preference_id!r} cannot be shown as "
                f"{declaration.ui_type!r}, so its default is shown"
            )
            widget.set_value(declaration.default_value)

        return widget

    # ------------------------------------------------------------------------------------------------------------------
    def _form_layout(self, titles: tuple[str, ...]) -> QtWidgets.QFormLayout:
        """
        Gives the layout rows are added to for a tab, or for a group box inside
        it, creating the tab and each group box it needs the first time.

        Args:
            titles: The title of the tab, then of each group box from the
                outside in.

        Returns:
            The layout of the innermost of them.

        """
        if titles in self._form_layouts:
            return self._form_layouts[titles]

        # -- A tab is a scrolling page, as some have many rows
        if len(titles) == 1:
            page = QtWidgets.QWidget()
            scroll_area = QtWidgets.QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)

            # -- The rows fit the width, so it only ever scrolls down
            scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            scroll_area.setWidget(page)
            self.tabs.addTab(scroll_area, titles[0])

            # -- The rows sit at the top, rather than spread down the page
            page_layout = QtWidgets.QVBoxLayout(page)
            form_layout = QtWidgets.QFormLayout()
            page_layout.addLayout(form_layout)
            page_layout.addStretch()

        # -- A group box is a row of whatever holds it
        else:
            group_box = QtWidgets.QGroupBox(titles[-1])
            form_layout = QtWidgets.QFormLayout(group_box)
            self._form_layout(titles=titles[:-1]).addRow(group_box)

        # -- A long label goes above its widget when the two do not fit side
        # -- by side, rather than making the page wider than the window
        form_layout.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)

        self._form_layouts[titles] = form_layout
        return form_layout
