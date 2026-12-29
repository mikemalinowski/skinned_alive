"""
The Shortcuts panel, which lists what every key does and lets the user choose others.
Each change is remembered at once.
"""
import functools
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.application import Shortcut, is_domain_key
from skinned_alive.ui.keys import TAKES_KEYS, from_qt_event
from skinned_alive.ui.rich_tool_tips import key_names
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- What the first part of an identifier is called, for all but the tools
GROUPS = {
    "app": "General",
    "window": "General",
    "domain": "Domains",
}

# -- A key in the list. One which something else has as well is in the accent colour.
KEY_STYLE = """
QToolButton, QLabel#key {{
    color: {colour};
    background: {body};
    border: 1px solid {line};
    border-radius: 3px;
    padding: 2px 6px;
}}
QToolButton:hover {{
    background: {hover};
}}
"""


# ----------------------------------------------------------------------------------------------------------------------
def key_text(key: str) -> str:
    """
    Writes a key for the user.

    Args:
        key: The key in its canonical form, such as "ctrl+shift+z".

    Returns:
        The text, such as "Ctrl+Shift+Z".

    """
    return "+".join(key_names(key=key))


# ----------------------------------------------------------------------------------------------------------------------
class KeyRecorder(QtWidgets.QLabel):
    """
    Waits for a key to be pressed. Escape, or a click somewhere else, gives up.
    """

    # -- Emitted with the key in its canonical form, or when the user gives up
    recorded = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, colour: QtGui.QColor, parent: QtWidgets.QWidget | None = None):
        """
        Creates the recorder, which needs the focus to work.

        Args:
            colour: The colour of its border.
            parent: The parent widget.

        """
        super().__init__("Press a key", parent)
        self.setObjectName("key")
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setStyleSheet(
            KEY_STYLE.format(
                colour=theme.TEXT_STRONG.name(),
                body=theme.FIELD.name(),
                hover=theme.FIELD.name(),
                line=colour.name(),
            ),
        )

        # -- Or the shortcuts would run rather than be recorded
        self.setProperty(TAKES_KEYS, True)

    # ------------------------------------------------------------------------------------------------------------------
    def event(self, event: QtCore.QEvent) -> bool:
        """
        Takes every key, along with tab, which Qt would move the focus with.

        Args:
            event: The event.

        Returns:
            True if it was used.

        """
        if event.type() == QtCore.QEvent.ShortcutOverride:
            event.accept()
            return True
        if event.type() != QtCore.QEvent.KeyPress:
            return super().event(event)

        # -- With only shift or the like held there is more to come
        key = from_qt_event(event=event)
        if key == "escape":
            self.cancelled.emit()
        elif key is not None and not event.isAutoRepeat():
            self.recorded.emit(key)
        event.accept()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:  # noqa: N802
        """
        Gives up when something else is clicked.

        Args:
            event: The focus event.

        """
        super().focusOutEvent(event)
        self.cancelled.emit()


# ----------------------------------------------------------------------------------------------------------------------
class ShortcutsPanel(skinned_alive.Panel):
    """
    Lists the shortcuts by what they belong to, with the keys of each. A key can be
    clicked to press another, taken away, or added to. One which something else has is
    only moved once the user says so.
    """

    identifier = "shortcuts"
    label = "Shortcuts"
    icon = resources.icon("shortcuts")
    menu_path = "Edit/Shortcuts"
    placement = skinned_alive.Placement.FLOATING_ONLY
    floating_size = QtCore.QSize(480, 600)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any, parent: QtWidgets.QWidget | None = None):
        """
        Lists the shortcuts of the application.

        Args:
            application: The App whose shortcuts to show.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )

        # -- What a key is being pressed for: the shortcut, and the key it goes in
        # -- place of, if any
        self._recording: tuple[str, str | None] | None = None

        # -- What to do if the user agrees to what they are being asked
        self._agreed = None

        self._search_field = library.SearchField(placeholder="Search actions and keys")
        self._search_field.search_changed.connect(self._refresh)

        self._scroll_area = QtWidgets.QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        # -- What there is to say or to ask, until something else is done
        self._message = QtWidgets.QLabel()
        self._message.setWordWrap(True)
        self._agree_button = QtWidgets.QPushButton()
        self._agree_button.clicked.connect(self._on_agreed)
        self._refuse_button = QtWidgets.QPushButton("Cancel")
        self._refuse_button.clicked.connect(self._clear_message)

        message_row = QtWidgets.QHBoxLayout()
        message_row.addWidget(self._message, 1)
        message_row.addWidget(self._agree_button)
        message_row.addWidget(self._refuse_button)

        self._reset_all_button = QtWidgets.QPushButton("Reset All")
        self._reset_all_button.clicked.connect(self._on_reset_all)
        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.addStretch(1)
        bottom_row.addWidget(self._reset_all_button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self._search_field)
        layout.addWidget(self._scroll_area, 1)
        layout.addLayout(message_row)
        layout.addLayout(bottom_row)

        # -- Later, as what was clicked goes when the rows are made again
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)
        self.listen(
            signal=self.application().shortcuts.changed,
            slot=self._refresh_timer.start,
        )

        self._clear_message()
        self._refresh()

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self, *args: Any) -> None:
        """
        Makes a row for each shortcut which matches the search.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.stop()
        shortcuts = self.application().shortcuts
        words = set(self._search_field.search().lower().split())
        groups: dict[str, list[Shortcut]] = {}
        for shortcut in shortcuts.shortcuts():
            group = self._group_of(shortcut=shortcut)
            keys = map(key_text, shortcuts.keys(identifier=shortcut.identifier))
            text = " ".join([group, shortcut.label, *keys]).lower()
            missing = [
                word
                for word in words
                if word not in text
            ]
            if not missing:
                groups.setdefault(group, []).append(shortcut)

        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(4)

        # -- Whatever is not a tool goes first
        recorder = None
        for group in sorted(groups, key=lambda name: name not in GROUPS.values()):
            heading = QtWidgets.QLabel(group)
            heading.setStyleSheet(f"color: {theme.TEXT_STRONG.name()}; font-weight: bold; padding-top: 6px;")
            layout.addWidget(heading)
            for shortcut in groups[group]:
                row = self._create_row(shortcut=shortcut)
                layout.addWidget(row)
                recorder = recorder or row.findChild(KeyRecorder)
        if not groups:
            nothing = QtWidgets.QLabel("Nothing matches the search")
            nothing.setAlignment(QtCore.Qt.AlignCenter)
            nothing.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")
            layout.addWidget(nothing)
        layout.addStretch(1)

        # -- The old rows are deleted by this, one of which may have the focus
        scroll_bar = self._scroll_area.verticalScrollBar()
        position = scroll_bar.value()
        old_recorder = self._scroll_area.findChild(KeyRecorder)
        if old_recorder is not None:
            old_recorder.blockSignals(True)
        self._scroll_area.setWidget(page)
        layout.activate()
        scroll_bar.setValue(position)
        if recorder is not None:
            recorder.setFocus()

        self._reset_all_button.setEnabled(
            any(
                shortcuts.is_customised(identifier=shortcut.identifier)
                for shortcut in shortcuts.shortcuts()
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _group_of(self, shortcut: Shortcut) -> str:
        """
        Gives the heading a shortcut goes under.

        Args:
            shortcut: The shortcut.

        Returns:
            The label of its tool, or what the rest are called.

        """
        kind, _, rest = shortcut.identifier.partition(".")
        if kind != "tool":
            return GROUPS.get(kind, kind.replace("_", " ").title())

        name = rest.partition(".")[0]
        tool = self.application().tool(name)
        return getattr(tool, "label", "") or name.replace("_", " ").title()

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row(self, shortcut: Shortcut) -> QtWidgets.QWidget:
        """
        Makes the row of a shortcut: what it does, its keys, and the buttons to add
        one and to go back to the defaults.

        Args:
            shortcut: The shortcut.

        Returns:
            The row.

        """
        identifier = shortcut.identifier
        row = QtWidgets.QWidget()
        row.setObjectName(identifier)
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(4)
        label = QtWidgets.QLabel(f"{shortcut.label} ({shortcut.action})" if shortcut.action else shortcut.label)
        layout.addWidget(label, 1)

        shortcuts = self.application().shortcuts
        for key in shortcuts.keys(identifier=identifier):
            if self._recording == (identifier, key):
                layout.addWidget(self._create_recorder())
            elif shortcut.is_fixed:
                layout.addWidget(self._create_fixed_key(key=key))
            else:
                self._add_key(
                    layout=layout,
                    shortcut=shortcut,
                    key=key,
                )
        if shortcut.is_fixed:
            label.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")
            return row

        if self._recording == (identifier, None):
            layout.addWidget(self._create_recorder())
        add_button = library.FlatIconButton(
            icon_path=resources.icon("plus"),
            tool_tip="Add a key",
            hover_colour=theme.TEXT_STRONG,
        )
        add_button.setAccessibleName("Add")
        add_button.clicked.connect(functools.partial(self._start_recording, identifier, None))
        layout.addWidget(add_button)

        reset_button = library.FlatIconButton(
            icon_path=resources.icon("reset"),
            tool_tip="Go back to the default keys",
            hover_colour=theme.TEXT_STRONG,
        )
        reset_button.setAccessibleName("Reset")
        reset_button.setEnabled(shortcuts.is_customised(identifier=identifier))
        reset_button.clicked.connect(functools.partial(self._on_reset, identifier))
        layout.addWidget(reset_button)
        return row

    # ------------------------------------------------------------------------------------------------------------------
    def _add_key(self, layout: QtWidgets.QHBoxLayout, shortcut: Shortcut, key: str) -> None:
        """
        Adds a key to a row, and the button which takes it away.

        Args:
            layout: The layout of the row.
            shortcut: The shortcut.
            key: The key.

        """
        shortcuts = self.application().shortcuts
        clashing = shortcuts.clashing(identifier=shortcut.identifier, key=key)
        lines = ["Click to press another key"]
        if clashing:
            lines.append(f"Also for {self._names(shortcuts=clashing)}. Only one of them happens")
        overlap = self._overlap(shortcut=shortcut, key=key)
        if overlap:
            lines.append(overlap)

        button = QtWidgets.QToolButton()
        button.setText(key_text(key=key))
        button.setToolTip("\n".join(lines))
        button.setFocusPolicy(QtCore.Qt.NoFocus)
        button.setStyleSheet(
            KEY_STYLE.format(
                colour=(theme.ACCENT if clashing else theme.TEXT).name(),
                body=theme.BUTTON.name(),
                hover=theme.BUTTON_HOVER.name(),
                line=(theme.ACCENT if clashing else theme.LINE).name(),
            ),
        )
        button.clicked.connect(functools.partial(self._start_recording, shortcut.identifier, key))
        layout.addWidget(button)

        remove_button = library.FlatIconButton(
            icon_path=resources.icon("close"),
            tool_tip=f"Take {key_text(key=key)} away",
            hover_colour=theme.TEXT_STRONG,
        )
        remove_button.setAccessibleName(f"Remove {key}")
        remove_button.clicked.connect(functools.partial(self._on_remove, shortcut.identifier, key))
        layout.addWidget(remove_button)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _create_fixed_key(key: str) -> QtWidgets.QLabel:
        """
        Makes the label of a key which can not be changed.

        Args:
            key: The key.

        Returns:
            The label.

        """
        label = QtWidgets.QLabel(key_text(key=key))
        label.setObjectName("key")
        label.setToolTip("This key can not be changed")
        label.setStyleSheet(
            KEY_STYLE.format(
                colour=theme.TEXT_DIM.name(),
                body=theme.PANEL.name(),
                hover=theme.PANEL.name(),
                line=theme.LINE.name(),
            ),
        )
        return label

    # ------------------------------------------------------------------------------------------------------------------
    def _create_recorder(self) -> KeyRecorder:
        """
        Makes what waits for the user to press a key.

        Returns:
            The recorder.

        """
        recorder = KeyRecorder(colour=theme.ACCENT)
        recorder.recorded.connect(self._on_recorded)
        recorder.cancelled.connect(self._stop_recording)
        return recorder

    # ------------------------------------------------------------------------------------------------------------------
    def _names(self, shortcuts: list[Shortcut]) -> str:
        """
        Writes what some shortcuts do in a sentence.

        Args:
            shortcuts: The shortcuts.

        Returns:
            The text, such as "'Next mode' in Weight Brush".

        """
        return " and ".join(
            f"'{shortcut.label}' in {self._group_of(shortcut=shortcut)}"
            for shortcut in shortcuts
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _overlap(self, shortcut: Shortcut, key: str) -> str:
        """
        Says what else a key does while a tool runs, or the other way round.

        Args:
            shortcut: The shortcut which has the key.
            key: The key.

        Returns:
            The sentence, which is empty if it does nothing else.

        """
        others = self.application().shortcuts.overlapping(
            identifier=shortcut.identifier,
            key=key,
        )
        if not others:
            return ""
        if shortcut.tool:
            return f"While this tool runs, it is not for {self._names(shortcuts=others)}"
        return f"While that tool runs, it is for {self._names(shortcuts=others)} instead"

    # -- Recording a key
    # ------------------------------------------------------------------------------------------------------------------
    def _start_recording(self, identifier: str, replaces: str | None, *args: Any) -> None:
        """
        Waits for the user to press a key.

        Args:
            identifier: The shortcut it is for.
            replaces: The key it goes in place of, or None to add one.
            *args: Whatever the button passes, which is not used.

        """
        self._clear_message()
        self._recording = (identifier, replaces)
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _stop_recording(self) -> None:
        """
        Goes back to showing the keys as they are.

        """
        self._recording = None
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_recorded(self, key: str) -> None:
        """
        Gives the key to the shortcut, or asks first if something else has it.

        Args:
            key: The key which was pressed.

        """
        if self._recording is None:
            return

        identifier, replaces = self._recording
        self._stop_recording()
        if is_domain_key(key=key):
            self._message.setText("The number keys switch domains, so they can't be used here.")
            self._message.show()
            return

        shortcuts = self.application().shortcuts
        if shortcuts.matches(identifier=identifier, key=key):
            return

        shortcut = shortcuts.shortcut(identifier=identifier)
        give = functools.partial(self._give_key, shortcut, key, replaces)
        clashing = shortcuts.clashing(identifier=identifier, key=key)
        if clashing:
            self._ask(
                question=(
                    f"{key_text(key=key)} is for {self._names(shortcuts=clashing)}. "
                    f"Move it to '{shortcut.label}'?"
                ),
                agree="Move Key",
                agreed=give,
            )
        else:
            give()

    # ------------------------------------------------------------------------------------------------------------------
    def _give_key(self, shortcut: Shortcut, key: str, replaces: str | None) -> None:
        """
        Gives a key to a shortcut, and says if it also does something else.

        Args:
            shortcut: The shortcut.
            key: The key.
            replaces: The key it goes in place of, or None.

        """
        self.application().shortcuts.give_key(
            identifier=shortcut.identifier,
            key=key,
            replaces=replaces,
        )
        overlap = self._overlap(shortcut=shortcut, key=key)
        if overlap:
            self._message.setText(f"{key_text(key=key)}: {overlap[0].lower()}{overlap[1:]}")
            self._message.show()

    # -- The other buttons
    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove(self, identifier: str, key: str, *args: Any) -> None:
        """
        Takes a key away from a shortcut.

        Args:
            identifier: The shortcut.
            key: The key.
            *args: Whatever the button passes, which is not used.

        """
        self._clear_message()
        shortcuts = self.application().shortcuts
        shortcuts.set_keys(
            identifier=identifier,
            keys=[
                own
                for own in shortcuts.keys(identifier=identifier)
                if own != key
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_reset(self, identifier: str, *args: Any) -> None:
        """
        Goes back to the default keys of a shortcut.

        Args:
            identifier: The shortcut.
            *args: Whatever the button passes, which is not used.

        """
        self._clear_message()
        self.application().shortcuts.reset_keys(identifier=identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_reset_all(self, *args: Any) -> None:
        """
        Asks before going back to the default keys of everything.

        Args:
            *args: Whatever the button passes, which is not used.

        """
        self._ask(
            question="Go back to the default keys of everything? The keys you have chosen will be lost.",
            agree="Reset All",
            agreed=self.application().shortcuts.reset_all_keys,
        )

    # -- Asking
    # ------------------------------------------------------------------------------------------------------------------
    def _ask(self, question: str, agree: str, agreed: Any) -> None:
        """
        Asks the user something, below the list.

        Args:
            question: The question.
            agree: What the button which agrees says.
            agreed: Called if they do.

        """
        self._agreed = agreed
        self._message.setText(question)
        self._agree_button.setText(agree)
        for widget in (self._message, self._agree_button, self._refuse_button):
            widget.show()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_agreed(self, *args: Any) -> None:
        """
        Does what the user agreed to.

        Args:
            *args: Whatever the button passes, which is not used.

        """
        agreed = self._agreed
        self._clear_message()
        if agreed is not None:
            agreed()

    # ------------------------------------------------------------------------------------------------------------------
    def _clear_message(self, *args: Any) -> None:
        """
        Takes away what was said or asked.

        Args:
            *args: Whatever the button passes, which is not used.

        """
        self._agreed = None
        for widget in (self._message, self._agree_button, self._refuse_button):
            widget.hide()
