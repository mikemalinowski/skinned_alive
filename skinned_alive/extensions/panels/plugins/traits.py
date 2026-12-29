"""
The Traits panel, which shows the traits of one item. Each trait gives its own
widget from ui(), so nothing here knows what is in them.
"""
import functools
import logging
import weakref
from typing import Any

from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

log = logging.getLogger(__name__)

# -- What the lock says when the mouse is over it
UNLOCKED = "Follows the selection. Click to stay on this item."
LOCKED = "Stays on this item. Click to follow the selection."


# ----------------------------------------------------------------------------------------------------------------------
class TraitsPanel(skinned_alive.Panel):
    """
    Shows the item which was selected last, with a tab for each of its traits
    which has a widget. The lock keeps it on one item, and a second panel can be
    opened to see two.
    """

    identifier = "traits"
    label = "Traits"
    icon = resources.icon("trait")
    menu_path = "Window/Panels/Traits"
    allow_multiple = True
    expose_to_domains = ["selection"]

    # -- Room for a few rows, as the panels above and below it take what they can
    MINIMUM_HEIGHT = 120

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application, parent=None):
        """
        Shows what is selected in the scene of the application.

        Args:
            application: The App whose scene to show.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )
        self._colour = theme.domain_colour(self.expose_to_domains)

        # -- The item shown, and the traits it had when its tabs were made
        self._item_reference: weakref.ref | None = None
        self._shown_traits: list[str] = []

        # -- The trait the user chose last, which is shown for every item which
        # -- has it
        self._chosen_trait: str | None = None

        # -- Says that the item it was locked to has gone, until something else
        # -- is selected
        self._notice = ""

        self._is_locked = False
        self._lock_button = library.FlatIconButton(
            icon_path=resources.icon("unlock"),
            tool_tip=UNLOCKED,
        )
        self._lock_button.clicked.connect(self._on_lock_clicked)

        self._tabs = library.VerticalTabWidget(colour=self._colour, parent=self)
        self._tabs.tab_clicked.connect(self._on_tab_clicked)

        # -- What there is to say when there are no tabs
        self._message = QtWidgets.QLabel(self)
        self._message.setAlignment(QtCore.Qt.AlignCenter)
        self._message.setWordWrap(True)
        self._message.setContentsMargins(12, 12, 12, 12)
        self._message.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")

        self._pages = QtWidgets.QStackedWidget(self)
        self._pages.setMinimumHeight(self.MINIMUM_HEIGHT)
        self._pages.addWidget(self._message)
        self._pages.addWidget(self._tabs)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._pages)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        self._refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def header_widgets(self) -> list[QtWidgets.QWidget]:
        """
        Gives the lock.

        Returns:
            The button.

        """
        return [self._lock_button]

    # -- State
    # ------------------------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        """
        Gives which trait to show.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "trait": self._chosen_trait,
        }

    # ------------------------------------------------------------------------------------------------------------------
    def restore_state(self, state: dict) -> None:
        """
        Puts back what state gave.

        Args:
            state: The dictionary given by state.

        """
        self._chosen_trait = state.get("trait")
        if self._chosen_trait in self._tabs.keys():
            self._tabs.set_current(key=self._chosen_trait)

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def item(self) -> skinned_alive.Item | None:
        """
        Gives the item which is shown.

        Returns:
            The item, or None if there is none.

        """
        return self._item_reference() if self._item_reference else None

    # ------------------------------------------------------------------------------------------------------------------
    def is_locked(self) -> bool:
        """
        Says whether the panel stays on its item.

        Returns:
            True if it takes no notice of the selection.

        """
        return self._is_locked

    # ------------------------------------------------------------------------------------------------------------------
    def set_locked(self, locked: bool) -> None:
        """
        Stays on the item which is shown, or goes back to the selection.

        Args:
            locked: True to stay on the item.

        """
        self._is_locked = locked
        self._lock_button.set_icon(icon_path=resources.icon("lock" if locked else "unlock"))
        self._lock_button.set_colour(self._colour if locked else theme.TEXT_DIM)
        self._lock_button.setToolTip(LOCKED if locked else UNLOCKED)
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows the item which was selected last, or the one it is locked to.

        """
        self._refresh_timer.stop()
        scene = self.application().scene()

        if self.is_locked():
            item = self.item()
            if item is None or scene.find_item(guid=item.guid()) is not item:
                # -- In another scene it was not deleted, so there is nothing to say
                if item is None or item.scene() is scene:
                    self._notice = f"{self.subtitle()} was deleted.\nThis follows the selection again."
                self.set_locked(locked=False)
                self._refresh_timer.stop()

        if not self.is_locked():
            item = None if self._notice else scene.selection().last_item()

        self._show_item(item=item)
        self._follow(scene=scene, item=item)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_item(self, item: skinned_alive.Item | None) -> None:
        """
        Shows the traits of an item. The tabs are only made again when it is
        another item, or has other traits.

        Args:
            item: The item, or None for none.

        """
        traits = item.assigned_traits() if item is not None else []
        if item is not self.item() or traits != self._shown_traits:
            self._item_reference = weakref.ref(item) if item is not None else None
            self._shown_traits = traits
            self._tabs.set_tabs(
                tabs=self._create_tabs(item=item),
                current=self._chosen_trait,
            )

        name = (item.trait(constants.DEFAULT_TRAIT).name() or item.item_type) if item is not None else ""
        self.set_subtitle(name)
        self._lock_button.setEnabled(item is not None)
        self._message.setText(self._notice or (f"{name} has nothing to show" if name else "Nothing is selected"))
        self._pages.setCurrentWidget(self._tabs if self._tabs.keys() else self._message)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_tabs(self, item: skinned_alive.Item | None) -> list[library.VerticalTab]:
        """
        Makes a tab for each trait which has a widget.

        Args:
            item: The item, or None for none.

        Returns:
            The tabs, with the trait of the highest priority first.

        """
        if item is None:
            return []

        # -- Only those which have a ui of their own, rather than asking them
        # -- all, as making a widget can be slow
        return [
            library.VerticalTab(
                key=trait.identifier,
                label=trait.identifier.replace("_", " ").capitalize(),
                create=functools.partial(self._create_page, trait=trait),
            )
            for trait in reversed(item.traits())
            if type(trait).ui is not skinned_alive.ItemTrait.ui
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _create_page(trait: skinned_alive.ItemTrait) -> QtWidgets.QWidget | None:
        """
        Asks a trait for its widget. One which fails is logged.

        Args:
            trait: The trait.

        Returns:
            The widget, or None if it has none.

        """
        try:
            return trait.ui()
        except Exception:
            log.exception(f"Could not make the widget of the {trait.identifier!r} trait")
            return None

    # -- What the scene says
    # ------------------------------------------------------------------------------------------------------------------
    def _follow(self, scene: skinned_alive.Scene, item: skinned_alive.Item | None) -> None:
        """
        Listens to everything which changes what is shown.

        Args:
            scene: The scene.
            item: The item which is shown, or None.

        """
        self.follow(
            signals=[scene.selection().changed],
            slot=self._on_selection_changed,
        )
        signals = [self.application().scene_changed, scene.item_removed]
        if item is not None:
            signals += [item.traits_changed, item.trait(constants.DEFAULT_TRAIT).name_changed]
        self.follow(
            signals=signals,
            slot=self._on_changed,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_changed(self, *args: Any) -> None:
        """
        Refreshes when something shown has changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_selection_changed(self, type_identifier: str) -> None:
        """
        Shows what was selected.

        Args:
            type_identifier: The type of the selection which changed.

        """
        self._notice = ""
        self._refresh_timer.start()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_lock_clicked(self, *args: Any) -> None:
        """
        Locks the panel to its item, or unlocks it.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.set_locked(locked=not self._is_locked)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_tab_clicked(self, key: str) -> None:
        """
        Remembers which trait to show for the next item.

        Args:
            key: The identifier of the trait.

        """
        self._chosen_trait = key
