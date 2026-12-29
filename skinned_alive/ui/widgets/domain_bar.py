"""
The bar of domains along the top of the interface. It has a button for each
Domain plugin, so adding a domain is adding a plugin.

The number keys switch between them: 1 is the first from the left, 2 the second
and so on. They go by where a domain is in the bar, so a new one moves the keys of
those after it. That is why the user can not choose others, or use a number for
anything else.

The active domain is remembered for the next time a bar is made.
"""
import functools
import itertools
from typing import Any

from Qt import QtCore, QtWidgets

from . import library
from .supporting import theme
from ... import preferences
from ...application import DOMAIN_KEYS, App
from ...extensions.domains.base import Domain, domain_factory

# -- The preference which holds the identifier of the active domain
DOMAIN_PREFERENCE = "ui.domain"


# ----------------------------------------------------------------------------------------------------------------------
class DomainBar(QtWidgets.QWidget):
    """
    An icon for each domain, in a border of its colour, one of which is active. The
    name and the key are in its tool tip.
    """

    # -- The identifier of the domain which was made active
    activated = QtCore.Signal(str)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app: App, parent: QtWidgets.QWidget | None = None):
        """
        Makes the buttons, with the domain which was last active, or the first,
        and registers their keys until the bar is destroyed.

        Args:
            app: The App whose domains to show and shortcuts to register the keys with.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._app = app
        self._active: str | None = None
        self._buttons: dict[str, library.ColourButton] = {}
        self._group = QtWidgets.QButtonGroup(self)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)
        domains = domain_factory().domains()
        shortcuts = [
            app.shortcuts.register_shortcut(
                identifier=f"domain.{domain.identifier}",
                callable_object=functools.partial(self.set_active, identifier=domain.identifier),
                default_keys=[key] if key else [],
                label=domain.label,
                is_fixed=True,
            )
            for domain, key in itertools.zip_longest(domains, DOMAIN_KEYS[:len(domains)])
        ]
        for domain in domains:
            button = self._create_button(domain=domain)
            self._buttons[domain.identifier] = button
            self._group.addButton(button)
            # layout.addWidget(self._create_container(domain=domain, button=button))
            layout.addWidget(button)
        if self._buttons:
            # -- The plugin of the last one may be gone
            last = preferences.get_preference(preference_id=DOMAIN_PREFERENCE)
            self.set_active(identifier=last if last in self._buttons else next(iter(self._buttons)))

        # -- Not a method, as Qt drops connections to those before it emits this
        registry = app.shortcuts
        self.destroyed.connect(lambda *args: _unregister(registry=registry, shortcuts=shortcuts))

    # ------------------------------------------------------------------------------------------------------------------
    def buttons(self) -> dict[str, library.ColourButton]:
        """
        Gives the buttons.

        Returns:
            {domain identifier: button}, from left to right.

        """
        return dict(self._buttons)

    # ------------------------------------------------------------------------------------------------------------------
    def active(self) -> str | None:
        """
        Gives the active domain.

        Returns:
            Its identifier, or None when there are no domains.

        """
        return self._active

    # ------------------------------------------------------------------------------------------------------------------
    def set_active(self, identifier: str) -> None:
        """
        Makes a domain active, and emits activated if it was not already.

        Args:
            identifier: The identifier of the domain, which must be there.

        """
        self._buttons[identifier].setChecked(True)
        if identifier != self._active:
            # -- What the bar starts with is not a choice of the user
            if self._active is not None:
                preferences.set_preference(
                    preference_id=DOMAIN_PREFERENCE,
                    value=identifier,
                )
            self._active = identifier
            self.activated.emit(identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_button(self, domain: type[Domain]) -> library.ColourButton:
        """
        Makes the button of a domain.

        Args:
            domain: The domain.

        Returns:
            The button.

        """
        button = library.ColourButton(
            label=domain.label,
            colour=theme.domain_colour([domain.identifier]),
            icon_path=domain.icon,
            tool_tip=domain.description,
            parent=self,
        )
        button.follow_shortcut(
            shortcuts=self._app.shortcuts,
            identifier=f"domain.{domain.identifier}",
        )
        button.setCheckable(True)
        button.clicked.connect(lambda: self.set_active(identifier=domain.identifier))
        self._follow_overlays(button=button, domain=self._app.domain(identifier=domain.identifier))
        return button

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _follow_overlays(button: library.ColourButton, domain: Domain | None) -> None:
        """
        Shows what tools put over the icon of a domain, until the button is destroyed.

        Args:
            button: The button of the domain.
            domain: The domain of the App, or None if its plugin was only found after
                the App was made.

        """
        if domain is None:
            return

        def on_changed() -> None:
            """
            Shows the overlays there are now.

            """
            button.set_overlays(overlays=domain.icon_overlays().values())

        on_changed()
        changed = domain.icon_overlays_changed
        changed.connect(on_changed)
        button.destroyed.connect(lambda *args: changed.disconnect(on_changed))

    # ------------------------------------------------------------------------------------------------------------------
    def _create_container(self, domain: type[Domain], button: library.ColourButton) -> library.BorderedContainer:
        """
        Puts the button of a domain in a border, as the tools have.

        Args:
            domain: The domain.
            button: Its button.

        Returns:
            The container.

        """
        container = library.BorderedContainer(
            border_colour=theme.mixed(
                colour=theme.domain_colour([domain.identifier]),
                background=theme.PANEL,
                amount=0.4,
            ),
            background_colour=theme.PANEL,
            spacing=2,
            margin=2,
            parent=self,
        )
        container.add_widget(button, label=domain.label)
        return container


# ----------------------------------------------------------------------------------------------------------------------
def _unregister(registry: Any, shortcuts: list) -> None:
    """
    Takes the keys of a bar away.

    Args:
        registry: The shortcuts of the App.
        shortcuts: What was registered.

    """
    for shortcut in shortcuts:
        registry.unregister_shortcut(shortcut=shortcut)
