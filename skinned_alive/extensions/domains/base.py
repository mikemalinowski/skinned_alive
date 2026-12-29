"""
The base class and factory for domains.

A domain is an area of work, such as skinning or painting. It has a colour and
an icon, so that everything for the same work looks the same:

    class RiggingDomain(skinned_alive.Domain):
        identifier = "rigging"
        label = "Rigging"
        colour = "#c9e59a"
        icon = resources.icon("bone")

Tools and panels list the domains they belong to in expose_to_domains. The first
is their main one, which gives them their colour. The interface gets it from
theme.domain_colour, in skinned_alive/ui/widgets/supporting/theme.py.

The App creates one of each domain. While something is going on, a tool can say so
over the icon of its domain, which the domain knows nothing about:

    self.domain().apply_icon_overlay(
        label=self.identifier,
        icon=resources.icon("overlay_connection"),
        colour="#4f9dff",
        pulse=True,
    )
    self.domain().remove_icon_overlay(label=self.identifier)
"""
import dataclasses
import os

import factories
import signalling

from ... import constants


# ----------------------------------------------------------------------------------------------------------------------
class DomainFactory(factories.Factory):
    """
    The factory which finds every Domain plugin, both in the plugins folder next
    to this file and in the folders given by the plugin environment variable.
    Use as_singular (or domain_factory) to get the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for Domain plugins, identified by their
        identifier attribute. When two domains share an identifier, the one with
        the highest priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=Domain,
            plugin_identifier="identifier",
            versioning_identifier="priority",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "plugins",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls):
        """
        Returns the shared factory, creating it the first time this is called.

        Returns:
            The DomainFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
        return cls.instance

    # ------------------------------------------------------------------------------------------------------------------
    def domains(self) -> list[type["Domain"]]:
        """
        Gives every domain, in the order to show them.

        Returns:
            The domain classes.

        """
        return sorted(
            (
                self.request(identifier)
                for identifier in self.identifiers()
            ),
            key=lambda domain: (domain.order, domain.label),
        )


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class IconOverlay:
    """
    Something drawn over the icon of a domain. See Domain.apply_icon_overlay.
    """

    # -- The path of an image, which is drawn in the colour
    icon: str
    colour: str

    # -- Whether it slowly fades in and out
    pulse: bool = False


# ----------------------------------------------------------------------------------------------------------------------
class Domain:
    """
    The base class for every domain plugin. What a domain is like is on the class.
    The App creates one of each, which holds what tools have put over its icon.
    """
    identifier = ""

    # -- To replace a built in domain, such as to change its colour, use the same
    # -- identifier and a higher priority
    priority = 0

    # -- What the user sees, and what the domain is for
    label = ""
    description = ""

    # -- Such as "#d070cc". Use a soft, middling tone, as it is drawn on dark backgrounds and
    # -- mixed with them for anything which should be darker.
    colour = ""

    # -- The path of an image, such as skinned_alive.resources.icon("bone"). It
    # -- is drawn in the colour of the domain.
    icon: str | None = None

    # -- Domains are shown from the lowest to the highest
    order = 100

    # -- The identifier of a tool to activate when the user switches to this
    # -- domain, or None to leave whatever is running. See Tool.activate.
    default_tool_activation: str | None = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Called once by the App. It starts with only its icon.

        """
        # -- {label: overlay}, with the lowest first
        self._icon_overlays: dict[str, IconOverlay] = {}

        # -- Emitted with nothing when an overlay is applied or removed
        self.icon_overlays_changed = signalling.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def apply_icon_overlay(self, label: str, icon: str, colour: str, pulse: bool = False) -> None:
        """
        Draws something over the icon of this domain, above any other overlays. An
        overlay with the same label is replaced, and keeps its place.

        Args:
            label: What to remove it by. Use the identifier of the tool, so that no
                tool takes away what belongs to another.
            icon: The path of an image, such as resources.icon("overlay_connection").
                It is the size of the icon of the domain.
            colour: The colour to draw it in, such as "#4f9dff".
            pulse: Whether it slowly fades in and out.

        """
        overlay = IconOverlay(icon=icon, colour=colour, pulse=pulse)
        if self._icon_overlays.get(label) == overlay:
            return

        self._icon_overlays[label] = overlay
        self.icon_overlays_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def remove_icon_overlay(self, label: str) -> None:
        """
        Takes an overlay away. Nothing happens if there is none with the label.

        Args:
            label: The label it was applied with.

        """
        if self._icon_overlays.pop(label, None) is not None:
            self.icon_overlays_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def icon_overlays(self) -> dict[str, IconOverlay]:
        """
        Gives what is over the icon.

        Returns:
            {label: overlay}, with the lowest first.

        """
        return dict(self._icon_overlays)


# ----------------------------------------------------------------------------------------------------------------------
def domain_factory() -> DomainFactory:
    """
    Returns the shared factory of domains.

    Returns:
        The DomainFactory instance.

    """
    return DomainFactory.as_singular()
