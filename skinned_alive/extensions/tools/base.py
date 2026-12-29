"""
The base class and factory for tools.

A tool holds a related set of operations, such as smoothing skin weights, and
gives the application a widget for them through ui(). The application knows
nothing else about a tool: it asks for the widget and puts it in the tools
column while one of the tool's domains is active. The widget connects its own
buttons and fields to the tool's methods.

An operation can be one-shot, such as smoothing the selected vertices, or it
can take over a viewport's input for a while, such as a brush or a gizmo.
"""
import os
import weakref
from typing import Any

import factories

from ... import preferences
from ... import constants
from ..libraries.base import disable_unsupported


# ----------------------------------------------------------------------------------------------------------------------
class ToolFactory(factories.Factory):
    """
    The factory which finds every Tool plugin, both in the plugins folder next
    to this file and in the folders given by the plugin environment variable.
    Use as_singular (or tool_factory) to get the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for Tool plugins, identified by their
        identifier attribute. When two tools share an identifier, the one with
        the highest priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=Tool,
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
        When it is created, the preferences of every tool it found are
        declared.

        Returns:
            The ToolFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
class Tool:
    """
    The base class for every tool plugin.

    A tool is created once and lives for as long as the application does.
    ui() may be called more than once, such as when a panel is rebuilt, so a
    tool should not keep hold of the widgets it builds. To keep a widget in
    step with the tool, give the tool a signal and connect the widget to it,
    following the rules in ui() for how the widget manages that connection.
    """
    identifier = ""

    # -- If you want to locally override a built in tool, for instance if you are
    # -- a studio and want to replace a particular tool, you can use the same
    # -- identifier but increase your tools priority value.
    priority = 0

    # -- The application has domains, these are to allow the user to focus on
    # -- a particular aspect of their work. For instance, transformation, or
    # -- selection or skin operations or painting etc. Tools will be shown within
    # -- the domains if they declare themselves as part of that domain. A tool
    # -- can be visible in multiple domains, of which the first is its main one.
    # -- See skinned_alive/extensions/domains/base.py.
    expose_to_domains = []

    # -- Tools go from the lowest to the highest down the tools column, after any
    # -- which are mainly for the active domain. Those which are the same go by
    # -- their identifiers.
    order = 100

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries = []

    # -- The preferences this tool reads, as a list of Preference. See
    # -- skinned_alive.preferences.
    preferences: list = []

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Called once by the application. Only a weak reference to the
        application is kept, so a tool never keeps it alive.

        Args:
            application: The application the tool belongs to, which gives it
                the scene, the selection and the viewports.

        """
        self._application_reference = weakref.ref(application)

    # ------------------------------------------------------------------------------------------------------------------
    def application(self) -> Any:
        """
        Gives the application this tool belongs to.

        Returns:
            The application, or None if it no longer exists.

        """
        return self._application_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def domain(self) -> Any:
        """
        Gives the main domain of this tool, which is the first it is exposed to. Use
        its apply_icon_overlay to show there that something is going on. For any
        other domain use application().domain.

        Returns:
            The Domain, or None if the tool has none or there is no such domain.

        """
        if not self.expose_to_domains:
            return None
        return self.application().domain(identifier=self.expose_to_domains[0])

    # ------------------------------------------------------------------------------------------------------------------
    def send_message(self, text: str, kind: Any, in_view: bool = True) -> None:
        """
        Says something to the user, such as why nothing was done. It fades in
        the viewport, and is written to the log. Never open a dialog for this.

        Args:
            text: What to say, as a sentence with no full stop.
            kind: One of skinned_alive.MessageKind.
            in_view: False to only log it, for a success which the user can
                already see.

        """
        self.application().send_message(
            text=text,
            kind=kind,
            source=self.identifier,
            in_view=in_view,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def activate(self) -> None:
        """
        Makes this the tool in use, such as when the user switches to a domain
        which has it as its default_tool_activation. A tool which runs until it
        is stopped starts here, and does nothing if it is already running. For
        any other there is nothing to do.

        """

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: Any = None):
        """
        Builds the widget for this tool, with its signals already connected to
        the tool's methods. The application shows it in the tools column while one
        of the tool's domains is active.

        What it looks like is up to the tool. Most give a BorderedContainer with
        a ColourButton for each operation, from skinned_alive.ui.widgets.library.

        A tool can be in several domains, so it is given the one it is shown in
        and can tailor itself to it: take its colour, or show other operations.

        Set the skinned_alive_tooltip property of the widget to the name of a help
        page, and that of any button which has a page of its own. The page shows
        while shift is held. See skinned_alive.extensions.help.

        This may be called more than once, such as when the domain changes, so
        the widget is responsible for its own connections:

        * Hold the tool, the application, the scene and any items through
          weakref, so the widget never keeps them alive.
        * Anything the widget connects to a tool or model signal must be
          disconnected when the widget is destroyed (QObject.destroyed). Those
          signals hold what is connected to them, and would otherwise call into
          a deleted widget.
        * Trait signals only hold their callables weakly, so keep anything
          connected to one alive for as long as the widget, such as on the
          widget itself, rather than connecting a lambda.

        Args:
            domain: The Domain class the widget is shown in, or None if it is
                shown somewhere else. It must still give a widget then.

        Returns:
            The QWidget, or None if the tool has no widget.

        """
        return None


# ----------------------------------------------------------------------------------------------------------------------
def tool_factory():
    """
    Returns the shared factory of tools.

    Returns:
        The ToolFactory instance.

    """
    return ToolFactory.as_singular()
