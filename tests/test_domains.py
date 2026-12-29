"""
Tests for the domains, and for what is coloured by them.
"""
import os

import pytest
from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.extensions.domains.base import DomainFactory, domain_factory
from skinned_alive.extensions.panels.base import panel_factory
from skinned_alive.extensions.tools.base import tool_factory
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.domain_bar import DomainBar
from skinned_alive.ui.widgets.supporting import theme

BUILT_IN = ["selection", "painting", "skinning", "transformation", "creation", "connection"]

STUDIO_DOMAINS = """
import skinned_alive


class RiggingDomain(skinned_alive.Domain):
    identifier = "rigging"
    label = "Rigging"
    colour = "#c9e59a"
    order = 35


class StudioSkinningDomain(skinned_alive.Domain):
    identifier = "skinning"
    label = "Skinning"
    colour = "#ffffff"
    order = 30
    priority = 10
"""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def qt_application():
    """
    Gives the QApplication, which widgets need.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
def contrast(first, second):
    """
    Works out how well one colour can be seen on another, as WCAG does.

    Args:
        first: One QColor.
        second: The other.

    Returns:
        From 1, for the same colour, to 21. Icons should have at least 3.

    """
    luminances = sorted(
        sum(
            weight * (part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4)
            for weight, part in zip((0.2126, 0.7152, 0.0722), colour.getRgbF()[:3])
        )
        for colour in (first, second)
    )
    return (luminances[1] + 0.05) / (luminances[0] + 0.05)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_built_in_domains():
    """
    They are in order, and each has all that is needed to show it, with a colour
    of its own which stands out from the background.

    """
    domains = domain_factory().domains()
    assert [domain.identifier for domain in domains] == BUILT_IN
    assert len({domain.colour for domain in domains}) == len(domains)
    for domain in domains:
        assert domain.label and domain.description
        assert domain.icon.endswith(".svg")
        assert os.path.exists(domain.icon)
        assert contrast(QtGui.QColor(domain.colour), theme.PANEL) > 3.5


# ----------------------------------------------------------------------------------------------------------------------
def test_tools_and_panels_only_name_domains_which_there_are():
    """
    The built in tools and panels only name domains which there are. Every
    tool needs one, as the tool bar only shows a tool in its domains. A panel
    which belongs to no domain, such as Preferences, takes the accent colour.

    """
    for plugin in tool_factory().plugins():
        assert plugin.expose_to_domains, plugin.identifier

    for plugin in [*tool_factory().plugins(), *panel_factory().plugins()]:
        assert set(plugin.expose_to_domains) <= set(BUILT_IN), plugin.identifier


# ----------------------------------------------------------------------------------------------------------------------
def test_the_colour_of_a_domain():
    """
    The first domain which there is gives the colour, or else it is the accent.

    """
    pink = QtGui.QColor(domain_factory().request("skinning").colour)
    assert theme.domain_colour(["skinning", "painting"]) == pink
    assert theme.domain_colour(["missing", "skinning"]) == pink
    assert theme.domain_colour(["missing"]) == theme.ACCENT
    assert theme.domain_colour([]) == theme.ACCENT


# ----------------------------------------------------------------------------------------------------------------------
def test_a_studio_can_add_and_replace_domains(app, tmp_path, monkeypatch, qt_application):
    """
    Domains on the plugin path are in the bar, and a higher priority replaces a
    built in one along with its colour.

    """
    (tmp_path / "studio_domains.py").write_text(STUDIO_DOMAINS, encoding="utf-8")
    monkeypatch.setenv(constants.PLUGIN_ENVVAR, str(tmp_path))
    monkeypatch.setattr(DomainFactory, "instance", None)

    bar = DomainBar(app=app)
    assert list(bar.buttons()) == [*BUILT_IN[:3], "rigging", *BUILT_IN[3:]]
    assert theme.domain_colour(["skinning"]).name() == "#ffffff"
    bar.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_domain_bar(app, qt_application):
    """
    One domain is active, starting with the first, and each is shown by its icon.

    """
    bar = DomainBar(app=app)
    activated = []
    bar.activated.connect(activated.append)
    assert bar.active() == "selection"

    for _ in range(2):
        bar.buttons()["skinning"].click()
    assert activated == ["skinning"]
    assert bar.active() == "skinning"
    assert [name for name, button in bar.buttons().items() if button.isChecked()] == ["skinning"]

    # -- Only icons, with the name in the tool tip
    for domain in domain_factory().domains():
        button = bar.buttons()[domain.identifier]
        assert not button.icon().isNull()
        assert button.text() == ""
        assert button.toolTip().startswith(domain.label)

        # -- Straight in the bar, with no border round it
        assert button.parentWidget() is bar
    bar.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_switching_domain_activates_its_tool(monkeypatch, caplog):
    """
    A domain can start a tool when the user switches to it. One which does not
    ask for a tool leaves what is running, and so does one whose tool is missing.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = skinned_alive.SkinnedAliveWidget()
    app = widget.app
    buttons = widget.domain_bar.buttons()

    # -- Every tool a built in domain asks for is there, and in that domain
    for domain in domain_factory().domains():
        if domain.default_tool_activation is not None:
            assert domain.identifier in app.tool(domain.default_tool_activation).expose_to_domains

    # -- With nothing running, it selects
    assert app.tool("select").is_selecting()
    assert widget.tool_bar.tool_widgets()["select"].widgets()[0].isChecked()

    buttons["transformation"].click()
    assert app.tool("move").is_running()
    assert widget.tool_bar.tool_widgets()["move"].findChildren(library.ColourButton)[0].isChecked()
    assert not app.tool("select").is_selecting()

    buttons["skinning"].click()
    assert app.tool("move").is_running()

    buttons["painting"].click()
    assert app.tool("weight_brush").is_running()
    assert not app.tool("move").is_running()

    buttons["selection"].click()
    assert app.tool("select").is_selecting()
    assert not app.tool("weight_brush").is_running()

    monkeypatch.setattr(domain_factory().request("creation"), "default_tool_activation", "missing")
    buttons["creation"].click()
    assert "'missing', which does not exist" in caplog.text
    assert app.tool("select").is_selecting()

    app.close()
    widget.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_border_of_a_button(qt_application):
    """
    It is black, and in the colour of the button while that is checked.

    """
    button = library.ColourButton(label="Paint", colour=theme.VIEWPORT_CONTENT)
    button.setCheckable(True)
    button.resize(26, 26)

    def border_and_body():
        """
        Draws the button.

        Returns:
            The colour half way down its left edge, and that just inside it.

        """
        image = button.grab().toImage()
        return image.pixelColor(0, 13), image.pixelColor(3, 13)

    assert border_and_body() == (theme.BUTTON_BORDER, theme.BUTTON)

    button.setChecked(True)
    border, body = border_and_body()
    assert border.blue() > border.red() > theme.BUTTON.red()
    assert body.blue() > body.red()
    button.deleteLater()

# ----------------------------------------------------------------------------------------------------------------------
def test_icon_overlays():
    """
    An overlay belongs to its label, so one tool can not take away what another put there.
    The domain only says that they changed when they did.

    """
    domain = domain_factory().request("skinning")()
    count = []
    domain.icon_overlays_changed.connect(lambda: count.append(None))
    icon = resources.icon("bone")
    domain.apply_icon_overlay(label="first", icon=icon, colour="#ff0000", pulse=True)
    domain.apply_icon_overlay(label="first", icon=icon, colour="#ff0000", pulse=True)
    domain.apply_icon_overlay(label="second", icon=icon, colour="#00ff00")
    domain.remove_icon_overlay(label="third")
    assert len(count) == 2

    # -- Replaced where it is
    domain.apply_icon_overlay(label="first", icon=icon, colour="#0000ff")
    first, second = domain.icon_overlays().values()
    assert (first.colour, second.colour) == ("#0000ff", "#00ff00")
    domain.remove_icon_overlay(label="first")
    assert list(domain.icon_overlays()) == ["second"]
    assert len(count) == 4
    assert not domain_factory().request("skinning")().icon_overlays()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_tool_reaches_its_domain(app):
    """
    A tool gets the domain of its App, which is the main one of those it is in, and can
    reach any other through the App.

    """
    assert [
        domain.identifier
        for domain in app.domains()
    ] == BUILT_IN
    for tool in app.tools():
        assert tool.domain() is app.domain(tool.expose_to_domains[0])
    assert app.domain("nothing") is None


# ----------------------------------------------------------------------------------------------------------------------
def test_the_button_shows_the_overlays(app, qt_application):
    """
    The button of a domain draws what is over its icon, and only keeps drawing while
    something pulses. A new bar shows what there is, and one which has gone is let go of.

    """
    domain = app.domain("skinning")
    bar = DomainBar(app=app)
    button = next(
        child
        for child in bar.findChildren(library.ColourButton)
        if child.accessibleName() == domain.label
    )
    plain = button.grab().toImage()
    domain.apply_icon_overlay(label="test", icon=domain.icon, colour="#00ff00")
    assert button.grab().toImage() != plain
    assert not button.is_pulsing()

    domain.apply_icon_overlay(label="test", icon=domain.icon, colour="#00ff00", pulse=True)
    assert button.is_pulsing() and button._pulse_timer.isActive()
    other = DomainBar(app=app)
    assert any(
        child.is_pulsing()
        for child in other.findChildren(library.ColourButton)
    )

    domain.remove_icon_overlay(label="test")
    assert not button._pulse_timer.isActive()
    assert button.grab().toImage() == plain

    for widget in (bar, other):
        widget.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    domain.apply_icon_overlay(label="test", icon=domain.icon, colour="#00ff00")
