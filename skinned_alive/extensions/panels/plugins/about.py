"""
The About dialog, which says which version this is and where the project is.
"""
import webbrowser
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.ui.widgets.supporting import theme

# -- The size of the icon, in pixels
ICON_SIZE = 64


# ----------------------------------------------------------------------------------------------------------------------
class AboutPanel(skinned_alive.Panel):
    """
    Shows the version of Skinned Alive, and a link to it on GitHub.
    """

    identifier = "about"
    label = "About Skinned Alive"
    menu_path = "About/About Skinned Alive"
    placement = skinned_alive.Placement.MODAL
    floating_size = QtCore.QSize(380, 230)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any, parent: QtWidgets.QWidget | None = None):
        """
        Lays out what there is to say.

        Args:
            application: The App the panel belongs to.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )

        icon = QtWidgets.QLabel(self)
        icon.setPixmap(QtGui.QIcon(resources.app_icon()).pixmap(ICON_SIZE, ICON_SIZE))

        name = QtWidgets.QLabel("Skinned Alive", self)
        name.setStyleSheet(f"font-size: 20px; font-weight: bold; color: {theme.TEXT_STRONG.name()};")

        # -- It can be selected, to be copied into a report of a problem
        self.version_label = QtWidgets.QLabel(f"Version {skinned_alive.__version__}", self)
        self.version_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

        url = constants.GITHUB_URL
        self.link_label = QtWidgets.QLabel(self)
        self.link_label.setText(
            f'<a href="{url}" style="color: {theme.TEXT_STRONG.name()};">{url.removeprefix("https://")}</a>',
        )
        self.link_label.linkActivated.connect(webbrowser.open)

        self.button_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, parent=self)
        self.button_box.rejected.connect(self.request_close)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(6)
        layout.addStretch(1)
        for label in (icon, name, self.version_label, self.link_label):
            layout.addWidget(label, 0, QtCore.Qt.AlignHCenter)
        layout.addStretch(1)
        layout.addWidget(self.button_box)
