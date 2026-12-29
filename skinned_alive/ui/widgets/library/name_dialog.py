"""
A window which asks for a name, and does not take one which can not be used.
"""
from collections.abc import Callable

from Qt import QtWidgets

from ..supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class NameDialog(QtWidgets.QDialog):
    """
    Says what is wrong with a name as it is typed, and can only be accepted when
    nothing is:

        dialog = library.NameDialog(title="Create Bone", name="bone01", problem_of=problem_of)
        if dialog.exec():
            create(name=dialog.name())

    To ask for more than a name, make a subclass which adds to rows.
    """

    WIDTH = 320

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        title: str,
        name: str,
        problem_of: Callable[[str], str],
        accept_label: str = "Create",
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the window, with the name selected so that typing replaces it.

        Args:
            title: The title of the window.
            name: The name to offer.
            problem_of: Given a name, says why it can not be used, or gives nothing
                when it can be.
            accept_label: What the button which accepts it says.
            parent: The parent widget, or None for the window which is in use.

        """
        super().__init__(parent or QtWidgets.QApplication.activeWindow())
        self.setWindowTitle(title)
        self.setPalette(theme.dark_palette())
        self.setMinimumWidth(self.WIDTH)
        self._problem_of = problem_of

        self.field = QtWidgets.QLineEdit(name, self)
        self.field.setAccessibleName("Name")
        self.field.selectAll()
        self.problem_label = QtWidgets.QLabel(self)
        self.problem_label.setWordWrap(True)
        self.button_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel, self)
        self.accept_button = self.button_box.addButton(accept_label, QtWidgets.QDialogButtonBox.AcceptRole)
        self.accept_button.setDefault(True)

        # -- Where a subclass adds what else it asks for, above the name
        self.rows = QtWidgets.QVBoxLayout()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(self.rows)
        layout.addWidget(self.field)
        layout.addWidget(self.problem_label)
        layout.addWidget(self.button_box)

        self.field.textChanged.connect(self.update_problem)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        self.update_problem()

    # ------------------------------------------------------------------------------------------------------------------
    def name(self) -> str:
        """
        Gives what has been typed.

        Returns:
            The name.

        """
        return self.field.text().strip()

    # ------------------------------------------------------------------------------------------------------------------
    def update_problem(self, *args) -> None:
        """
        Says what is wrong with the name, if anything is.

        Args:
            *args: Whatever a signal passes, which is not used.

        """
        problem = self._problem_of(self.name())
        self.problem_label.setText(problem)
        self.accept_button.setEnabled(not problem)

    # ------------------------------------------------------------------------------------------------------------------
    def accept(self) -> None:
        """
        Closes the window, unless there is still something wrong.

        """
        if not self._problem_of(self.name()):
            super().accept()
