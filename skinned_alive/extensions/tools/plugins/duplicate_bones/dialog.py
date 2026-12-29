"""
The window which asks how to rename the copies, and shows what they will be called.
"""
from collections.abc import Callable
from typing import Any

from Qt import QtWidgets

from skinned_alive.ui.widgets import library
from .naming import new_names


# ----------------------------------------------------------------------------------------------------------------------
class DuplicateBonesDialog(library.NameDialog):
    """
    Asks for a search and a replacement, where the search is a regular expression. The
    field of the NameDialog is the replacement.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        names: list[str],
        search: str,
        replacement: str,
        problem_of_name: Callable[[str], str],
        parent: Any = None,
    ):
        """
        Creates the window.

        Args:
            names: The names of the bones to copy.
            search: The search to offer.
            replacement: The replacement to offer.
            problem_of_name: Given a name, says why it can not be used, or gives
                nothing when it can be.
            parent: The parent widget, or None for the window which is in use.

        """
        self._names = names
        self._problem_of_name = problem_of_name

        # -- Made first, as the NameDialog looks for problems as soon as it is made
        self.search = QtWidgets.QLineEdit(search)
        self.search.setAccessibleName("Search")
        self.preview = QtWidgets.QTableWidget(len(names), 2)
        super().__init__(
            title="Duplicate Bones",
            name=replacement,
            problem_of=self._update_preview,
            accept_label="Duplicate",
            parent=parent,
        )
        self.field.setAccessibleName("Replace With")
        self.preview.setAccessibleName("Names")
        self.preview.setHorizontalHeaderLabels(["Bone", "Copy"])
        self.preview.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.preview.verticalHeader().hide()
        self.preview.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.preview.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.search.textChanged.connect(self.update_problem)
        for widget in (
            self.preview,
            QtWidgets.QLabel("Search for, which is a regular expression"),
            self.search,
            QtWidgets.QLabel("Replace with"),
        ):
            self.rows.addWidget(widget)

    # ------------------------------------------------------------------------------------------------------------------
    def replacement(self) -> str:
        """
        Gives what to replace matches with.

        Returns:
            The replacement.

        """
        return self.name()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_preview(self, replacement: str) -> str:
        """
        Shows the names of the copies.

        Args:
            replacement: What to replace matches with.

        Returns:
            What is wrong with them, or empty when nothing is.

        """
        names, problem = new_names(
            names=self._names,
            search=self.search.text(),
            replacement=replacement,
            problem_of_name=self._problem_of_name,
        )
        for row, name in enumerate(self._names):
            self.preview.setItem(row, 0, QtWidgets.QTableWidgetItem(name))
            self.preview.setItem(row, 1, QtWidgets.QTableWidgetItem(names[row] if names else ""))
        return problem
