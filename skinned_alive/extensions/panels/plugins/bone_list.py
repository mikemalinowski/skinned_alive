"""
The Bone List panel, which shows every bone in the scene, how many vertices each
has weight on, and which are locked.

To the user every skin can use every bone, so there is nothing to add or remove.
What the counts are of depends on the vertices selected: they cover the skins of
those, or every skin when none are selected.
"""
import weakref
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants, preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme
from skinned_alive.ui.widgets.supporting.row_delegate import RowDelegate
from skinned_alive.ui.widgets.supporting.toggle_column_delegate import ToggleColumnDelegate

# -- The columns
LOCK_COLUMN = 0
BONE_COLUMN = 1
COUNT_COLUMN = 2

# -- What the list can be sorted by. These are saved, so do not change them.
SORT_BY_HIERARCHY = "hierarchy"
SORT_BY_NAME = "name"
SORT_BY_INFLUENCE = "influence"

# -- The least time, in milliseconds, between two counts while weights change, as
# -- a brush changes them many times a second
COUNT_INTERVAL = 150

# -- How many colours the names are shown in, from no influence to the most
HEAT_STEPS = 256

# -- How bright a name must be to be read on the list, as its luminance. The heat ramp
# -- starts with a navy which is far darker than this.
LEAST_LUMINANCE = 0.22


# ----------------------------------------------------------------------------------------------------------------------
class BoneRow(NamedTuple):
    """
    What is shown for one bone.
    """

    # -- A weakref to the bone
    bone: weakref.ref
    name: str
    count: int

    # -- The sum of its weights, where 1 is that of the bone with the most
    influence: float

    # -- Partly locked is locked on some of the skins shown, but not all
    lock: QtCore.Qt.CheckState


# ----------------------------------------------------------------------------------------------------------------------
class BoneListModel(QtCore.QAbstractTableModel):
    """
    The rows of the list, which it is given in order.
    """

    DOT_SIZE = 8

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, colour: QtGui.QColor = theme.ACCENT, parent: QtCore.QObject | None = None):
        """
        Creates an empty model.

        Args:
            colour: The colour of the bones which have influence.
            parent: The parent object.

        """
        super().__init__(parent)
        self._rows: list[BoneRow] = []
        self._colour = colour

        # -- Shows which bones have influence without reading the numbers
        self._dot = self._create_dot(colour=colour)
        self._no_dot = self._create_dot(colour=theme.LINE_STRONG)

        # -- What the names are coloured with, and how much of it shows
        self._heat_colours: list[QtGui.QColor] = []
        self._heat_opacity = 0.0

    # ------------------------------------------------------------------------------------------------------------------
    def rows(self) -> list[BoneRow]:
        """
        Gives what is shown.

        Returns:
            The rows, from the top.

        """
        return list(self._rows)

    # ------------------------------------------------------------------------------------------------------------------
    def set_rows(self, rows: Sequence[BoneRow]) -> bool:
        """
        Shows these rows. When they are for the same bones as before the view
        keeps its place and its selection, and otherwise it starts again.

        Args:
            rows: The rows, from the top.

        Returns:
            True if the view starts again.

        """
        if rows == self._rows:
            return False

        bones_before = [
            row.bone
            for row in self._rows
        ]
        bones = [
            row.bone
            for row in rows
        ]
        if bones == bones_before:
            self._rows = list(rows)
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(rows) - 1, COUNT_COLUMN),
            )
            return False

        self.beginResetModel()
        self._rows = list(rows)
        self.endResetModel()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def set_heat_colours(self, colours: Sequence[QtGui.QColor]) -> None:
        """
        Changes the colours names have for their influence.

        Args:
            colours: The colours, spread evenly from no influence to the most.

        """
        self._heat_colours = list(colours)
        self._names_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def set_heat_opacity(self, opacity: float) -> None:
        """
        Changes how much of the colour for its influence a name has.

        Args:
            opacity: From 0 for the usual colour to 1 for only that of the influence.

        """
        self._heat_opacity = opacity
        self._names_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def _names_changed(self) -> None:
        """
        Has every name drawn again.

        """
        if self._rows:
            self.dataChanged.emit(
                self.index(0, BONE_COLUMN),
                self.index(len(self._rows) - 1, BONE_COLUMN),
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _name_colour(self, row: BoneRow) -> QtGui.QColor:
        """
        Gives the colour of a name. A bone with no influence is always dim, so that it
        is not taken for one with a little.

        Args:
            row: The row of the bone.

        Returns:
            The colour.

        """
        if not row.count:
            return theme.TEXT_DIM
        if not self._heat_colours or self._heat_opacity <= 0.0:
            return self._colour
        return theme.mixed(
            colour=self._heat_colours[round(row.influence * (len(self._heat_colours) - 1))],
            background=self._colour,
            amount=self._heat_opacity,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def rowCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:  # noqa: N802
        """
        Gives the number of rows.

        Args:
            parent: The index above, as this is also asked for each row.

        Returns:
            The number of rows, which have none below them.

        """
        return 0 if parent.isValid() else len(self._rows)

    # ------------------------------------------------------------------------------------------------------------------
    def columnCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:  # noqa: N802
        """
        Gives the number of columns.

        Args:
            parent: The index above.

        Returns:
            The number of columns.

        """
        return 0 if parent.isValid() else COUNT_COLUMN + 1

    # ------------------------------------------------------------------------------------------------------------------
    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.DisplayRole,
    ) -> Any:
        """
        Gives the title of a column.

        Args:
            section: The column.
            orientation: Only the horizontal header has titles.
            role: What is asked for.

        Returns:
            The title, or None.

        """
        if orientation != QtCore.Qt.Horizontal:
            return None
        if role == QtCore.Qt.DisplayRole:
            return ("", "Bone", "Verts")[section]
        if role == QtCore.Qt.TextAlignmentRole:
            return self._alignment(column=section)
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def data(self, index: QtCore.QModelIndex, role: int = QtCore.Qt.DisplayRole) -> Any:
        """
        Gives what to show in a cell.

        Args:
            index: The cell.
            role: What is asked for.

        Returns:
            The value, or None.

        """
        row = self._rows[index.row()]
        column = index.column()

        if role == QtCore.Qt.DisplayRole:
            return ("", row.name, f"{row.count:,}")[column]

        if role == QtCore.Qt.TextAlignmentRole:
            return self._alignment(column=column)

        if role == QtCore.Qt.ForegroundRole and column == BONE_COLUMN:
            return self._name_colour(row=row)

        if role == QtCore.Qt.ForegroundRole:
            return self._colour if row.count else theme.TEXT_DIM

        if role == QtCore.Qt.DecorationRole and column == BONE_COLUMN:
            return self._dot if row.count else self._no_dot

        if column == LOCK_COLUMN:
            if role == QtCore.Qt.CheckStateRole:
                return row.lock
            if role == QtCore.Qt.ToolTipRole:
                return {
                    QtCore.Qt.Checked: "Locked. Click to unlock it on every skin.",
                    QtCore.Qt.PartiallyChecked: "Locked on some skins. Click to lock it on every skin.",
                    QtCore.Qt.Unchecked: "Click to lock it on every skin.",
                }[row.lock]
        return None

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _alignment(column: int) -> QtCore.Qt.Alignment:
        """
        Gives which side a column is on.

        Args:
            column: The column.

        Returns:
            Right for the numbers, and left for the rest.

        """
        side = QtCore.Qt.AlignRight if column == COUNT_COLUMN else QtCore.Qt.AlignLeft
        return side | QtCore.Qt.AlignVCenter

    # ------------------------------------------------------------------------------------------------------------------
    def _create_dot(self, colour: QtGui.QColor) -> QtGui.QPixmap:
        """
        Draws a dot.

        Args:
            colour: Its colour.

        Returns:
            The pixmap.

        """
        ratio = QtWidgets.QApplication.instance().devicePixelRatio()
        pixmap = QtGui.QPixmap(QtCore.QSize(self.DOT_SIZE, self.DOT_SIZE) * ratio)
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QtCore.Qt.transparent)

        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(colour)
        painter.drawEllipse(QtCore.QRectF(1, 1, self.DOT_SIZE - 2, self.DOT_SIZE - 2))
        painter.end()
        return pixmap


# ----------------------------------------------------------------------------------------------------------------------
class BoneListPanel(skinned_alive.Panel):
    """
    Lists the bones. Clicking one selects it, and clicking its lock locks it on
    every skin in the scene.
    """

    identifier = "bone_list"
    label = "Bone List"
    icon = resources.icon("bone")
    menu_path = "Window/Panels/Bone List"
    expose_to_domains = ["skinning"]
    required_libraries = ["skinning"]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application, parent=None):
        """
        Builds the list for the scene of the application.

        Args:
            application: The App whose scene to show.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )
        # -- Every bone with its count and lock, in the order of the hierarchy,
        # -- before sorting and hiding
        self._all_rows: list[BoneRow] = []

        # -- True while the selection of the scene is being shown
        self._showing_selection = False

        self._colour = theme.domain_colour(self.expose_to_domains)
        self._search_field = library.SearchField(
            placeholder="Search bones",
            colour=self._colour,
        )
        self._search_field.search_changed.connect(self._show_rows)

        # -- What the pointer says about a button is the choice it is on
        self._case_labels = {
            "Search ignores upper and lower case": False,
            "Search is case sensitive": True,
        }
        self._case_button = self._create_choice_button(
            icons={
                label: resources.icon("case_sensitive")
                for label in self._case_labels
            },
        )
        self._sort_labels = {
            "Sorted by hierarchy": SORT_BY_HIERARCHY,
            "Sorted by name": SORT_BY_NAME,
            "Sorted by influence": SORT_BY_INFLUENCE,
        }
        self._sort_button = self._create_choice_button(
            icons={
                label: resources.icon(f"sort_{sort}")
                for label, sort in self._sort_labels.items()
            },
        )
        self._zero_labels = {
            "Bones with no influence are shown": False,
            "Bones with no influence are hidden": True,
        }
        self._zero_button = self._create_choice_button(
            icons={
                label: resources.icon("zero")
                for label in self._zero_labels
            },
        )
        self._case_button.active_choice_changed.connect(self._show_rows)
        self._sort_button.active_choice_changed.connect(self._show_rows)
        self._zero_button.active_choice_changed.connect(self._show_rows)

        # -- Off to begin with, but in full once it is switched on
        self._heat_button = library.OpacityButton(
            label="Names coloured by influence",
            icon_path=resources.icon("flame"),
            colour=self._colour,
            parent=self,
        )
        self._heat_button.setFixedSize(34, 20)
        self._heat_button.set_on(False)
        self._heat_button.switched.connect(self._show_heat)
        self._heat_button.value_changed.connect(self._show_heat)

        buttons = library.BorderedContainer(
            spacing=2,
            margin=2,
        )
        buttons.add_widget(self._case_button, label="case")
        buttons.add_widget(self._sort_button, label="sort")
        buttons.add_widget(self._zero_button, label="zero")
        buttons.add_widget(self._heat_button, label="heat")

        top_row = QtWidgets.QHBoxLayout()
        top_row.setContentsMargins(6, 6, 6, 6)
        top_row.setSpacing(6)
        top_row.addWidget(self._search_field, 1)
        top_row.addWidget(buttons)

        self._model = BoneListModel(colour=self._colour, parent=self)
        self._model.set_heat_colours(colours=self._heat_colours())
        self.listen(
            signal=preferences.Preferences.changed,
            slot=self._on_preference_changed,
        )
        self._view = self._create_view()
        self._view.selectionModel().selectionChanged.connect(self._on_rows_selected)

        self._lock_delegate = ToggleColumnDelegate(
            view=self._view,
            column=LOCK_COLUMN,
            on_icon=resources.icon("lock"),
            off_icon=resources.icon("unlock"),
            colour=self._colour,
        )
        self._lock_delegate.toggled.connect(self._on_lock_toggled)

        # -- How many bones are not listed because they have no influence
        self._hidden_label = QtWidgets.QLabel(self)
        self._hidden_label.setAlignment(QtCore.Qt.AlignCenter)
        self._hidden_label.setContentsMargins(6, 4, 6, 4)
        self._hidden_label.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(top_row)
        layout.addWidget(self._view, 1)
        layout.addWidget(self._hidden_label)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        # -- Counting reads every weight in scope, so it is done less often
        self._count_timer = QtCore.QTimer(self)
        self._count_timer.setSingleShot(True)
        self._count_timer.setInterval(COUNT_INTERVAL)
        self._count_timer.timeout.connect(self._refresh)

        self._refresh()

    # -- State
    # ------------------------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        """
        Gives whether the search is case sensitive, how the list is sorted, what is
        hidden, and how names are coloured.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "case_sensitive": self._case_labels[self._case_button.active_choice()],
            "sort": self._sort_labels[self._sort_button.active_choice()],
            "hide_zero_influence": self._zero_labels[self._zero_button.active_choice()],
            "heat": self._heat_button.is_on(),
            "heat_opacity": self._heat_button.value(),
        }

    # ------------------------------------------------------------------------------------------------------------------
    def restore_state(self, state: dict) -> None:
        """
        Puts back what state gave. Anything missing or unknown is left as it is.

        Args:
            state: The dictionary given by state.

        """
        for button, labels, value in (
            (self._case_button, self._case_labels, state.get("case_sensitive")),
            (self._sort_button, self._sort_labels, state.get("sort")),
            (self._zero_button, self._zero_labels, state.get("hide_zero_influence")),
        ):
            for label, choice in labels.items():
                if choice == value:
                    button.set_active_choice(label)

        if isinstance(state.get("heat_opacity"), (int, float)):
            self._heat_button.set_value(state["heat_opacity"])
        if isinstance(state.get("heat"), bool):
            self._heat_button.set_on(state["heat"])

    # -- Widgets
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _create_choice_button(icons: dict[str, str]) -> library.ChoiceButton:
        """
        Makes one of the buttons next to the search.

        Args:
            icons: {choice: icon path}, where the choice is also its tool tip.

        Returns:
            The button, on the first choice.

        """
        button = library.ChoiceButton(
            choices=list(icons),
            choice_icons=icons,
            colour=theme.TEXT_DIM,
        )
        button.setFixedSize(20, 20)
        return button

    # ------------------------------------------------------------------------------------------------------------------
    def _create_view(self) -> QtWidgets.QTreeView:
        """
        Makes the list itself.

        Returns:
            The view, showing the model.

        """
        view = QtWidgets.QTreeView(self)
        view.setModel(self._model)
        view.setItemDelegate(RowDelegate(view))
        view.setRootIsDecorated(False)
        view.setUniformRowHeights(True)
        view.setAllColumnsShowFocus(True)
        view.setFrameShape(QtWidgets.QFrame.NoFrame)
        view.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        header = view.header()
        header.setStretchLastSection(False)
        header.setSectionsMovable(False)
        header.setMinimumSectionSize(24)
        header.setSectionResizeMode(LOCK_COLUMN, QtWidgets.QHeaderView.Fixed)
        header.setSectionResizeMode(BONE_COLUMN, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(COUNT_COLUMN, QtWidgets.QHeaderView.ResizeToContents)
        header.resizeSection(LOCK_COLUMN, 28)

        # -- Fit the numbers in view, as measuring every row is slow
        header.setResizeContentsPrecision(0)
        return view

    # -- The colours of the names
    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _heat_colours(cls) -> list[QtGui.QColor]:
        """
        Gives the colours of the heat ramp, with those too dark to read made lighter.

        Returns:
            The colours, from no influence to the most.

        """
        found = []
        ramp = skinned_alive.library("skinning").heat_colours(values=np.linspace(0.0, 1.0, HEAT_STEPS))
        for channels in ramp:
            colour = QtGui.QColor.fromRgbF(*channels.tolist())
            hue, saturation, lightness, _ = colour.getHslF()

            # -- Lighter in small steps, so that it keeps its hue
            while lightness < 1.0 and cls._luminance(colour=colour) < LEAST_LUMINANCE:
                lightness = min(1.0, lightness + 0.02)
                colour = QtGui.QColor.fromHslF(max(0.0, hue), saturation, lightness)
            found.append(colour)
        return found

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _luminance(colour: QtGui.QColor) -> float:
        """
        Gives how bright a colour looks.

        Args:
            colour: The colour.

        Returns:
            The luminance, from 0 for black to 1 for white.

        """
        channels = np.array([colour.redF(), colour.greenF(), colour.blueF()])
        linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
        return float(linear @ (0.2126, 0.7152, 0.0722))

    # ------------------------------------------------------------------------------------------------------------------
    def _show_heat(self, *args: Any) -> None:
        """
        Colours the names as the button says.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._model.set_heat_opacity(opacity=self._heat_button.value() if self._heat_button.is_on() else 0.0)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str, *args: Any) -> None:
        """
        Shows a change to one of the colours of the heat ramp.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.

        """
        if skinned_alive.library("skinning").is_heat_ramp_preference(preference_id=preference_id):
            self._model.set_heat_colours(colours=self._heat_colours())

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Reads the bones, counts and locks of the scene, and shows them.

        """
        self._refresh_timer.stop()
        self._count_timer.stop()

        scene = self.application().scene()
        skinning = skinned_alive.library("skinning")
        found = skinning.skins_in_selection(
            selection=scene.selection(),
            everything_when_empty=True,
        )
        skins = [
            skin
            for skin, _ in found
        ]
        influences = skinning.influences(found=found)
        totals = [
            total
            for _, total in influences.values()
        ]
        most = max(totals, default=0.0) or 1.0
        bones = self._bones_in_order(items=scene.root_items())

        self._all_rows = [
            BoneRow(
                bone=weakref.ref(bone),
                name=bone.name(),
                count=influences.get(bone, (0, 0.0))[0],
                influence=influences.get(bone, (0, 0.0))[1] / most,
                lock=self._lock_state(bone=bone, skins=skins),
            )
            for bone in bones
        ]
        self.set_subtitle(f"{len(skins)} skin{'' if len(skins) == 1 else 's'}" if skins else "no skins")
        self._show_rows()
        self._follow_scene(scene=scene, bones=bones)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _bones_in_order(items: Sequence[skinned_alive.Item]) -> list[skinned_alive.Item]:
        """
        Finds the bones among some items and everything below them, each one
        followed by those below it.

        Args:
            items: The items to start from.

        Returns:
            The bones.

        """
        # -- Not recursive, as a chain of bones can be a very long one
        bones = []
        waiting = list(reversed(items))
        while waiting:
            item = waiting.pop()
            if item.has_trait("bone"):
                bones.append(item)
            if item.has_trait("hierarchical"):
                waiting.extend(reversed(item.trait("hierarchical").children()))
        return bones

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _lock_state(bone: skinned_alive.Item, skins: list[Any]) -> QtCore.Qt.CheckState:
        """
        Says on how many of the skins a bone is locked.

        Args:
            bone: The bone.
            skins: The skin traits in scope.

        Returns:
            Checked for all of them, unchecked for none, or partially checked.

        """
        locked = sum(
            skin.is_bone_locked(bone)
            for skin in skins
        )
        if not locked:
            return QtCore.Qt.Unchecked
        return QtCore.Qt.Checked if locked == len(skins) else QtCore.Qt.PartiallyChecked

    # ------------------------------------------------------------------------------------------------------------------
    def _show_rows(self, *args: Any) -> None:
        """
        Shows the bones with every word of the search in their name, in any order,
        sorted as chosen.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        is_case_sensitive = self._case_labels[self._case_button.active_choice()]
        self._case_button.set_colour(self._colour if is_case_sensitive else theme.TEXT_DIM)
        as_compared = str if is_case_sensitive else str.casefold
        words = as_compared(self._search_field.search()).split()
        rows = [
            row
            for row in self._all_rows
            if all(
                word in as_compared(row.name)
                for word in words
            )
        ]

        hides_zero = self._zero_labels[self._zero_button.active_choice()]
        self._zero_button.set_colour(self._colour if hides_zero else theme.TEXT_DIM)
        hidden_count = 0
        if hides_zero:
            matching_count = len(rows)
            rows = [
                row
                for row in rows
                if row.count
            ]
            hidden_count = matching_count - len(rows)
        noun = "bone" if hidden_count == 1 else "bones"
        self._hidden_label.setText(f"{hidden_count} {noun} with no influence hidden")
        self._hidden_label.setVisible(hidden_count > 0)

        # -- Those which are equal stay in the order of the hierarchy
        sort = self._sort_labels[self._sort_button.active_choice()]
        if sort == SORT_BY_NAME:
            rows.sort(key=lambda row: row.name.casefold())
        elif sort == SORT_BY_INFLUENCE:
            rows.sort(key=lambda row: -row.count)

        # -- A model which starts again deselects everything and goes to the top
        scroll_bar = self._view.verticalScrollBar()
        position = scroll_bar.value()
        self._showing_selection = True
        try:
            starts_again = self._model.set_rows(rows=rows)
        finally:
            self._showing_selection = False
        self._show_selection()
        if starts_again:
            self._view.doItemsLayout()
            scroll_bar.setValue(position)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_selection(self) -> None:
        """
        Selects the rows of the bones selected in the scene.

        """
        selected = set(self.application().scene().selection().items("bones"))
        wanted = {
            index
            for index, row in enumerate(self._model.rows())
            if row.bone() in selected
        }
        selection_model = self._view.selectionModel()
        marked = {
            index.row()
            for index in selection_model.selectedRows()
        }
        if wanted == marked:
            return

        rows = QtCore.QItemSelection()
        for index in wanted:
            rows.select(
                self._model.index(index, 0),
                self._model.index(index, COUNT_COLUMN),
            )
        self._showing_selection = True
        try:
            selection_model.select(rows, QtCore.QItemSelectionModel.ClearAndSelect)
        finally:
            self._showing_selection = False

    # -- What the scene says
    # ------------------------------------------------------------------------------------------------------------------
    def _follow_scene(self, scene: skinned_alive.Scene, bones: list[skinned_alive.Item]) -> None:
        """
        Listens to everything which changes what is shown.

        Args:
            scene: The scene.
            bones: The bones in it.

        """
        self.follow(
            signals=[scene.item_added, scene.item_removed],
            slot=self._on_item_changed,
        )
        self.follow(
            signals=[scene.selection().changed],
            slot=self._on_selection_changed,
        )

        # -- Moving something above a bone can change the order as well
        items = set(bones)
        for bone in bones:
            parent = bone.trait("hierarchical").parent()
            while parent is not None and parent not in items:
                items.add(parent)
                parent = parent.trait("hierarchical").parent()

        signals = [self.application().scene_changed]
        for item in items:
            signals += [
                item.trait(constants.DEFAULT_TRAIT).name_changed,
                item.trait("hierarchical").parent_changed,
            ]

        skins = scene.all_with_trait("skin")
        for skin in skins:
            signals += [
                skin.trait("skin").locks_changed,
                skin.trait("deformer").changed,
            ]
        self.follow(
            signals=signals,
            slot=self._on_changed,
        )
        self.follow(
            signals=[
                skin.trait("skin").changed
                for skin in skins
            ],
            slot=self._on_weights_changed,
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
    def _on_weights_changed(self, *args: Any) -> None:
        """
        Counts again soon. While weights keep changing this happens every so
        often, rather than only once they stop.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        if not self._count_timer.isActive():
            self._count_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_item_changed(self, item: skinned_alive.Item) -> None:
        """
        Refreshes when a bone or a skin joins or leaves the scene. Any other
        item is passed over, as there can be thousands.

        Args:
            item: The item.

        """
        if item.has_trait("bone") or item.has_trait("skin"):
            self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_selection_changed(self, type_identifier: str) -> None:
        """
        Counts again when other vertices are selected, and shows which bones
        are selected.

        Args:
            type_identifier: The type of the selection which changed.

        """
        if type_identifier == "vertices":
            self._refresh_timer.start()
        elif type_identifier == "bones":
            self._show_selection()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_rows_selected(self, *args: Any) -> None:
        """
        Selects the bones of the selected rows in the scene.

        Args:
            *args: What Qt says changed, which is not used.

        """
        if self._showing_selection:
            return

        # -- The row clicked goes last, as the last of a selection is the one
        # -- used where only one can be
        current = self._view.currentIndex().row()
        rows = self._model.rows()
        selected = sorted(
            (
                index.row()
                for index in self._view.selectionModel().selectedRows()
            ),
            key=lambda row: (row == current, row),
        )
        bones = [
            rows[row].bone()
            for row in selected
        ]
        self.application().scene().selection().select(
            type_identifier="bones",
            entries=[
                bone
                for bone in bones
                if bone is not None
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_lock_toggled(self, index: QtCore.QModelIndex, locked: bool) -> None:
        """
        Locks or unlocks a bone on every skin in the scene, not only those the
        counts are of.

        Args:
            index: Where it is in the list.
            locked: True to lock it.

        """
        bone = self._model.rows()[index.row()].bone()
        if bone is None:
            return

        with skinned_alive.undo_chunk("Lock bone" if locked else "Unlock bone"):
            for item in self.application().scene().all_with_trait("skin"):
                item.trait("skin").set_bone_locked(
                    bone=bone,
                    locked=locked,
                )
        self._refresh()
