"""
The Explorer panel, which shows every item in the scene as a tree.

What an item offers in its right-click menu, what it is called and whether it is
shown all come from its traits, so nothing here knows what kinds of item there
are.
"""
import itertools
import json
import weakref
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.extensions.traits.base import trait_factory
from skinned_alive.ui.widgets import item_menu, library
from skinned_alive.ui.widgets.supporting import pixmaps, theme
from skinned_alive.ui.widgets.supporting.row_delegate import RowDelegate
from skinned_alive.ui.widgets.supporting.toggle_column_delegate import ToggleColumnDelegate

# -- The columns
NAME_COLUMN = 0
EYE_COLUMN = 1

# -- What is dragged: the guids of the items, as JSON
MIME_TYPE = "application/x-skinned-alive-items"

ICON_SIZE = QtCore.QSize(14, 14)

# -- How strongly the icon and the name of an item are drawn, from 0 to 1
ICON_OPACITY = 0.5
TEXT_OPACITY = 0.65

# -- How strongly the colour of a selected row is drawn over its background
SELECTION_OPACITY = 0.25

# -- How strongly the outline of the current row is drawn
FOCUS_OPACITY = 0.25


# ----------------------------------------------------------------------------------------------------------------------
def colour_with_opacity(colour: QtGui.QColor, opacity: float) -> QtGui.QColor:
    """
    Gives a see-through copy of a colour.

    Args:
        colour: The colour, which is not changed.
        opacity: From 0, which can not be seen, to 1.

    Returns:
        The copy.

    """
    faded = QtGui.QColor(colour)
    faded.setAlphaF(opacity)
    return faded


# ----------------------------------------------------------------------------------------------------------------------
class RowContent(NamedTuple):
    """
    What is shown for one item.
    """

    # -- Empty for an item which has not been given one
    name: str

    # -- What sort of item it is, shown when it has no name
    kind: str
    icon: str | None

    # -- None for an item which is never drawn, as there is nothing to hide
    visible: bool | None

    # -- The identifiers of its traits, which it can be found by
    traits: tuple[str, ...]


# ----------------------------------------------------------------------------------------------------------------------
class Node:
    """
    The place of an item in the tree.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, key: int, item: skinned_alive.Item | None = None, content: RowContent | None = None):
        """
        Creates a node which is not in the tree yet.

        Args:
            key: The number the model finds it by.
            item: The item, which is held weakly, or None for the node above
                every row.
            content: What to show for it.

        """
        self.key = key
        self.content = content
        self.parent: Node | None = None
        self.children: list[Node] = []
        self._item_reference = weakref.ref(item) if item is not None else None

        # -- What the model finds it by, which must still be known once the item
        # -- is gone
        self.item_id = id(item)

    # ------------------------------------------------------------------------------------------------------------------
    def item(self) -> skinned_alive.Item | None:
        """
        Gives the item.

        Returns:
            The item, or None if it no longer exists.

        """
        return self._item_reference() if self._item_reference else None


# ----------------------------------------------------------------------------------------------------------------------
class ExplorerModel(QtCore.QAbstractItemModel):
    """
    The items of a scene as a tree.

    show_scene brings it up to date by adding, moving and removing only the rows
    which differ, so a view keeps what is open and selected.
    """

    # -- Emitted with why, when an item could not be given a name
    rename_refused = QtCore.Signal(str)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtCore.QObject | None = None):
        """
        Creates an empty model.

        Args:
            parent: The parent object.

        """
        super().__init__(parent)
        self._scene_reference: weakref.ref | None = None

        # -- An index holds the key of its node and not the node, so one which is
        # -- out of date finds nothing rather than something which was deleted
        self._keys = itertools.count(1)
        self._root = Node(key=0)
        self._nodes: dict[int, Node] = {0: self._root}
        self._nodes_by_item: dict[int, Node] = {}
        self._pixmaps: dict[tuple, QtGui.QPixmap] = {}

    # -- Finding things
    # ------------------------------------------------------------------------------------------------------------------
    def node(self, index: QtCore.QModelIndex) -> Node | None:
        """
        Gives the node of an index.

        Args:
            index: The index. One which is not valid is above every row.

        Returns:
            The node, or None if it has left the tree.

        """
        return self._nodes.get(index.internalId()) if index.isValid() else self._root

    # ------------------------------------------------------------------------------------------------------------------
    def item(self, index: QtCore.QModelIndex) -> skinned_alive.Item | None:
        """
        Gives the item shown by a row.

        Args:
            index: Any index in the row.

        Returns:
            The item, or None if there is none.

        """
        node = self.node(index=index)
        return node.item() if node else None

    # ------------------------------------------------------------------------------------------------------------------
    def index_of(self, item: skinned_alive.Item) -> QtCore.QModelIndex:
        """
        Finds the row of an item.

        Args:
            item: The item.

        Returns:
            The index of its name, which is not valid if it has no row.

        """
        node = self._node_of(item=item)
        return self._node_index(node=node) if node else QtCore.QModelIndex()

    # ------------------------------------------------------------------------------------------------------------------
    def _node_of(self, item: skinned_alive.Item) -> Node | None:
        """
        Finds the node of an item.

        Args:
            item: The item.

        Returns:
            The node, or None.

        """
        # -- Another item can be given the id of one which no longer exists
        node = self._nodes_by_item.get(id(item))
        return node if node is not None and node.item() is item else None

    # ------------------------------------------------------------------------------------------------------------------
    def _node_index(self, node: Node, column: int = NAME_COLUMN) -> QtCore.QModelIndex:
        """
        Gives the index of a node.

        Args:
            node: The node.
            column: The column.

        Returns:
            The index, which is not valid for the node above every row.

        """
        if node.parent is None:
            return QtCore.QModelIndex()
        return self.createIndex(node.parent.children.index(node), column, node.key)

    # -- Bringing it up to date
    # ------------------------------------------------------------------------------------------------------------------
    def show_scene(self, scene: skinned_alive.Scene) -> bool:
        """
        Shows the items of a scene as they are now.

        Args:
            scene: The scene.

        Returns:
            True if any row was added, moved or removed.

        """
        # -- Nothing carries over from one scene to another
        if self._scene_reference is None or self._scene_reference() is not scene:
            self.beginResetModel()
            self._scene_reference = weakref.ref(scene)
            self._root.children = []
            self._nodes = {0: self._root}
            self._nodes_by_item = {}
            self.endResetModel()

        items = scene.all_items()
        in_scene = set(items)
        roots = [
            item
            for item in items
            if not self._has_parent(item=item, in_scene=in_scene)
        ]

        # -- Most of what goes is a whole branch. Taking those away first saves
        # -- moving everything after them.
        changed = self._remove_branches(in_scene=in_scene)

        # -- From the top down, so everything above a row is in place before the
        # -- row is moved. Whatever is left over ends up last.
        placed = set()
        waiting = [(self._root, roots)]
        while waiting:
            parent, wanted = waiting.pop()
            changed |= self._place(parent=parent, items=wanted)
            for item, node in zip(wanted, list(parent.children)):
                placed.add(node.key)
                if item.has_trait("hierarchical"):
                    children = [
                        child
                        for child in item.trait("hierarchical").children()
                        if child in in_scene
                    ]
                    if children:
                        waiting.append((node, children))

        # -- What is left has nothing below it which is still wanted
        waiting = [self._root]
        while waiting:
            parent = waiting.pop()
            kept_count = sum(
                node.key in placed
                for node in parent.children
            )
            if kept_count < len(parent.children):
                self._remove(
                    parent=parent,
                    first=kept_count,
                    last=len(parent.children) - 1,
                )
                changed = True
            waiting.extend(parent.children)
        return changed

    # ------------------------------------------------------------------------------------------------------------------
    def _remove_branches(self, in_scene: set[skinned_alive.Item]) -> bool:
        """
        Removes the rows of items which have left the scene, along with those of
        everything below them. A row stays for now if anything below it is still
        in the scene.

        Args:
            in_scene: Every item in the scene.

        Returns:
            True if any row was removed.

        """
        # -- Everything which is still wanted, and what is above it
        kept = {self._root.key}
        for node in self._nodes.values():
            if node.item() in in_scene:
                while node is not None and node.key not in kept:
                    kept.add(node.key)
                    node = node.parent

        changed = False
        waiting = [self._root]
        while waiting:
            parent = waiting.pop()
            for row in reversed(range(len(parent.children))):
                if parent.children[row].key not in kept:
                    self._remove(parent=parent, first=row, last=row)
                    changed = True
            waiting.extend(parent.children)
        return changed

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _has_parent(item: skinned_alive.Item, in_scene: set[skinned_alive.Item]) -> bool:
        """
        Says whether an item goes below another. One whose parent has left the
        scene does not, so it can still be reached.

        Args:
            item: The item.
            in_scene: Every item in the scene.

        Returns:
            True if it does.

        """
        return item.has_trait("hierarchical") and item.trait("hierarchical").parent() in in_scene

    # ------------------------------------------------------------------------------------------------------------------
    def _place(self, parent: Node, items: Sequence[skinned_alive.Item]) -> bool:
        """
        Makes items the first children of a node, in order. Those which are
        somewhere else are moved, and new ones are added.

        Args:
            parent: The node.
            items: The items.

        Returns:
            True if anything was moved or added.

        """
        changed = False
        row = 0
        wanted = set(items)
        while row < len(items):
            node = self._node_of(item=items[row])

            # -- New items next to each other are added together
            if node is None:
                end = row + 1
                while end < len(items) and self._node_of(item=items[end]) is None:
                    end += 1
                self._insert(parent=parent, row=row, items=items[row:end])
                changed = True
                row = end
                continue

            # -- One which belongs somewhere else goes last until its own turn
            # -- comes, rather than moving everything after it
            while node.parent is parent and parent.children[row].item() not in wanted:
                self._move(node=parent.children[row], parent=parent, row=len(parent.children))
                changed = True

            if row >= len(parent.children) or parent.children[row] is not node:
                self._move(node=node, parent=parent, row=row)
                changed = True

            content = self._content_of(item=items[row])
            if content != node.content:
                node.content = content
                self.dataChanged.emit(
                    self._node_index(node=node),
                    self._node_index(node=node, column=EYE_COLUMN),
                )
            row += 1
        return changed

    # ------------------------------------------------------------------------------------------------------------------
    def _insert(self, parent: Node, row: int, items: Sequence[skinned_alive.Item]) -> None:
        """
        Adds rows.

        Args:
            parent: The node to add them to.
            row: Where the first goes.
            items: The items, which have no rows yet.

        """
        nodes = [
            Node(
                key=next(self._keys),
                item=item,
                content=self._content_of(item=item),
            )
            for item in items
        ]
        self.beginInsertRows(self._node_index(node=parent), row, row + len(nodes) - 1)
        for node in nodes:
            node.parent = parent
            self._nodes[node.key] = node
            self._nodes_by_item[node.item_id] = node
        parent.children[row:row] = nodes
        self.endInsertRows()

    # ------------------------------------------------------------------------------------------------------------------
    def _move(self, node: Node, parent: Node, row: int) -> None:
        """
        Moves a row and everything below it.

        Args:
            node: The node to move.
            parent: The node to put it under.
            row: The row it goes before, counted while it is still where it was.

        """
        old_parent = node.parent
        old_row = old_parent.children.index(node)
        self.beginMoveRows(
            self._node_index(node=old_parent),
            old_row,
            old_row,
            self._node_index(node=parent),
            row,
        )
        del old_parent.children[old_row]
        if parent is old_parent and row > old_row:
            row -= 1
        parent.children.insert(row, node)
        node.parent = parent
        self.endMoveRows()

    # ------------------------------------------------------------------------------------------------------------------
    def _remove(self, parent: Node, first: int, last: int) -> None:
        """
        Removes rows and everything below them.

        Args:
            parent: The node they are under.
            first: The first row.
            last: The last row.

        """
        self.beginRemoveRows(self._node_index(node=parent), first, last)
        waiting = parent.children[first:last + 1]
        del parent.children[first:last + 1]
        while waiting:
            node = waiting.pop()
            waiting.extend(node.children)
            del self._nodes[node.key]

            # -- Its item may be gone, and another item have the same id
            if self._nodes_by_item.get(node.item_id) is node:
                del self._nodes_by_item[node.item_id]
        self.endRemoveRows()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _content_of(item: skinned_alive.Item) -> RowContent:
        """
        Reads what to show for an item.

        Args:
            item: The item.

        Returns:
            What to show.

        """
        default = item.trait(constants.DEFAULT_TRAIT)

        # -- The trait which says most about what it is, as those it needs were
        # -- bound before it
        main_trait = next(
            (
                trait
                for trait in reversed(item.traits())
                if trait.icon
            ),
            None,
        )
        kind = main_trait.identifier if main_trait else item.assigned_traits()[-1]
        return RowContent(
            name=default.name(),
            kind=kind.replace("_", " "),
            icon=main_trait.icon if main_trait else None,
            visible=None if default.is_never_drawn() else default.visibility(),
            traits=tuple(item.assigned_traits()),
        )

    # -- What Qt asks for
    # ------------------------------------------------------------------------------------------------------------------
    def index(  # noqa: N802
        self,
        row: int,
        column: int,
        parent: QtCore.QModelIndex = QtCore.QModelIndex(),
    ) -> QtCore.QModelIndex:
        """
        Gives the index of a cell.

        Args:
            row: The row below the parent.
            column: The column.
            parent: The index above.

        Returns:
            The index, which is not valid if there is no such cell.

        """
        node = self.node(index=parent)
        if node is None or not 0 <= row < len(node.children) or not 0 <= column <= EYE_COLUMN:
            return QtCore.QModelIndex()
        return self.createIndex(row, column, node.children[row].key)

    # ------------------------------------------------------------------------------------------------------------------
    def parent(self, index: QtCore.QModelIndex) -> QtCore.QModelIndex:
        """
        Gives the index above another.

        Args:
            index: The index.

        Returns:
            The index above, which is not valid for a row at the top.

        """
        node = self.node(index=index)
        if node is None or node.parent is None:
            return QtCore.QModelIndex()
        return self._node_index(node=node.parent)

    # ------------------------------------------------------------------------------------------------------------------
    def rowCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:  # noqa: N802
        """
        Gives the number of rows below an index.

        Args:
            parent: The index above.

        Returns:
            The number of rows.

        """
        node = self.node(index=parent)
        return len(node.children) if node and parent.column() <= NAME_COLUMN else 0

    # ------------------------------------------------------------------------------------------------------------------
    def columnCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:  # noqa: N802
        """
        Gives the number of columns.

        Args:
            parent: The index above.

        Returns:
            The number of columns.

        """
        return EYE_COLUMN + 1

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
        node = self.node(index=index)
        if node is None or node.content is None:
            return None
        content = node.content

        if index.column() == EYE_COLUMN:
            if content.visible is None:
                return None
            if role == QtCore.Qt.CheckStateRole:
                return QtCore.Qt.Checked if content.visible else QtCore.Qt.Unchecked
            if role == QtCore.Qt.ToolTipRole:
                return "Shown. Click to hide it." if content.visible else "Hidden. Click to show it."
            return None

        if role == QtCore.Qt.DisplayRole:
            return content.name or content.kind
        if role == QtCore.Qt.EditRole:
            return content.name
        if role == QtCore.Qt.ForegroundRole:
            return colour_with_opacity(
                colour=theme.TEXT if content.name and content.visible is not False else theme.TEXT_DIM,
                opacity=TEXT_OPACITY,
            )
        if role == QtCore.Qt.DecorationRole:
            return self._pixmap(path=content.icon)
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def setData(  # noqa: N802
        self,
        index: QtCore.QModelIndex,
        value: Any,
        role: int = QtCore.Qt.EditRole,
    ) -> bool:
        """
        Renames an item.

        Args:
            index: The cell which was edited.
            value: The new name.
            role: Only the name can be edited.

        Returns:
            True if the item now has the name.

        """
        # -- Qt clears what was dragged with None once it has been dropped
        item = self.item(index=index)
        if role != QtCore.Qt.EditRole or index.column() != NAME_COLUMN or item is None or value is None:
            return False

        name = value.strip()
        if not item.trait(constants.DEFAULT_TRAIT).set_name(name=name):
            self.rename_refused.emit(f"There is already an item called {name}.")
            return False
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def flags(self, index: QtCore.QModelIndex) -> QtCore.Qt.ItemFlags:
        """
        Says what can be done with a cell.

        Args:
            index: The cell. One which is not valid is the space below the rows.

        Returns:
            The flags.

        """
        if not index.isValid():
            return QtCore.Qt.ItemIsDropEnabled

        flags = QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable
        if index.column() == NAME_COLUMN:
            flags |= QtCore.Qt.ItemIsEditable

        # -- An item with no hierarchy can not go under another, nor have any
        # -- under it, and either can be locked
        item = self.item(index=index)
        if item is not None and item.has_trait("hierarchical"):
            hierarchical = item.trait("hierarchical")
            if not hierarchical.is_parent_locked():
                flags |= QtCore.Qt.ItemIsDragEnabled
            if not hierarchical.are_children_locked():
                flags |= QtCore.Qt.ItemIsDropEnabled
        return flags

    # -- Dragging
    # ------------------------------------------------------------------------------------------------------------------
    def supportedDropActions(self) -> QtCore.Qt.DropActions:  # noqa: N802
        """
        Says that what is dragged is moved.

        Returns:
            The actions.

        """
        return QtCore.Qt.MoveAction

    # ------------------------------------------------------------------------------------------------------------------
    def mimeTypes(self) -> list[str]:  # noqa: N802
        """
        Says what can be dropped.

        Returns:
            The types.

        """
        return [MIME_TYPE]

    # ------------------------------------------------------------------------------------------------------------------
    def mimeData(self, indexes: Sequence[QtCore.QModelIndex]) -> QtCore.QMimeData:  # noqa: N802
        """
        Gives what is dragged.

        Args:
            indexes: The cells which are dragged.

        Returns:
            The guids of their items.

        """
        guids = [
            self.item(index=index).guid()
            for index in indexes
            if index.column() == NAME_COLUMN and self.item(index=index) is not None
        ]
        mime_data = QtCore.QMimeData()
        mime_data.setData(MIME_TYPE, QtCore.QByteArray(json.dumps(guids).encode("utf-8")))
        return mime_data

    # ------------------------------------------------------------------------------------------------------------------
    def canDropMimeData(  # noqa: N802
        self,
        data: QtCore.QMimeData,
        action: QtCore.Qt.DropAction,
        row: int,
        column: int,
        parent: QtCore.QModelIndex,
    ) -> bool:
        """
        Says whether what is dragged can go under an item.

        Args:
            data: What is dragged.
            action: Not used, as it is always moved.
            row: Not used, as things are dropped on rows and not between them.
            column: Not used.
            parent: The row it is over, or an index which is not valid when it is
                over the space below them.

        Returns:
            True if every item can.

        """
        items = self._dragged_items(data=data)
        new_parent = self.item(index=parent)
        return bool(items) and all(
            item.trait("hierarchical").can_have_parent(new_parent)
            for item in items
        )

    # ------------------------------------------------------------------------------------------------------------------
    def dropMimeData(  # noqa: N802
        self,
        data: QtCore.QMimeData,
        action: QtCore.Qt.DropAction,
        row: int,
        column: int,
        parent: QtCore.QModelIndex,
    ) -> bool:
        """
        Puts what was dragged under an item, as one undo step.

        Args:
            data: What was dragged.
            action: As for canDropMimeData.
            row: As for canDropMimeData.
            column: As for canDropMimeData.
            parent: The row it was dropped on, or an index which is not valid to
                leave it with no parent.

        Returns:
            True if it was moved.

        """
        if not self.canDropMimeData(data, action, row, column, parent):
            return False

        new_parent = self.item(index=parent)
        with skinned_alive.undo_chunk("Set parent"):
            for item in self._dragged_items(data=data):
                item.trait("hierarchical").set_parent(parent=new_parent)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _dragged_items(self, data: QtCore.QMimeData) -> list[skinned_alive.Item]:
        """
        Finds the items which are dragged. One below another which is dragged is
        left out, as it moves along with that.

        Args:
            data: What is dragged.

        Returns:
            The items, which is empty if it is something else, or is from another
            scene.

        """
        scene = self._scene_reference() if self._scene_reference else None
        if scene is None or not data.hasFormat(MIME_TYPE):
            return []

        items = [
            scene.find_item(guid=guid)
            for guid in json.loads(bytes(data.data(MIME_TYPE)).decode("utf-8"))
        ]
        items = [
            item
            for item in items
            if item is not None and item.has_trait("hierarchical")
        ]
        dragged = set(items)
        return [
            item
            for item in items
            if not self._is_below_any(item=item, others=dragged)
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _is_below_any(self, item: skinned_alive.Item, others: set[skinned_alive.Item]) -> bool:
        """
        Says whether an item is somewhere below any of some others.

        Args:
            item: The item.
            others: The others, which can include it.

        Returns:
            True if it is.

        """
        node = self._node_of(item=item)
        node = node.parent if node else None
        while node is not None:
            if node.item() in others:
                return True
            node = node.parent
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def _pixmap(self, path: str | None) -> QtGui.QPixmap | None:
        """
        Gives the icon of a row.

        Args:
            path: The path of the icon.

        Returns:
            The icon, faded, or None if there is no path.

        """
        if not path:
            return None

        ratio = QtWidgets.QApplication.instance().devicePixelRatio()
        if (path, ratio) not in self._pixmaps:
            self._pixmaps[path, ratio] = pixmaps.tinted_pixmap(
                path=path,
                size=ICON_SIZE,
                colour=colour_with_opacity(colour=theme.TEXT_DIM, opacity=ICON_OPACITY),
                device_pixel_ratio=ratio,
            )
        return self._pixmaps[path, ratio]


# ----------------------------------------------------------------------------------------------------------------------
class ExplorerFilter(QtCore.QSortFilterProxyModel):
    """
    Leaves out the rows which do not match a search. What is above one which does
    is kept but dimmed, so that it is always clear where something is.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, model: ExplorerModel, parent: QtCore.QObject | None = None):
        """
        Shows everything in a model.

        Args:
            model: The model.
            parent: The parent object.

        """
        super().__init__(parent)
        self._search = ""
        self._traits: frozenset[str] = frozenset()
        self.setRecursiveFilteringEnabled(True)
        self.setSourceModel(model)

    # ------------------------------------------------------------------------------------------------------------------
    def is_filtering(self) -> bool:
        """
        Says whether anything could be left out.

        Returns:
            True if there is a search or a trait to match.

        """
        return bool(self._search or self._traits)

    # ------------------------------------------------------------------------------------------------------------------
    def is_searching(self) -> bool:
        """
        Says whether names are being searched, whatever the traits.

        Returns:
            True if there is a search.

        """
        return bool(self._search)

    # ------------------------------------------------------------------------------------------------------------------
    def set_filter(self, search: str, traits: Iterable[str]) -> None:
        """
        Changes what is shown.

        Args:
            search: What names must contain, in either case.
            traits: The identifiers of traits, of which an item must have one.
                With none it can be anything.

        """
        self._search = search.casefold()
        self._traits = frozenset(traits)
        self.invalidateFilter()

    # ------------------------------------------------------------------------------------------------------------------
    def matches(self, node: Node) -> bool:
        """
        Says whether an item is one which was asked for.

        Args:
            node: The node of the item.

        Returns:
            True if it matches.

        """
        content = node.content
        if self._traits and self._traits.isdisjoint(content.traits):
            return False
        return self._search in (content.name or content.kind).casefold()

    # ------------------------------------------------------------------------------------------------------------------
    def filterAcceptsRow(self, source_row: int, source_parent: QtCore.QModelIndex) -> bool:  # noqa: N802
        """
        Says whether a row matches. Qt keeps those above it.

        Args:
            source_row: The row of the model.
            source_parent: The index above it.

        Returns:
            True if it matches.

        """
        node = self.sourceModel().node(index=source_parent)
        return self.matches(node=node.children[source_row])

    # ------------------------------------------------------------------------------------------------------------------
    def data(self, index: QtCore.QModelIndex, role: int = QtCore.Qt.DisplayRole) -> Any:
        """
        Gives what the model does, except that names which do not match are dim.

        Args:
            index: The cell.
            role: What is asked for.

        Returns:
            The value, or None.

        """
        if role == QtCore.Qt.ForegroundRole and self.is_filtering():
            node = self.sourceModel().node(index=self.mapToSource(index))
            if node is not None and not self.matches(node=node):
                return colour_with_opacity(colour=theme.TEXT_DISABLED, opacity=TEXT_OPACITY)
        return super().data(index, role)


# ----------------------------------------------------------------------------------------------------------------------
class ExplorerView(QtWidgets.QTreeView):
    """
    The tree itself. Clicking an arrow with shift held opens or closes everything
    below it as well.
    """

    delete_pressed = QtCore.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, model: QtCore.QAbstractItemModel, parent: QtWidgets.QWidget | None = None):
        """
        Shows a model.

        Args:
            model: The model.
            parent: The parent widget.

        """
        super().__init__(parent)
        self.setModel(model)
        self.setItemDelegate(RowDelegate(self))
        self.setHeaderHidden(True)
        self.setAlternatingRowColors(True)
        self.setUniformRowHeights(True)

        # -- Qt would draw this in solid white, so drawRow does it instead
        self.setAllColumnsShowFocus(False)
        self.setIndentation(14)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)

        # -- A double-click is to rename
        self.setExpandsOnDoubleClick(False)
        self.setEditTriggers(
            QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed,
        )

        # -- With this Qt only drops things on rows, and never between them
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDrop)
        self.setDefaultDropAction(QtCore.Qt.MoveAction)
        self.setDragDropOverwriteMode(True)

        header = self.header()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(24)
        header.setSectionResizeMode(NAME_COLUMN, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(EYE_COLUMN, QtWidgets.QHeaderView.Fixed)
        header.resizeSection(EYE_COLUMN, 28)

    # ------------------------------------------------------------------------------------------------------------------
    def drawRow(  # noqa: N802
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        """
        Draws a row, with a faint outline if it is the one the keyboard is on.

        Args:
            painter: The painter.
            option: Where and how to draw.
            index: The row.

        """
        super().drawRow(painter, option, index)
        if not self.hasFocus() or index != self.currentIndex().siblingAtColumn(NAME_COLUMN):
            return

        rect = QtCore.QRectF(option.rect)
        rect.setLeft(self.visualRect(index).left())
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(colour_with_opacity(colour=theme.TEXT_STRONG, opacity=FOCUS_OPACITY))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
        painter.restore()

    # ------------------------------------------------------------------------------------------------------------------
    def currentChanged(self, current: QtCore.QModelIndex, previous: QtCore.QModelIndex) -> None:  # noqa: N802
        """
        Draws the rows again when the keyboard moves to another, as Qt would only
        draw one cell of each.

        Args:
            current: The cell it is on now.
            previous: The cell it was on.

        """
        super().currentChanged(current, previous)
        self.viewport().update()

    # ------------------------------------------------------------------------------------------------------------------
    def set_selection_colour(self, colour: QtGui.QColor) -> None:
        """
        Sets the colour of selected rows, which is drawn faintly over them.

        Args:
            colour: The colour.

        """
        # -- The Windows style draws a bar beside a selected row in the accent
        palette = self.palette()
        palette.setColor(QtGui.QPalette.Accent, colour)
        self.setPalette(palette)

        # -- It ignores the alpha of the accent, so the row is styled here. The
        # -- alternate rows are lost unless their colours are given as well.
        red, green, blue, _ = colour.getRgb()
        self.setStyleSheet(f"""
            QTreeView {{
                show-decoration-selected: 0;
                background: {theme.FIELD.name()};
                alternate-background-color: {theme.PANEL.name()};
            }}
            QTreeView::item:selected {{
                background: rgba({red}, {green}, {blue}, {SELECTION_OPACITY});
                color: {theme.TEXT_STRONG.name()};
            }}
        """)

    # ------------------------------------------------------------------------------------------------------------------
    def select_rows(self, indexes: Sequence[QtCore.QModelIndex]) -> None:
        """
        Selects these rows and no others.

        Args:
            indexes: The index of the name in each row.

        """
        # -- Given both ends of each row, as Qt takes seconds to find them for a
        # -- thousand rows which are all below different ones
        rows = QtCore.QItemSelection()
        for index in indexes:
            rows.append(QtCore.QItemSelectionRange(index, index.siblingAtColumn(EYE_COLUMN)))
        self.selectionModel().select(rows, QtCore.QItemSelectionModel.ClearAndSelect)

    # ------------------------------------------------------------------------------------------------------------------
    def selectAll(self) -> None:  # noqa: N802
        """
        Selects every row which is not inside a closed one.

        """
        indexes = []
        index = self.model().index(0, NAME_COLUMN)
        while index.isValid():
            indexes.append(index)
            index = self.indexBelow(index)
        self.select_rows(indexes=indexes)

    # ------------------------------------------------------------------------------------------------------------------
    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        """
        Asks for what is selected to be deleted, on the delete key.

        Args:
            event: The key.

        """
        if event.key() == QtCore.Qt.Key_Delete:
            self.delete_pressed.emit()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Opens or closes a whole branch when its arrow is clicked with shift.

        Args:
            event: The click.

        """
        position = event.position().toPoint()
        index = self.indexAt(position)
        is_arrow = (
            index.isValid()
            and index.column() == NAME_COLUMN
            and position.x() < self.visualRect(index).left()
            and self.model().hasChildren(index)
        )
        if not is_arrow or event.button() != QtCore.Qt.LeftButton or not event.modifiers() & QtCore.Qt.ShiftModifier:
            super().mousePressEvent(event)
            return

        expanded = not self.isExpanded(index)
        waiting = [index]
        while waiting:
            index = waiting.pop()
            self.setExpanded(index, expanded)
            waiting.extend(
                self.model().index(row, NAME_COLUMN, index)
                for row in range(self.model().rowCount(index))
            )


# ----------------------------------------------------------------------------------------------------------------------
class ExplorerPanel(skinned_alive.Panel):
    """
    Shows the items of the scene. They can be selected, renamed, hidden, deleted
    and put under one another, and a right-click offers what their traits do.
    """

    identifier = "explorer"
    label = "Explorer"
    icon = resources.icon("sort_hierarchy")
    menu_path = "Window/Panels/Explorer"
    expose_to_domains = ["selection"]

    # -- The buttons which show only some items, as {label: trait identifier}.
    # -- Each has the icon of its trait.
    filters = {
        "Meshes": "mesh",
        "Bones": "bone",
        "Skins": "skin",
        "Textures": "texture",
    }

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application, parent=None):
        """
        Builds the tree for the scene of the application.

        Args:
            application: The App whose scene to show.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )
        self._colour = theme.domain_colour(self.expose_to_domains)

        # -- True while rows change for any reason but the user selecting them
        self._is_updating = False

        # -- What was opened, by the user or to show what is selected. Everything
        # -- else is closed.
        self._open_items: weakref.WeakSet = weakref.WeakSet()

        self._search_field = library.SearchField(
            placeholder="Search items",
            colour=self._colour,
        )
        self._search_field.search_changed.connect(self._on_filter_changed)
        self._filter_buttons: dict[str, library.ChoiceButton] = {}

        top_row = QtWidgets.QHBoxLayout()
        top_row.setContentsMargins(6, 6, 6, 6)
        top_row.setSpacing(6)
        top_row.addWidget(self._search_field, 1)
        top_row.addWidget(self._create_filter_buttons())

        self._model = ExplorerModel(parent=self)
        self._filter = ExplorerFilter(model=self._model, parent=self)
        self._view = ExplorerView(model=self._filter, parent=self)
        self._view.set_selection_colour(colour=self._colour)
        self._view.selectionModel().selectionChanged.connect(self._on_rows_selected)
        self._view.clicked.connect(self._on_rows_selected)
        self._view.expanded.connect(self._on_expanded)
        self._view.collapsed.connect(self._on_collapsed)
        self._view.delete_pressed.connect(self._on_delete)
        self._view.customContextMenuRequested.connect(self._on_menu_requested)

        self._eye_delegate = ToggleColumnDelegate(
            view=self._view,
            column=EYE_COLUMN,
            on_icon=resources.icon("eye"),
            off_icon=resources.icon("eye_off"),
            colour=theme.TEXT_DIM,
            on_shows_on_hover=True,
        )
        self._eye_delegate.toggled.connect(self._on_eye_toggled)

        # -- Why something was refused, until the next change
        self._message = QtWidgets.QLabel(self)
        self._message.setWordWrap(True)
        self._message.setContentsMargins(8, 4, 8, 4)
        self._message.setStyleSheet(f"color: {self._colour.name()};")
        self._message.hide()
        self._model.rename_refused.connect(self._on_rename_refused)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(top_row)
        layout.addWidget(self._view, 1)
        layout.addWidget(self._message)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        self._selection_timer = QtCore.QTimer(self)
        self._selection_timer.setSingleShot(True)
        self._selection_timer.setInterval(0)
        self._selection_timer.timeout.connect(self._show_selection)

        self._refresh()

    # -- State
    # ------------------------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        """
        Gives which of the buttons are on.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "filters": self._active_filters(),
        }

    # ------------------------------------------------------------------------------------------------------------------
    def restore_state(self, state: dict) -> None:
        """
        Puts back what state gave. A button there no longer is does not matter.

        Args:
            state: The dictionary given by state.

        """
        for trait_identifier in state.get("filters", []):
            if trait_identifier in self._filter_buttons:
                button = self._filter_buttons[trait_identifier]
                button.set_active_choice(button.choices()[1])

    # -- Widgets
    # ------------------------------------------------------------------------------------------------------------------
    def _create_filter_buttons(self) -> library.BorderedContainer:
        """
        Makes the buttons next to the search.

        Returns:
            The container they are in.

        """
        buttons = library.BorderedContainer(
            spacing=2,
            margin=2,
        )
        for label, trait_identifier in self.filters.items():
            trait_type = trait_factory().request(trait_identifier)
            if not trait_type:
                continue

            # -- What the pointer says about a button is the choice it is on
            choices = [f"Show only {label.lower()}", f"{label} are shown"]
            button = library.ChoiceButton(
                choices=choices,
                choice_icons=[trait_type.icon, trait_type.icon],
                colour=theme.TEXT_DIM,
            )
            button.setFixedSize(20, 20)
            button.active_choice_changed.connect(self._on_filter_changed)
            buttons.add_widget(button, label=trait_identifier)
            self._filter_buttons[trait_identifier] = button
        return buttons

    # ------------------------------------------------------------------------------------------------------------------
    def _active_filters(self) -> list[str]:
        """
        Gives which of the buttons are on.

        Returns:
            The identifiers of their traits.

        """
        return [
            trait_identifier
            for trait_identifier, button in self._filter_buttons.items()
            if button.active_choice() == button.choices()[1]
        ]

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Shows the items of the scene as they are now.

        """
        self._refresh_timer.stop()
        self._message.hide()
        scene = self.application().scene()

        self._is_updating = True
        try:
            if self._model.show_scene(scene=scene):
                self._restore_open_rows()
        finally:
            self._is_updating = False
        self._show_selection()

        self.follow(
            signals=[scene.selection().changed],
            slot=self._on_selection_changed,
        )
        signals = [self.application().scene_changed, scene.item_added, scene.item_removed]
        for item in scene.all_items():
            default = item.trait(constants.DEFAULT_TRAIT)
            signals += [default.name_changed, default.visibility_changed, item.traits_changed]
            if item.has_trait("hierarchical"):
                signals.append(item.trait("hierarchical").parent_changed)
        self.follow(
            signals=signals,
            slot=self._on_changed,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_filter_changed(self, *args: Any) -> None:
        """
        Shows only what matches the search and the buttons.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        active_filters = self._active_filters()
        for trait_identifier, button in self._filter_buttons.items():
            button.set_colour(self._colour if trait_identifier in active_filters else theme.TEXT_DIM)

        self._is_updating = True
        try:
            self._filter.set_filter(
                search=self._search_field.search(),
                traits=active_filters,
            )
            self._restore_open_rows()
        finally:
            self._is_updating = False
        self._show_selection()

        # -- What was selected while searching may be below something closed
        rows = self._selected_rows()
        if rows and not self._filter.is_searching():
            self._view.scrollTo(rows[-1])

    # ------------------------------------------------------------------------------------------------------------------
    def _restore_open_rows(self) -> None:
        """
        Opens only the rows which were open. While searching, every row is opened, or
        what was found could be out of sight. The buttons open nothing, as they can be
        left on.

        """
        scroll_bar = self._view.verticalScrollBar()
        position = scroll_bar.value()
        if self._filter.is_searching():
            self._view.expandAll()
        else:
            self._view.collapseAll()
            for item in list(self._open_items):
                index = self._index_of(item=item)
                if index.isValid():
                    self._view.expand(index)
        self._view.doItemsLayout()
        scroll_bar.setValue(position)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_selection(self) -> None:
        """
        Selects the rows of what is selected in the scene, and goes to the last
        of them if that has changed, opening what it is below.

        """
        self._selection_timer.stop()
        items = self.application().scene().selection().last_items(include_components=False)
        indexes = [
            self._index_of(item=item)
            for item in items
        ]
        wanted = [
            index
            for index in indexes
            if index.isValid()
        ]
        if set(wanted) == set(self._selected_rows()):
            return

        self._is_updating = True
        try:
            self._view.select_rows(indexes=wanted)
        finally:
            self._is_updating = False
        if not wanted:
            return

        # -- Not while updating, so that what this opens is remembered
        self._view.scrollTo(wanted[-1])
        self._is_updating = True
        try:
            self._view.selectionModel().setCurrentIndex(wanted[-1], QtCore.QItemSelectionModel.NoUpdate)
        finally:
            self._is_updating = False

    # ------------------------------------------------------------------------------------------------------------------
    def _index_of(self, item: skinned_alive.Item) -> QtCore.QModelIndex:
        """
        Finds the row of an item in the view.

        Args:
            item: The item.

        Returns:
            The index, which is not valid if it is not shown.

        """
        return self._filter.mapFromSource(self._model.index_of(item=item))

    # ------------------------------------------------------------------------------------------------------------------
    def _item_at(self, index: QtCore.QModelIndex) -> skinned_alive.Item | None:
        """
        Gives the item of a row in the view.

        Args:
            index: Any index in the row.

        Returns:
            The item, or None if there is none.

        """
        return self._model.item(index=self._filter.mapToSource(index)) if index.isValid() else None

    # ------------------------------------------------------------------------------------------------------------------
    def _selected_rows(self) -> list[QtCore.QModelIndex]:
        """
        Gives the selected rows. The selectedRows of Qt does the same, but takes
        seconds for a thousand rows which are all below different ones.

        Returns:
            The index of the name in each row.

        """
        return [
            index
            for index in self._view.selectionModel().selectedIndexes()
            if index.column() == NAME_COLUMN
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _selected_items(self) -> list[skinned_alive.Item]:
        """
        Gives the items of the selected rows.

        Returns:
            The items. The one clicked goes last, as the last of a selection is
            the one used where only one can be.

        """
        current = self._item_at(index=self._view.currentIndex())
        items = [
            self._item_at(index=index)
            for index in self._selected_rows()
        ]
        return sorted(
            (
                item
                for item in items
                if item is not None
            ),
            key=lambda item: item is current,
        )

    # -- What the scene says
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
        Shows what is selected, once every type has been changed.

        Args:
            type_identifier: The type of the selection which changed.

        """
        self._selection_timer.start()

    # -- What the user asks for
    # ------------------------------------------------------------------------------------------------------------------
    def _on_rows_selected(self, *args: Any) -> None:
        """
        Selects the items of the selected rows in the scene.

        Args:
            *args: What Qt says changed, which is not used.

        """
        if not self._is_updating:
            self.application().scene().selection().select_items(items=self._selected_items())

    # ------------------------------------------------------------------------------------------------------------------
    def _on_expanded(self, index: QtCore.QModelIndex) -> None:
        """
        Remembers that a row is open.

        Args:
            index: The row.

        """
        item = self._item_at(index=index)
        if item is not None and not self._is_updating:
            self._open_items.add(item)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_collapsed(self, index: QtCore.QModelIndex) -> None:
        """
        Remembers that a row is closed.

        Args:
            index: The row.

        """
        item = self._item_at(index=index)
        if item is not None and not self._is_updating and not self._filter.is_searching():
            self._open_items.discard(item)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_eye_toggled(self, index: QtCore.QModelIndex, visible: bool) -> None:
        """
        Shows or hides an item.

        Args:
            index: Where it is in the view.
            visible: True to show it.

        """
        item = self._item_at(index=index)
        if item is not None:
            item.trait(constants.DEFAULT_TRAIT).set_visibility(visible=visible)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_delete(self) -> None:
        """
        Deletes what is selected, as one undo step. Whatever can not be deleted
        from here is left, and the user is told why.

        """
        items = self._selected_items()
        locked = {
            item: item.trait(constants.DEFAULT_TRAIT).deletion_lock_reason()
            for item in items
            if item.trait(constants.DEFAULT_TRAIT).deletion_lock_reason() is not None
        }
        if len(locked) < len(items):
            with skinned_alive.undo_chunk("Delete"):
                for item in items:
                    if item not in locked:
                        item.delete()

            # -- Now rather than later, as it takes the message away
            self._refresh()

        # -- Some may have gone along with what they were below
        scene = self.application().scene()
        reasons = {
            reason: None
            for item, reason in locked.items()
            if scene.find_item(guid=item.guid()) is item
        }
        if reasons:
            self._show_message(text="\n".join(reasons))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_menu_requested(self, position: QtCore.QPoint) -> None:
        """
        Opens the menu of the item under the mouse, if it has one.

        Args:
            position: Where the mouse is in the view.

        """
        item = self._item_at(index=self._view.indexAt(position))
        if item is None:
            return

        menu = item_menu.build_item_menu(item=item, parent=self)
        if menu.isEmpty():
            menu.deleteLater()
            return
        menu.popup(self._view.viewport().mapToGlobal(position))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_rename_refused(self, reason: str) -> None:
        """
        Says why an item was not renamed.

        Args:
            reason: Why.

        """
        self._show_message(text=reason)

    # ------------------------------------------------------------------------------------------------------------------
    def _show_message(self, text: str) -> None:
        """
        Says something below the tree, until the next change.

        Args:
            text: What to say.

        """
        self._message.setText(text)
        self._message.show()
