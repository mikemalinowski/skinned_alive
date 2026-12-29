"""
Selecting more vertices from those which are selected: expanding, contracting, and what a
double click does.
"""
import numpy as np
import pytest

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive.testing import check_undo
from skinned_alive.ui.rich_tool_tips import key_names

# -- How many vertices there are along each side of the sheet
SIDE = 7


# ----------------------------------------------------------------------------------------------------------------------
def sheet():
    """
    Builds a square sheet of quads facing +Z, with one more quad beside it which is not
    joined to it.

    Returns:
        The positions and the faces. Vertex (column, row) is row * SIDE + column.

    """
    positions = [
        [column, row, 0.0]
        for row in range(SIDE)
        for column in range(SIDE)
    ]
    faces = [
        [first, first + 1, first + SIDE + 1, first + SIDE]
        for row in range(SIDE - 1)
        for first in range(row * SIDE, row * SIDE + SIDE - 1)
    ]
    start = len(positions)
    positions += [[SIDE + x, y, 0.0] for x, y in ((0, 0), (2, 0), (2, 2), (0, 2))]
    return positions, [*faces, [start, start + 1, start + 2, start + 3]]


# ----------------------------------------------------------------------------------------------------------------------
def at(column, row):
    """
    Gives a vertex of the sheet.

    Args:
        column: How far across it is.
        row: How far up it is.

    Returns:
        The vertex id.

    """
    return row * SIDE + column


ROW = [at(column, 3) for column in range(SIDE)]
COLUMN = [at(3, row) for row in range(SIDE)]
SHEET = list(range(SIDE * SIDE))
PIECE = list(range(SIDE * SIDE, SIDE * SIDE + 4))


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def mesh(app):
    """
    Gives an item with the sheet.

    Args:
        app: The App fixture.

    Returns:
        The mesh item.

    """
    item = app.scene().add_item("mesh")
    item.set_faces(*sheet())
    skinned_alive.undo_stack().clear()
    return item


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def view(app, mesh):
    """
    Gives something to click on the sheet with.

    Args:
        app: The App fixture.
        mesh: The sheet.

    Returns:
        The View.

    """
    return View(app=app, mesh=mesh)


# ----------------------------------------------------------------------------------------------------------------------
class View:
    """
    Clicks in an offscreen viewport, with the events in the order Qt gives them.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app, mesh):
        """
        Looks at the sheet.

        Args:
            app: The app.
            mesh: The sheet.

        """
        self.app = app
        self.mesh = mesh
        self.viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(400, 400)))
        self.viewport.sync()
        self.viewport.frame_all()
        self.viewport.canvas.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def selected(self):
        """
        Gives the selected vertices of the sheet.

        Returns:
            The vertex ids.

        """
        return [int(vertex) for vertex in self.app.selection().get("vertices").get(self.mesh, [])]

    # ------------------------------------------------------------------------------------------------------------------
    def position(self, vertex, offset=(0.0, 0.0)):
        """
        Gives where a vertex is on the screen.

        Args:
            vertex: The vertex id.
            offset: How far from it to be, in the units of the scene.

        Returns:
            The x and the y.

        """
        point = np.array(self.mesh.trait("mesh").get_vertex_position(vertex))
        point[:2] += offset
        positions, _ = skinned_alive.library("screen_space").to_screen(viewport=self.viewport, positions=[point])
        return tuple(map(float, positions[0]))

    # ------------------------------------------------------------------------------------------------------------------
    def send(self, event_type, position, button=1, modifiers=()):
        """
        Sends one event through the canvas.

        Args:
            event_type: Such as "pointer_down".
            position: The x and the y.
            button: The button.
            modifiers: The modifier keys held.

        """
        self.viewport.canvas.submit_event(
            {
                "event_type": event_type,
                "x": position[0],
                "y": position[1],
                "button": button,
                "buttons": () if event_type == "pointer_up" else (button,),
                "modifiers": modifiers,
            },
        )
        self.viewport.canvas._events.flush()

    # ------------------------------------------------------------------------------------------------------------------
    def click(self, position, is_double=False, **options):
        """
        Clicks once, and draws what came of it.

        Args:
            position: The x and the y.
            is_double: Whether Qt takes it as the second of a double click.
            **options: Passed on to send.

        """
        self.send("pointer_down", position, **options)
        if is_double:
            self.send("double_click", position, **options)
        self.send("pointer_up", position, **options)
        self.viewport.canvas.draw()

    # ------------------------------------------------------------------------------------------------------------------
    def double_click(self, position, **options):
        """
        Clicks twice.

        Args:
            position: The x and the y.
            **options: Passed on to send.

        """
        self.click(position, **options)
        self.click(position, is_double=True, **options)


# -- Expanding and contracting
# ----------------------------------------------------------------------------------------------------------------------
def test_expand_and_contract(app, mesh):
    """
    Each goes one step along the edges, never across a quad, as one undo step.

    """
    selection = app.selection()
    selection.select("vertices", {mesh: [at(3, 3)]})
    plus = sorted([at(3, 3), at(2, 3), at(4, 3), at(3, 2), at(3, 4)])

    assert check_undo(app.tool("resize_selection").expand) == 1
    assert selection.get("vertices")[mesh].tolist() == plus
    assert check_undo(app.tool("resize_selection").contract) == 1
    assert selection.get("vertices")[mesh].tolist() == [at(3, 3)]

    app.tool("resize_selection").contract()
    assert selection.get("vertices") == {}


# ----------------------------------------------------------------------------------------------------------------------
def test_expand_stops_at_the_end_of_a_surface(app, mesh):
    """
    A piece which is not joined on is never reached. A whole surface neither grows nor
    shrinks, which is not an undo step.

    """
    other = app.scene().add_item("mesh")
    other.set_faces(*sheet())
    selection = app.selection()
    selection.select("vertices", {mesh: [0]})
    for _ in range(SIDE * 2):
        app.tool("resize_selection").expand()
    assert selection.get("vertices")[mesh].tolist() == SHEET
    assert other not in selection.get("vertices")

    skinned_alive.undo_stack().clear()
    app.tool("resize_selection").expand()
    app.tool("resize_selection").contract()
    assert selection.get("vertices")[mesh].tolist() == SHEET
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_expand_works_on_every_mesh(app, mesh):
    """
    Each mesh with something selected grows by itself.

    """
    other = app.scene().add_item("mesh")
    other.set_faces(*sheet())
    app.selection().select("vertices", {mesh: [0], other: [PIECE[0]]})
    app.tool("resize_selection").expand()
    selected = app.selection().get("vertices")
    assert selected[mesh].tolist() == [0, 1, SIDE]
    assert selected[other].tolist() == [PIECE[0], PIECE[1], PIECE[3]]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_keys(app, mesh):
    """
    The plus key works with and without shift, and is written as itself.

    """
    for key in ("+", "shift++", "="):
        app.selection().select("vertices", {mesh: [0]})
        assert app.handle_key(key)
        assert len(app.selection().get("vertices")[mesh]) == 3
    assert app.handle_key("-")
    assert app.selection().get("vertices")[mesh].tolist() == [0]
    assert key_names(app.shortcuts.key("tool.resize_selection.expand")) == ("+",)


# ----------------------------------------------------------------------------------------------------------------------
def test_nothing_selected_is_refused(app, mesh):
    """
    Both say what is missing.

    """
    messages = []
    app.message_sent.connect(messages.append)
    app.tool("resize_selection").expand()
    app.tool("resize_selection").contract()
    assert [message.kind for message in messages] == [skinned_alive.MessageKind.REFUSAL] * 2


# -- Edge loops
# ----------------------------------------------------------------------------------------------------------------------
def test_an_edge_loop_stops_at_a_triangle_and_a_border(app, mesh):
    """
    A loop goes both ways until a border, or a polygon which is not a quad. Along the
    border there is only the edge itself.

    """
    topology = skinned_alive.library("topology")
    trait = mesh.trait("mesh")
    assert topology.edge_loop(mesh=trait, first=at(3, 3), second=at(4, 3)).tolist() == ROW
    assert topology.edge_loop(mesh=trait, first=at(3, 3), second=at(3, 2)).tolist() == COLUMN
    assert topology.edge_loop(mesh=trait, first=0, second=1).tolist() == [0, 1]

    positions, faces = sheet()
    split = faces.index([at(4, 3), at(5, 3), at(5, 4), at(4, 4)])
    faces[split:split + 1] = [[at(4, 3), at(5, 3), at(5, 4)], [at(4, 3), at(5, 4), at(4, 4)]]
    mesh.set_faces(positions, faces)
    assert topology.edge_loop(mesh=trait, first=at(1, 3), second=at(2, 3)).tolist() == ROW[:5]

    with pytest.raises(ValueError, match="no edge"):
        topology.edge_loop(mesh=trait, first=0, second=at(3, 3))


# ----------------------------------------------------------------------------------------------------------------------
def test_an_edge_loop_which_closes(app):
    """
    Round a tube it comes back to where it began.

    """
    around, along = 8, 5
    angles = np.linspace(0.0, 2.0 * np.pi, around, endpoint=False)
    item = app.scene().add_item("mesh")
    item.set_faces(
        [[ring, np.cos(angle), np.sin(angle)] for ring in range(along) for angle in angles],
        [
            [
                ring * around + index,
                (ring + 1) * around + index,
                (ring + 1) * around + (index + 1) % around,
                ring * around + (index + 1) % around,
            ]
            for ring in range(along - 1)
            for index in range(around)
        ],
    )
    topology = skinned_alive.library("topology")
    loop = topology.edge_loop(mesh=item.trait("mesh"), first=16, second=17)
    assert loop.tolist() == list(range(16, 24))


# -- Double clicks
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("modifiers", [("Shift",), ("Shift", "Control")])
@pytest.mark.parametrize("region_mode", ["box", "lasso"])
def test_shift_only_adds(view, region_mode, modifiers):
    """
    With shift held nothing is deselected, whether it is clicked or dragged round, and
    with only ctrl it is.

    Args:
        region_mode: The shape a drag selects with.
        modifiers: The keys which are held.

    """
    view.app.tool("select").region_mode = region_mode
    view.click(view.position(at(3, 3)))
    view.click(view.position(at(3, 3)), modifiers=modifiers)
    assert view.selected() == [at(3, 3)]

    def drag(held):
        """
        Drags round four vertices, of which one was clicked.

        Args:
            held: The keys which are held.

        """
        corners = [
            view.position(vertex, offset=offset)
            for vertex, offset in (
                (at(3, 3), (-0.4, -0.4)),
                (at(4, 3), (0.4, -0.4)),
                (at(4, 4), (0.4, 0.4)),
                (at(3, 4), (-0.4, 0.4)),
            )
        ]

        # -- A box is from the first to the last, and a lasso goes past each
        path = corners if region_mode == "lasso" else [corners[0], corners[2]]
        view.send("pointer_down", path[0], modifiers=held)
        for position in path[1:]:
            view.send("pointer_move", position, modifiers=held)
        view.send("pointer_up", path[-1], modifiers=held)

    four = sorted([at(3, 3), at(4, 3), at(4, 4), at(3, 4)])
    for _ in range(2):
        drag(held=modifiers)
        assert view.selected() == four
    drag(held=("Control",))
    assert view.selected() == []


# ----------------------------------------------------------------------------------------------------------------------
def test_double_click_with_nothing_beside_selects_the_surface(view):
    """
    Only the piece which was clicked, and it replaces what was selected elsewhere.

    """
    view.app.selection().select("vertices", {view.mesh: [PIECE[0]]})
    view.double_click(view.position(at(3, 3)))
    assert view.selected() == SHEET

    view.double_click(view.position(PIECE[0], offset=(0.3, 0.3)))
    assert view.selected() == PIECE


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "beside, loop",
    [
        (at(2, 3), ROW),
        (at(3, 2), COLUMN),
    ],
)
def test_double_click_beside_a_selected_vertex_selects_the_loop(view, beside, loop):
    """
    The selected one gives the direction. Without shift the loop replaces everything,
    and with it the loop is added.

    """
    before = [beside, at(6, 6)]
    view.app.selection().select("vertices", {view.mesh: before})
    view.double_click(view.position(at(3, 3)))
    assert view.selected() == loop

    for modifiers in (("Shift",), ("Shift", "Control")):
        view.app.selection().select("vertices", {view.mesh: before})
        view.double_click(view.position(at(3, 3)), modifiers=modifiers)
        assert view.selected() == sorted({*loop, *before})


# ----------------------------------------------------------------------------------------------------------------------
def test_the_neighbour_nearest_the_click_is_used(view):
    """
    With one selected beside it and another below, the side of the vertex which is
    clicked decides.

    """
    for offset, loop in (((-0.3, -0.1), ROW), ((-0.1, -0.3), COLUMN)):
        view.app.selection().select("vertices", {view.mesh: [at(2, 3), at(3, 2)]})
        view.double_click(view.position(at(3, 3), offset=offset))
        assert view.selected() == loop


# ----------------------------------------------------------------------------------------------------------------------
def test_shift_and_ctrl_on_a_surface(view):
    """
    Shift adds the surface, even to a vertex which was selected, and ctrl deselects it
    whatever is selected beside it.

    """
    view.app.selection().select("vertices", {view.mesh: [at(3, 3), *PIECE]})
    view.double_click(view.position(at(3, 3)), modifiers=("Shift",))
    assert view.selected() == SHEET + PIECE

    view.app.selection().select("vertices", {view.mesh: [*ROW, *PIECE]})
    view.double_click(view.position(at(3, 3)), modifiers=("Control",))
    assert view.selected() == PIECE


# ----------------------------------------------------------------------------------------------------------------------
def test_double_click_inside_a_selected_surface(view):
    """
    Every vertex beside it is selected, which is no direction, so it stays the surface.

    """
    for _ in range(2):
        view.double_click(view.position(at(3, 3)))
        assert view.selected() == SHEET


# ----------------------------------------------------------------------------------------------------------------------
def test_clicks_which_are_not_double(view):
    """
    Two clicks which Qt does not take as one double click select one vertex each. So
    does the third click of three, and a double click on nothing deselects.

    """
    view.app.selection().select("vertices", {view.mesh: [at(2, 3)]})
    position = view.position(at(3, 3))
    view.click(position)
    view.click(position)
    assert view.selected() == [at(3, 3)]

    view.double_click(position)
    assert view.selected() == SHEET
    view.click(position)
    assert view.selected() == [at(3, 3)]

    view.double_click((2.0, 2.0))
    assert view.selected() == []


# ----------------------------------------------------------------------------------------------------------------------
def test_a_tool_which_has_the_button_keeps_the_double_click(view):
    """
    Nothing is selected by the button of a running tool.

    """
    view.viewport.begin_interaction(handlers={"pointer_down": lambda event: None}, buttons=[1])
    view.double_click(view.position(at(3, 3)))
    assert view.selected() == []
    view.viewport.end_interaction()


# ----------------------------------------------------------------------------------------------------------------------
def test_undo_of_a_double_click(view):
    """
    The second click is one step, and undoing both goes back to where it began.

    """
    view.app.selection().select("vertices", {view.mesh: [at(2, 3)]})
    skinned_alive.undo_stack().clear()
    view.double_click(view.position(at(3, 3)))
    assert len(skinned_alive.undo_stack().undo_labels) == 2
    skinned_alive.undo()
    skinned_alive.undo()
    assert view.selected() == [at(2, 3)]
