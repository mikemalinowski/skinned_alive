"""
Tests the hud elements over a viewport: how they are found, lined up and given the
mouse, and the one which turns the camera.
"""
import numpy as np
import pytest

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive.extensions.hud.base import HudElementFactory, hud_element_factory
from skinned_alive.viewport import hud

WIDTH, HEIGHT = 400, 300


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport on a scene with a square mesh, which has been drawn once.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_faces([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]], [[0, 1, 2, 3]])
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(WIDTH, HEIGHT)))
    viewport.frame_all()
    viewport.canvas.draw()
    return viewport


# ----------------------------------------------------------------------------------------------------------------------
def send(viewport, event_type, position, button=1, modifiers=(), held=None):
    """
    Sends a mouse event through the canvas, as the real mouse does.

    Args:
        viewport: The viewport.
        event_type: Such as "pointer_down".
        position: Where, from the top left of the viewport.
        button: Which button.
        modifiers: The modifiers held.
        held: The buttons held, or None for only the one of a press.

    """
    if held is None:
        held = (button,) if event_type == "pointer_down" else ()
    viewport.canvas.submit_event(
        {
            "event_type": event_type,
            "x": position[0],
            "y": position[1],
            "button": button if event_type != "pointer_move" else 0,
            "buttons": held,
            "modifiers": modifiers,
            "ntouches": 0,
            "touches": {},
            "time_stamp": 0.0,
        },
    )
    viewport.canvas._events.flush()


# ----------------------------------------------------------------------------------------------------------------------
def click(viewport, position):
    """
    Clicks the left button.

    Args:
        viewport: The viewport.
        position: Where, from the top left of the viewport.

    """
    send(viewport, "pointer_down", position)
    send(viewport, "pointer_up", position)


# ----------------------------------------------------------------------------------------------------------------------
def on_control(viewport, x, y):
    """
    Gives a point on the camera control.

    Args:
        viewport: The viewport.
        x: Pixels from the left of the control.
        y: Pixels from its top.

    Returns:
        The point, from the top left of the viewport.

    """
    left, top = viewport.hud.position(viewport.hud.element("camera_control"))
    return left + x, top + y


# ----------------------------------------------------------------------------------------------------------------------
def button(viewport, index):
    """
    Gives the middle of a button of the camera control.

    Args:
        viewport: The viewport.
        index: Which button.

    Returns:
        The point, from the top left of the viewport.

    """
    left, top, width, height = viewport.hud.element("camera_control").buttons.rectangles[index]
    return on_control(viewport, left + width / 2, top + height / 2)


# ----------------------------------------------------------------------------------------------------------------------
def on_screen(viewport, *points):
    """
    Gives where world positions are on the screen.

    Args:
        viewport: The viewport.
        *points: The world positions.

    Returns:
        One row for each, from -1 to 1 across and up.

    """
    viewport.camera.set_view_size(WIDTH, HEIGHT)
    clip = np.array([[*point, 1.0] for point in points]) @ viewport.camera.camera_matrix.T
    return clip[:, :2] / clip[:, 3:]


# -- Lining up
# ----------------------------------------------------------------------------------------------------------------------
def test_elements_line_up():
    """
    Those in one place follow each other, the bottom row sits on its margin, and
    the sides fit between the top and the bottom.

    """
    positions = hud.arrange(
        elements=[
            ("bottom", "left", (50, 20)),
            ("bottom", "left", (30, 40)),
            ("bottom", "right", (60, 10)),
            ("bottom", "right", (20, 10)),
            ("top", "centre", (100, 30)),
            ("left", "top", (20, 50)),
            ("left", "bottom", (20, 50)),
            ("right", "centre", (10, 100)),
        ],
        size=(400, 300),
    )
    assert positions == [
        (12, 268),
        (74, 248),
        (296, 278),
        (368, 278),
        (150, 12),
        (12, 54),
        (12, 186),
        (378, 95),
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_plugin_is_drawn_and_lined_up(app, monkeypatch, caplog):
    """
    Elements are found by the factory and drawn in order. One which fails or asks
    for a place which does not exist is left out, and the rest still work.

    """
    class Square(skinned_alive.HudElement):
        """
        A red square.
        """
        identifier = "square"
        order = 20
        shown = True

        def size(self):
            """
            Gives the size of the square.

            """
            return 20, 20

        def build(self):
            """
            Creates the square.

            """
            return [
                gfx.Mesh(
                    gfx.Geometry(
                        positions=np.float32([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]]),
                        indices=np.uint32([[0, 1, 2], [0, 2, 3]]),
                    ),
                    gfx.MeshBasicMaterial(color="#ff0000", side="both", depth_test=False, depth_write=False),
                ),
            ]

        def is_visible(self):
            """
            Says whether to show it.

            """
            return self.shown

    class Broken(Square):
        """
        One which cannot be built.
        """
        identifier = "broken"

        def build(self):
            """
            Fails.

            """
            raise ValueError("broken")

    class Nowhere(Square):
        """
        One with nowhere to go.
        """
        identifier = "nowhere"
        alignment = "top"

    factory = HudElementFactory()
    built_in = hud_element_factory().elements()
    monkeypatch.setattr(factory, "elements", lambda: [*built_in, Square, Broken, Nowhere])
    monkeypatch.setattr(HudElementFactory, "instance", factory)

    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(WIDTH, HEIGHT)))
    image = np.asarray(viewport.canvas.draw())
    assert [element.identifier for element in viewport.hud.elements()] == ["camera_control", "messages", "square"]
    assert "could not be built" in caplog.text
    assert "no place" in caplog.text

    square = viewport.hud.element("square")
    control = viewport.hud.element("camera_control")
    left, top = viewport.hud.position(square)
    assert left == 12 + round(control.size()[0]) + 12
    assert top == HEIGHT - 12 - 20
    assert tuple(image[int(top) + 10, int(left) + 10, :3]) == (255, 0, 0)

    square.shown = False
    image = np.asarray(viewport.canvas.draw())
    assert tuple(image[int(top) + 10, int(left) + 10, :3]) != (255, 0, 0)


# -- The mouse
# ----------------------------------------------------------------------------------------------------------------------
def test_the_mouse_goes_to_the_control_first(viewport):
    """
    A press on the control never reaches a tool, wherever it is let go. A press
    beside it, or with alt held, does.

    """
    seen = []
    viewport.begin_interaction(
        handlers={
            event_type: lambda event: seen.append(event.type)
            for event_type in ("pointer_down", "pointer_up")
        },
    )
    send(viewport, "pointer_down", button(viewport, 0))
    send(viewport, "pointer_up", (300, 50))
    click(viewport, button(viewport, 0))
    send(viewport, "pointer_down", button(viewport, 0), button=2)
    send(viewport, "pointer_up", button(viewport, 0), button=2)
    assert seen == []

    click(viewport, (300, 50))
    assert seen == ["pointer_down", "pointer_up"]

    send(viewport, "pointer_down", button(viewport, 0), modifiers=("Alt",))
    send(viewport, "pointer_up", button(viewport, 0), modifiers=("Alt",))
    assert len(seen) == 4


# ----------------------------------------------------------------------------------------------------------------------
def test_hovering(viewport):
    """
    The button below the pointer is noted, until the pointer leaves or something
    is being dragged across.

    """
    control = viewport.hud.element("camera_control")
    send(viewport, "pointer_move", button(viewport, 2))
    assert control._hovered == 2
    assert control.needs_update()
    send(viewport, "pointer_move", (300, 50))
    assert control._hovered is None

    send(viewport, "pointer_move", button(viewport, 2), held=(1,))
    assert control._hovered is None


# -- The camera control
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "index, across, up",
    [
        (0, (0, 0, -1), (0, 1, 0)),
        (1, (1, 0, 0), (0, 0, -1)),
        (2, (1, 0, 0), (0, 1, 0)),
        (3, (0, 0, 1), (0, 1, 0)),
        (4, (1, 0, 0), (0, 0, 1)),
        (5, (-1, 0, 0), (0, 1, 0)),
    ],
)
def test_a_button_looks_along_its_axis(viewport, index, across, up):
    """
    Each looks from its side in orthographic, at what the camera was looking at,
    and is then the only one which is fully lit.

    """
    centre = viewport.navigation.centre()
    click(viewport, button(viewport, index))

    assert viewport.navigation.is_orthographic()
    assert viewport.navigation.centre() == pytest.approx(centre, abs=1e-4)
    middle, right, above = on_screen(viewport, centre, centre + across, centre + up)
    assert middle == pytest.approx([0, 0], abs=1e-5)
    assert right[0] > 0.01 and right[1] == pytest.approx(0, abs=1e-5)
    assert above[1] > 0.01 and above[0] == pytest.approx(0, abs=1e-5)

    levels = viewport.hud.element("camera_control").levels()
    assert levels == pytest.approx(np.eye(6)[index], abs=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_buttons_light_up_near_their_axis(viewport):
    """
    A button gets brighter as the camera turns towards its axis.

    """
    control = viewport.hud.element("camera_control")
    viewport.navigation.look_along([0, 0, 1])
    lit = [control.levels()[0]]
    for _ in range(9):
        viewport.navigation.orbit(across=-15, down=0)
        lit.append(control.levels()[0])
    assert lit[0] == lit[4] == 0.0
    assert 0.0 < lit[6] < lit[8] < 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_labels_have_the_colours_of_their_axes(viewport):
    """
    X is red, Y is green and Z is blue, and so are the borders, also on the
    buttons which are not lit.

    """
    viewport.navigation.look_along([1, 1, 1])
    viewport.canvas.draw()
    control = viewport.hud.element("camera_control")
    assert max(control.levels()) == 0.0

    strongest = [
        int(np.argmax(control.buttons._texts[index].material.color.rgb))
        for index in range(6)
    ]
    assert strongest == [0, 1, 2, 0, 1, 2]

    borders = control.buttons._borders.geometry.colors.data.reshape(7, -1, 3)
    assert np.argmax(borders[:6, 0], axis=1).tolist() == strongest


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_orbits_in_perspective(viewport):
    """
    A drag from a button turns the camera round its centre instead of clicking the
    button, and leaves orthographic.

    """
    click(viewport, button(viewport, 1))
    centre = viewport.navigation.centre()
    distance = viewport.navigation.distance()

    # -- The first step from right above only goes as far as pygfx allows
    x, y = on_control(viewport, 138, 39)
    send(viewport, "pointer_down", (x, y))
    before = viewport.navigation.forward()
    send(viewport, "pointer_move", (x + 5, y), held=(1,))
    assert not viewport.navigation.is_orthographic()
    assert np.degrees(np.arccos(before @ viewport.navigation.forward())) < 5.0

    send(viewport, "pointer_move", (x + 40, y - 60), held=(1,))
    send(viewport, "pointer_up", (x + 40, y - 60))
    assert viewport.navigation.forward()[1] > -0.95
    assert viewport.navigation.centre() == pytest.approx(centre, abs=1e-3)
    assert viewport.navigation.distance() == pytest.approx(distance, rel=1e-5)

    before = viewport.navigation.forward()
    send(viewport, "pointer_move", (x, y))
    assert viewport.navigation.forward() == pytest.approx(before)


# ----------------------------------------------------------------------------------------------------------------------
def test_projection_button_keeps_the_view(viewport):
    """
    Changing between perspective and orthographic keeps the direction and the
    size of what is at the centre, also after zooming in orthographic.

    """
    navigation = viewport.navigation
    forward, centre = navigation.forward(), navigation.centre()
    side = np.asarray(viewport.camera.world.right)
    before = on_screen(viewport, centre + side)

    click(viewport, button(viewport, 6))
    assert navigation.is_orthographic()
    assert navigation.forward() == pytest.approx(forward, abs=1e-6)
    assert on_screen(viewport, centre + side) == pytest.approx(before, abs=1e-4)

    viewport.controller.zoom((0.5, 0.5), (0, 0, WIDTH, HEIGHT))
    zoomed = on_screen(viewport, centre + side)
    assert np.abs(zoomed).max() != pytest.approx(np.abs(before).max(), rel=0.1)

    click(viewport, button(viewport, 6))
    assert not navigation.is_orthographic()
    assert on_screen(viewport, centre + side) == pytest.approx(zoomed, abs=1e-4)


# ----------------------------------------------------------------------------------------------------------------------
def test_globe_dot_looks_along_its_axis(viewport):
    """
    Clicking a dot is the same as clicking the button of its axis. Clicking the
    globe beside them does nothing.

    """
    control = viewport.hud.element("camera_control")
    forward = viewport.navigation.forward()
    click(viewport, on_control(viewport, 138 - 8, 39 + 24))
    assert viewport.navigation.forward() == pytest.approx(forward)

    click(viewport, on_control(viewport, *control.globe._dot_positions[0]))
    assert viewport.navigation.forward() == pytest.approx([-1, 0, 0], abs=1e-6)


# -- Working in orthographic
# ----------------------------------------------------------------------------------------------------------------------
def test_alt_drag_leaves_orthographic(viewport):
    """
    Orbiting with alt goes back to perspective, but moving the view does not.

    """
    viewport.navigation.look_along([1, 0, 0])
    centre = viewport.navigation.centre()
    send(viewport, "pointer_down", (300, 50), button=3, modifiers=("Alt",))
    send(viewport, "pointer_up", (300, 50), button=3, modifiers=("Alt",))
    assert viewport.navigation.is_orthographic()

    send(viewport, "pointer_down", (300, 50), modifiers=("Alt",))
    assert not viewport.navigation.is_orthographic()
    assert viewport.navigation.centre() == pytest.approx(centre, abs=1e-4)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("across, up, direction", [
    (100, 0, 1),
    (0, 100, 1),
    (-100, 0, -1),
    (0, -100, -1),
    (100, 100, 1),
    (100, -100, 0),
])
def test_alt_right_drag_zooms(viewport, across, up, direction):
    """
    Dragging right or up zooms in, and left or down zooms out. The centre of the
    view stays where it is.

    """
    def distance():
        """
        Measures how far the camera is from what it looks at.

        Returns:
            The distance.

        """
        return np.linalg.norm(np.asarray(viewport.camera.world.position) - viewport.navigation.centre())

    centre, before = viewport.navigation.centre(), distance()
    viewport.controller.damping = 0
    send(viewport, "pointer_down", (300, 150), button=2, modifiers=("Alt",))
    send(viewport, "pointer_move", (300 + across, 150 - up), button=2, modifiers=("Alt",))
    viewport.controller.tick()

    pixels = across + up
    assert np.sign(pixels) == direction
    assert distance() == pytest.approx(before / 2 ** (0.005 * pixels), rel=1e-4)
    assert viewport.navigation.centre() == pytest.approx(centre, abs=1e-4)


# ----------------------------------------------------------------------------------------------------------------------
def test_framing_in_orthographic(viewport):
    """
    Framing from above goes on looking from above with the same side up.

    """
    viewport.navigation.look_along([0, 1, 0])
    viewport.frame_points([[100, 0, 0], [104, 0, 0]])
    assert viewport.navigation.is_orthographic()
    assert viewport.navigation.centre() == pytest.approx([102, 0, 0], abs=1e-4)
    middle, up = on_screen(viewport, [102, 0, 0], [102, 0, -1])
    assert middle == pytest.approx([0, 0], abs=1e-5)
    assert up[1] > 0.01 and up[0] == pytest.approx(0, abs=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("orthographic", [False, True])
def test_points_are_drawn_in_front_of_the_surface(app, viewport, orthographic):
    """
    What lies on a surface is moved towards the camera by a little, without moving
    on the screen.

    """
    viewport.navigation.look_along([0, 0, 1])
    viewport.navigation.set_orthographic(orthographic)
    viewport.canvas.draw()

    corner = np.array([5.0, 5.0, 0.0])
    matrix = np.asarray(viewport.drawn_points.world.matrix)
    lifted = (matrix @ [*corner, 1.0])[:3]
    assert on_screen(viewport, lifted) == pytest.approx(on_screen(viewport, corner), abs=1e-4)

    nearer = (corner - lifted) @ viewport.navigation.forward()
    assert 0.001 < nearer / viewport.navigation.distance() < 0.01


# ----------------------------------------------------------------------------------------------------------------------
def test_selecting_in_orthographic(app, viewport):
    """
    The select tool picks the bone which is clicked, through the real events of
    the canvas.

    """
    bones = []
    for x in (-3, 3):
        bone = app.scene().add_item("bone")
        bone.set_position([x, 0, 8])
        bones.append(bone)
    viewport.navigation.look_along([0, 0, 1])
    app.tool("select").start_selecting(viewport=viewport)
    viewport.canvas.draw()

    for bone, x in zip(bones, (-3, 3)):
        across, up = on_screen(viewport, [x, 0, 8])[0]
        position = ((across + 1) * WIDTH / 2, (1 - up) * HEIGHT / 2)
        send(viewport, "pointer_down", position, button=3)
        send(viewport, "pointer_up", position, button=3)
        assert app.selection().items("bones") == [bone]


# ----------------------------------------------------------------------------------------------------------------------
def test_closing_lets_go_of_the_elements(viewport):
    """
    A closed viewport no longer hears the canvas.

    """
    canvas = viewport.canvas
    viewport.close()
    assert viewport.hud.elements() == []
    canvas.submit_event({"event_type": "pointer_leave", "x": 0, "y": 0})
    canvas._events.flush()
