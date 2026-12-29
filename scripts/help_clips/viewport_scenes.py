"""
The clips of the buttons over the viewport. These are filmed rather than drawn: each
picture is what a real viewport shows, so a clip always looks like what its button does.
"""
import functools
import os
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack
from skinned_alive.ui.widgets.supporting import theme

from canvas import HEIGHT, SCALE, WIDTH, Canvas, rgb
from scenes import scene
from shapes import ease, part

# -- How long most of the clips are, in which the tail swings once
SECONDS = 4.0

# -- The tail: how many vertices there are along it and around it, how long it is, and
# -- how many bones bend it
ALONG, AROUND = 34, 20
LENGTH = 4.4
BONE_COUNT = 5

# -- Every look a surface can have, but for those which show the selected bone
PLAIN_SURFACES = {
    "mesh.shaded": ("Shaded Untextured", "one plain colour, with light"),
    "mesh.shaded_textured": ("Shaded Textured", "the textures of its materials"),
    "mesh.wireframe": ("Wireframe", "see-through, with only its edges"),
    "mesh.bone_colours": ("All Bones", "a colour for each bone, blended by weight"),
    "mesh.bone_territories": ("Territories", "the bone with the most weight"),
    "mesh.bone_share_dots": ("Share Dots", "the size of a dot is the share of its bone"),
    "mesh.bone_patterns": ("Bone Patterns", "a pattern as well as a colour"),
}
SELECTED_BONE_SURFACES = {
    "mesh.selected_bone_weights": ("Selected Bone", "with light"),
    "mesh.selected_bone_weights_constant": ("Selected Bone (Constant)", "exact colours"),
    "mesh.weight_contours": ("Contours", "lines at each step of the weight"),
    "mesh.weight_bands": ("Stepped Bands", "one flat colour for each step"),
    "mesh.any_bone_weight": ("Any Weight", "red wherever the bone has weight, however little"),
}
BONE_STYLES = {
    "ball_and_line": ("Ball and Line", "a ball, and a line to each child"),
    "octahedron": ("Octahedron", "wide where it starts, so its direction shows"),
    "dotted": ("Dotted", "covers the least of the mesh"),
}


# ----------------------------------------------------------------------------------------------------------------------
class Stage:
    """
    A real viewport with a skinned tail in it, which draws into memory. There is one for
    each process, as it takes a moment to make.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Builds the tail, its bones, its skin and two transforms.

        """
        from rendercanvas.offscreen import RenderCanvas

        self.app = skinned_alive.App(scene=skinned_alive.Scene())
        self.viewport = self.app.add_viewport(
            canvas=RenderCanvas(size=(WIDTH, HEIGHT), pixel_ratio=SCALE),
        )

        # -- The controls for the camera would be under what is written
        self.viewport.hud.update = lambda: False
        with skinned_alive.undo_suspended():
            self.bones = self._build_bones()
            self.mesh, self.skin = self._build_tail()
            self.transforms = self._build_transforms()

    # ------------------------------------------------------------------------------------------------------------------
    def _build_bones(self) -> list[Any]:
        """
        Makes a chain of bones along the middle of the tail.

        Returns:
            The bones, from the thick end.

        """
        step = LENGTH / BONE_COUNT
        bones = []
        for index in range(BONE_COUNT):
            bone = self.app.scene().add_item("bone")
            bone.set_name(f"tail_{index + 1}")
            if bones:
                bones[-1].add_child(bone)
            bone.set_position([step if index else step * 0.3 - LENGTH / 2, 0.0, 0.0])
            bones.append(bone)
        return bones

    # ------------------------------------------------------------------------------------------------------------------
    def _build_tail(self) -> tuple[Any, Any]:
        """
        Makes the mesh, with a texture, and its skin.

        Returns:
            The mesh item, and the skin trait.

        """
        along, around = (
            values.ravel()
            for values in np.meshgrid(np.linspace(0.0, 1.0, ALONG), np.arange(AROUND) / AROUND, indexing="ij")
        )
        width = np.interp(along, [0.0, 0.25, 1.0], [0.5, 0.62, 0.16])
        width *= np.sqrt(np.clip(np.minimum(along * 9.0, (1.0 - along) * 14.0) + 0.04, 0.0, 1.0))
        angle = around * 2.0 * np.pi
        positions = np.column_stack(
            [
                (along - 0.5) * LENGTH,
                np.cos(angle) * width,
                np.sin(angle) * width,
            ],
        )

        faces = []
        places = []
        for ring in range(ALONG - 1):
            for side in range(AROUND):
                after = (side + 1) % AROUND
                faces.append(
                    [
                        ring * AROUND + side,
                        ring * AROUND + after,
                        (ring + 1) * AROUND + after,
                        (ring + 1) * AROUND + side,
                    ],
                )
                places.extend(
                    [
                        [ring / (ALONG - 1), side / AROUND],
                        [ring / (ALONG - 1), (side + 1) / AROUND],
                        [(ring + 1) / (ALONG - 1), (side + 1) / AROUND],
                        [(ring + 1) / (ALONG - 1), side / AROUND],
                    ],
                )

        # -- Closed at both ends
        faces.append(list(range(AROUND))[::-1])
        faces.append([(ALONG - 1) * AROUND + side for side in range(AROUND)])
        places.extend([[0.0, 0.0]] * AROUND + [[1.0, 0.0]] * AROUND)

        scene_root = self.app.scene()
        mesh, skin = scene_root.add_item("mesh"), scene_root.add_item("skin")
        mesh.set_faces(positions, faces)
        mesh.add_uv_set("map1")
        for corner, place in enumerate(places):
            mesh.set_corner_uv(corner, place)
        material = scene_root.add_item("material")
        material.set_diffuse_texture(self._paint_texture())
        mesh.add_material(material)

        add_to_stack(mesh=mesh, deformer=skin)
        for bone in self.bones:
            skin.trait("skin").add_bone(bone)
        starts = [
            bone.trait("transform").world_matrix().translation.raw()[0]
            for bone in self.bones
        ]

        # -- Each bone is strongest halfway to the next one
        middles = np.array(starts) + LENGTH / BONE_COUNT / 2
        weights = np.exp(-(((positions[:, :1] - middles) / 0.5) ** 2))
        weights[weights < 0.01] = 0.0
        weights /= weights.sum(axis=1, keepdims=True)
        skin.trait("skin").set_weights(weights)
        return mesh, skin.trait("skin")

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _paint_texture() -> str:
        """
        Paints stripes with a pale belly, to a temporary file.

        Returns:
            The path of the file.

        """
        across, down = np.meshgrid(np.linspace(0.0, 1.0, 1024), np.linspace(0.0, 1.0, 512))
        wave = np.sin(across * 60.0 + np.sin(down * 6.0 * np.pi) * 1.4)
        stripes = np.clip(wave * 3.0, 0.0, 1.0)[..., np.newaxis]
        colours = np.array([0.93, 0.55, 0.20]) * (1.0 - stripes) + np.array([0.16, 0.12, 0.14]) * stripes
        belly = np.clip(np.cos((down - 0.5) * 2.0 * np.pi) * 4.0 - 2.0, 0.0, 1.0)[..., np.newaxis]
        colours = colours * (1.0 - belly) + np.array([0.95, 0.90, 0.80]) * belly
        pixels = np.ascontiguousarray((colours * 255.0).astype(np.uint8))

        path = os.path.join(tempfile.mkdtemp(prefix="skinned_alive_clips_"), "stripes.png")
        QtGui.QImage(pixels.tobytes(), 1024, 512, 1024 * 3, QtGui.QImage.Format_RGB888).save(path)
        return path

    # ------------------------------------------------------------------------------------------------------------------
    def _build_transforms(self) -> list[Any]:
        """
        Makes a transform with two below it.

        Returns:
            The transforms, with the top one first.

        """
        transforms = []
        for position in ([-0.45, -0.1, 0.0], [0.75, 0.25, 0.0], [0.5, -0.45, 0.3]):
            transform = self.app.scene().add_item("transform")
            if transforms:
                transforms[0].add_child(transform)
            transform.set_position(position)
            transforms.append(transform)
        return transforms

    # ------------------------------------------------------------------------------------------------------------------
    def film(
        self,
        canvas: Canvas,
        time: float,
        settings: dict[str, Any],
        selected_bone: int | None = None,
        bone_style: str = "ball_and_line",
        most_bones: int = 8,
        shows: str = "tail",
    ) -> None:
        """
        Puts what the viewport shows on the canvas.

        Args:
            canvas: What to draw on.
            time: The time, in seconds.
            settings: The display settings. Those which are left out are off.
            selected_bone: Which bone is selected, if any.
            bone_style: The identifier of the style of the bones.
            most_bones: How many bones a vertex can have.
            shows: "tail" or "transforms".

        """
        is_tail = shows == "tail"
        settings = {
            "mesh.surface": "mesh.shaded",
            "mesh.edges": None,
            "mesh.vertices": False,
            "mesh.vertex_marks": None,
            "bone.visible": False,
            "bone.opacity": 1.0,
            "grid.visible": False,
            "label_draw": False,
            "transform.visible": not is_tail,
            **settings,
        }
        with skinned_alive.undo_suspended():
            for key, value in settings.items():
                self.viewport.display_settings.set(key=key, value=value)
            for preference_id, value in (
                ("internal.viewport.bones.draw_style", bone_style),
                ("skin.influences.max", most_bones),
            ):
                if preferences.get_preference(preference_id=preference_id) != value:
                    preferences.set_preference(preference_id=preference_id, value=value)

            self.mesh.set_visibility(is_tail)
            for bone in self.bones:
                bone.set_visibility(is_tail)
            self.app.selection().select("bones", [] if selected_bone is None else [self.bones[selected_bone]])
            self._swing(turn=2.0 * np.pi * time / SECONDS)

        self.viewport.sync()
        self.viewport.navigation.frame(
            middle=(0.0, 0.0, 0.0),
            radius=1.62 if is_tail else 1.1,
            view_direction=(-0.35, -0.42, -1.0),
        )
        pixels = np.ascontiguousarray(np.asarray(self.viewport.canvas.draw()), dtype=np.uint8)
        height, width = pixels.shape[:2]
        image = QtGui.QImage(pixels.tobytes(), width, height, width * 4, QtGui.QImage.Format_RGBX8888)
        canvas.painter.drawImage(QtCore.QRectF(0, 0, WIDTH, HEIGHT), image)

    # ------------------------------------------------------------------------------------------------------------------
    def _swing(self, turn: float) -> None:
        """
        Bends the tail, and turns the transforms.

        Args:
            turn: How far through a swing it is, where 2 pi is all of it.

        """
        for index, bone in enumerate(self.bones):
            late = turn - index * 1.1
            bone.set_euler_rotation([0.0, 7.0 * np.cos(late), 9.0 * np.sin(late)])
        self.transforms[0].set_euler_rotation([0.0, 28.0 * np.sin(turn), 12.0 * np.cos(turn)])
        self.transforms[1].set_euler_rotation([35.0 * np.sin(turn), 0.0, 0.0])


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def stage() -> Stage:
    """
    Gives the stage of this process.

    Returns:
        The Stage.

    """
    return Stage()


# ----------------------------------------------------------------------------------------------------------------------
def dragged(time: float) -> float:
    """
    Gives the opacity of what is faded out and in again by a drag.

    Args:
        time: The time, in seconds.

    Returns:
        The opacity, which is the same at the end as at the start.

    """
    return 1.0 - 0.85 * (ease(time, start=1.0, length=1.0) - ease(time, start=2.4, length=1.0))


# -- The looks of a surface
# ----------------------------------------------------------------------------------------------------------------------
def surface_scene(surface: str, name: str, detail: str) -> Callable:
    """
    Makes the clip of a surface.

    Args:
        surface: The identifier of the surface.
        name: What it is called.
        detail: What to say about it.

    Returns:
        The function which draws it.

    """
    def draw(canvas: Canvas, time: float) -> None:
        """
        The tail swings, with the surface on it.

        Args:
            canvas: What to draw on.
            time: The time, in seconds.

        """
        canvas.colour = rgb(theme.VIEWPORT_STYLE)
        stage().film(canvas=canvas, time=time, settings={"mesh.surface": surface})
        canvas.caption(name=name, detail=detail)
    return draw


# ----------------------------------------------------------------------------------------------------------------------
def selected_bone_scene(surface: str, name: str, detail: str) -> Callable:
    """
    Makes the clip of a surface which shows the weights of the selected bone.

    Args:
        surface: The identifier of the surface.
        name: What it is called.
        detail: What to say about it.

    Returns:
        The function which draws it.

    """
    def draw(canvas: Canvas, time: float) -> None:
        """
        Three bones are selected in turn, while the tail swings.

        Args:
            canvas: What to draw on.
            time: The time, in seconds.

        """
        index, _ = part(time=time, length=SECONDS / 3, count=3)
        canvas.colour = rgb(theme.VIEWPORT_STYLE)
        stage().film(
            canvas=canvas,
            time=time,
            settings={"mesh.surface": surface, "bone.visible": True},
            selected_bone=index + 1,
        )
        canvas.caption(name=name, detail=detail)

        # -- The only one which does not show how much weight there is
        if surface != "mesh.any_bone_weight":
            canvas.ramp()
    return draw


# ----------------------------------------------------------------------------------------------------------------------
def bone_style_scene(style: str, name: str, detail: str) -> Callable:
    """
    Makes the clip of a style of bones.

    Args:
        style: The identifier of the style.
        name: What it is called.
        detail: What to say about it.

    Returns:
        The function which draws it.

    """
    def draw(canvas: Canvas, time: float) -> None:
        """
        The tail swings with its bones in the style, one of which is selected.

        Args:
            canvas: What to draw on.
            time: The time, in seconds.

        """
        canvas.colour = rgb(theme.VIEWPORT_STYLE)
        stage().film(
            canvas=canvas,
            time=time,
            settings={"bone.visible": True},
            selected_bone=2,
            bone_style=style,
        )
        canvas.caption(name=name, detail=detail)
    return draw


for identifier, (label, about) in PLAIN_SURFACES.items():
    scene(page=identifier.replace(".", "_"), seconds=SECONDS, domain="selection", fade=0.0)(
        surface_scene(surface=identifier, name=label, detail=about),
    )
for identifier, (label, about) in SELECTED_BONE_SURFACES.items():
    scene(page=identifier.replace(".", "_"), seconds=SECONDS, domain="selection", fade=0.0)(
        selected_bone_scene(surface=identifier, name=label, detail=about),
    )
for identifier, (label, about) in BONE_STYLES.items():
    scene(page=f"bone_style_{identifier}", seconds=SECONDS, domain="selection", fade=0.0)(
        bone_style_scene(style=identifier, name=label, detail=about),
    )


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mesh_layer_mask", seconds=SECONDS, domain="selection", fade=0.0)
def layer_mask(canvas: Canvas, time: float) -> None:
    """
    The mask of a layer goes along the tail and back.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    skin = stage().skin
    if not skin.has_layer(layer_name="Fix"):
        skin.add_layer(layer_name="Fix", layer_type=skin.layer_types()[0])
    along = np.repeat(np.linspace(0.0, 1.0, ALONG), AROUND)
    edge = 0.5 - 0.42 * np.cos(2.0 * np.pi * time / SECONDS)

    # -- Only this clip has the layer, and the others show the base one
    with skinned_alive.undo_suspended():
        skin.set_active_layer("Fix")
        skin.edit_layer_mask(
            vertices=np.arange(len(along)),
            values=np.clip((edge - along) * 5.0 + 0.5, 0.0, 1.0),
        )
        canvas.colour = rgb(theme.VIEWPORT_STYLE)
        stage().film(canvas=canvas, time=time, settings={"mesh.surface": "mesh.layer_mask"})
        skin.set_active_layer(None)
    canvas.caption(name="Layer Mask", detail="white where the active layer shows, black where it is hidden")


# -- What is drawn as well
# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mesh_polygon_edges", seconds=SECONDS, domain="selection", fade=0.0)
def polygon_edges(canvas: Canvas, time: float) -> None:
    """
    The edges fade out and in again.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    opacity = dragged(time=time)
    canvas.colour = rgb(theme.VIEWPORT_CONTENT)
    stage().film(
        canvas=canvas,
        time=time,
        settings={"mesh.edges": "mesh.polygon_edges", "mesh.edges.opacity": opacity},
    )
    canvas.caption(name="Wireframe over the surface", detail=f"at {opacity:.0%}")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mesh_vertices", seconds=SECONDS, domain="selection", fade=0.0)
def vertices(canvas: Canvas, time: float) -> None:
    """
    The vertices fade out and in again.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    opacity = dragged(time=time)
    canvas.colour = rgb(theme.VIEWPORT_CONTENT)
    stage().film(
        canvas=canvas,
        time=time,
        settings={"mesh.vertices": True, "mesh.vertices.opacity": opacity},
    )
    canvas.caption(name="Vertices", detail=f"at {opacity:.0%}")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="mesh_bones_per_vertex", seconds=SECONDS, domain="selection", fade=0.0)
def bones_per_vertex(canvas: Canvas, time: float) -> None:
    """
    The limit goes from three bones to two, and some vertices are then over it.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, _ = part(time=time, length=SECONDS / 2, count=2)
    limit = 3 - index
    canvas.colour = rgb(theme.VIEWPORT_CONTENT)
    stage().film(
        canvas=canvas,
        time=time,
        settings={
            "mesh.vertices": True,
            "mesh.vertices.opacity": 1.0,
            "mesh.vertex_marks": "mesh.bones_per_vertex",
        },
        most_bones=limit,
    )
    canvas.caption(name="Vertices over the bone limit", detail=f"with a limit of {limit}")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="viewport_bones", seconds=SECONDS, domain="selection", fade=0.0)
def bones(canvas: Canvas, time: float) -> None:
    """
    The bones fade out and in again.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    opacity = dragged(time=time)
    canvas.colour = rgb(theme.VIEWPORT_CONTENT)
    stage().film(
        canvas=canvas,
        time=time,
        settings={"bone.visible": True, "bone.opacity": opacity},
        bone_style="octahedron",
    )
    canvas.caption(name="Bones", detail=f"at {opacity:.0%}")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="viewport_transforms", seconds=SECONDS, domain="selection", fade=0.0)
def transforms(canvas: Canvas, time: float) -> None:
    """
    A transform turns with two below it, and they fade out and in again.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    opacity = dragged(time=time)
    canvas.colour = rgb(theme.VIEWPORT_CONTENT)
    stage().film(canvas=canvas, time=time, settings={"transform.opacity": opacity}, shows="transforms")
    canvas.caption(name="Transforms", detail=f"at {opacity:.0%}")


# ----------------------------------------------------------------------------------------------------------------------
@scene(page="viewport_grid", seconds=SECONDS, domain="selection", fade=0.0)
def grid(canvas: Canvas, time: float) -> None:
    """
    The grid is there, and then it is not.

    Args:
        canvas: What to draw on.
        time: The time, in seconds.

    """
    index, _ = part(time=time, length=SECONDS / 2, count=2)
    canvas.colour = rgb(theme.VIEWPORT_CONTENT)
    stage().film(canvas=canvas, time=time, settings={"grid.visible": index == 0})
    canvas.caption(name="Grid", detail=("shown", "hidden")[index])
