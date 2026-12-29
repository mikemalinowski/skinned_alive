"""
Gives a mesh its first weights, or binds a skinned one again.
"""
import functools
import logging
import weakref
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import signalling
from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.extensions.selectors.base import selection_type_factory
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme
from . import settings, solve
from .drawing import VoxelDrawing
from .job import Cancelled, Job
from .window import CreateSkinWindow

log = logging.getLogger(__name__)

# -- How often a solve in the background is looked at, in milliseconds
POLL_INTERVAL = 50

STEP_LABEL = "Create skin"

# -- The undo steps which only change what is selected
SELECTION_LABELS = ("Change selection", "Clear selection")


# ----------------------------------------------------------------------------------------------------------------------
class _Running(NamedTuple):
    """
    What is being solved in the background, and what to do with it.
    """
    job: Job
    mesh: Any
    method: str

    # -- The columns of the weights. None when only the voxels were asked for.
    joints: list | None

    # -- Whether it replaces the last solve, the alpha it was given, and how many edits
    # -- there had been when it began
    replaces: bool
    alpha: float
    edits: int


# ----------------------------------------------------------------------------------------------------------------------
class CreateSkinTool(skinned_alive.Tool):
    """
    Solves in the background from copies of what it needs, and only touches the scene
    once the weights are ready. The window has the settings, and the buttons use them too.
    """
    identifier = "create_skin"
    required_libraries = ["transforms", "skinning", "surface_sampling"]
    label = "Create Skin"
    expose_to_domains = ["creation"]
    order = 60

    preferences = settings.PREFERENCES

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with nothing solved.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- Emitted when a solve starts, gets further and ends, and when the voxels are
        # -- shown or hidden
        self.changed = signalling.Signal()

        self._running: _Running | None = None
        self._timer: QtCore.QTimer | None = None
        self._window: CreateSkinWindow | None = None
        self._source: weakref.ref | None = None

        # -- The slow part of the last voxel solve, which may be large
        self._cache: solve.VoxelCache | None = None
        self._shows_voxels = False
        self._drawing = VoxelDrawing()

        # -- The bind pose while the voxels are shown, which must not be saved
        self._bind_pose: Any = None
        application.save_started.connect(self._on_save_started)
        application.save_finished.connect(self._on_save_finished)

        # -- How many edits there have been, and how many there were just after the last
        # -- solve. While they are the same it can be replaced. Selecting is not an edit.
        self._edits = 0
        self._solved: tuple | None = None
        self._history = (0, 0)
        _watch_history(tool=self)
        application.scene_changed.connect(self._on_scene_changed)
        application.active_viewport_changed.connect(self._update_drawing)

    # -- What is solved
    # ------------------------------------------------------------------------------------------------------------------
    def meshes(self) -> list:
        """
        Gives the meshes which can be given a skin.

        Returns:
            Every mesh, with the ones the user most likely means first: those with
            selected vertices, those which are selected, and those with no skin.

        """
        selection = self.application().selection()
        has_vertices = selection.get("vertices")
        selected = skinned_alive.library("transforms").selected_items(selection=selection)
        skinning = skinned_alive.library("skinning")

        def rank(mesh: Any) -> int:
            """
            Says how likely a mesh is.

            Args:
                mesh: The mesh item.

            Returns:
                A number, where the lowest is the likeliest.

            """
            if mesh in has_vertices:
                return 0
            if mesh in selected:
                return 1
            return 3 if skinning.skins_on_mesh(mesh=mesh) else 2

        return sorted(self.application().scene().items_with_traits(["mesh", "transform"]), key=rank)

    # ------------------------------------------------------------------------------------------------------------------
    def joints(self) -> list:
        """
        Gives the bones which are given weight.

        Returns:
            The selected bones, or every bone when there are none.

        """
        selected = self.application().selection().items("bones")
        return selected or self.application().scene().items_with_traits(["bone", "transform"])

    # ------------------------------------------------------------------------------------------------------------------
    def source(self) -> Any:
        """
        Gives the mesh to copy from.

        Returns:
            The mesh item, or None when none has been chosen or it has been deleted.

        """
        mesh = self._source() if self._source is not None else None
        if mesh is None or self.application().scene().find_item(mesh.guid()) is not mesh:
            return None
        return mesh

    # ------------------------------------------------------------------------------------------------------------------
    def set_source(self, mesh: Any) -> None:
        """
        Chooses the mesh to copy from.

        Args:
            mesh: The mesh item, or None.

        """
        self._source = weakref.ref(mesh) if mesh is not None else None

    # ------------------------------------------------------------------------------------------------------------------
    def problem(self, mesh: Any) -> str:
        """
        Says why a mesh can not be solved with the settings as they are.

        Args:
            mesh: The mesh item, or None.

        Returns:
            The reason, or empty when it can be.

        """
        if mesh is None:
            return "There is no mesh to give a skin"
        positions = skinned_alive.library("skinning").rest_positions(mesh=mesh)
        if not len(positions):
            return "That mesh has no vertices"
        if any(map(_has_locks, skinned_alive.library("skinning").skins_on_mesh(mesh=mesh))):
            return "Unlock all of the weights of that mesh first, as they would all be replaced"

        method = preferences.get_preference(preference_id=settings.METHOD)
        if method == "copy_from_mesh":
            return self._source_problem(mesh=mesh)
        if not self.joints():
            return "There are no bones to bind it to"
        if method == "geodesic_voxel":
            return self._voxel_problem(mesh=mesh)
        return ""

    # -- Solving
    # ------------------------------------------------------------------------------------------------------------------
    def solve(self, mesh: Any, replaces: bool = False) -> bool:
        """
        Starts to solve a mesh in the background.

        Args:
            mesh: The mesh item.
            replaces: Whether to put the scene back to before the last solve first, once
                this one is ready.

        Returns:
            True if it started.

        """
        problem = "Something is being solved already" if self.is_solving() else self.problem(mesh=mesh)
        if problem:
            self._refuse(text=problem)
            return False

        method = preferences.get_preference(preference_id=settings.METHOD)
        alpha = preferences.get_preference(preference_id=settings.ALPHA)
        if method == "copy_from_mesh":
            joints, function = self._copy_function(mesh=mesh)
        else:
            joints = self.joints()
            shape = self._shape(mesh=mesh, joints=joints)
            if method == "linear_distance":
                function = functools.partial(
                    solve.linear_distance,
                    shape,
                    preferences.get_preference(preference_id=settings.FALLOFF),
                )
            else:
                function = functools.partial(
                    solve.geodesic_voxel,
                    shape,
                    int(preferences.get_preference(preference_id=settings.RESOLUTION)),
                    alpha,
                    self._cache,
                )
        self._start(
            function=function,
            mesh=mesh,
            method=method,
            joints=joints,
            replaces=replaces,
            alpha=alpha,
        )
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def solve_again(self, *args: Any) -> bool:
        """
        Replaces the last solve, with the settings and the selected bones as they are now.

        Args:
            *args: Whatever a button passes, which is not used.

        Returns:
            True if it started.

        """
        if not self.can_solve_again():
            self._refuse(text="Create a skin first. It can be solved again until something else changes")
            return False
        return self.solve(mesh=self._solved[0](), replaces=True)

    # ------------------------------------------------------------------------------------------------------------------
    def can_solve_again(self) -> bool:
        """
        Says whether the last thing which was done to the scene was a solve.

        Returns:
            True if it was. Selecting something else makes no difference.

        """
        if self._solved is None or self._solved[0]() is None or self._solved[2] != self._edits:
            return False

        # -- The history only goes back so far, so selecting enough can push it out
        return STEP_LABEL in skinned_alive.undo_stack().undo_labels

    # ------------------------------------------------------------------------------------------------------------------
    def follow_alpha(self) -> None:
        """
        Solves again if alpha is not what the last voxel solve was given, which is quick
        as the slow part has been kept.

        """
        alpha = preferences.get_preference(preference_id=settings.ALPHA)
        is_voxel = preferences.get_preference(preference_id=settings.METHOD) == "geodesic_voxel"
        if is_voxel and not self.is_solving() and self.can_solve_again() and self._solved[1] not in (None, alpha):
            self.solve_again()

    # ------------------------------------------------------------------------------------------------------------------
    def is_solving(self) -> bool:
        """
        Says whether something is being solved.

        Returns:
            True if it is.

        """
        return self._running is not None

    # ------------------------------------------------------------------------------------------------------------------
    def progress(self) -> float:
        """
        Gives how much of the solve is done.

        Returns:
            From 0 to 1.

        """
        return self._running.job.progress if self._running is not None else 0.0

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self, *args: Any) -> None:
        """
        Stops solving. The scene has not been changed yet.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self._running is None:
            return
        self._running.job.cancel()
        self._running = None
        self._stop_timer()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def wait(self) -> None:
        """
        Waits for the solve and then uses it, for a script which has nothing else to do.

        """
        while self._running is not None:
            self._running.job.wait()
            self._poll()

    # -- Voxels
    # ------------------------------------------------------------------------------------------------------------------
    def shows_voxels(self) -> bool:
        """
        Says whether the voxels are shown.

        Returns:
            True if they are, or will be once they are ready.

        """
        return self._shows_voxels

    # ------------------------------------------------------------------------------------------------------------------
    def toggle_voxels(self, *args: Any) -> None:
        """
        Shows or hides the voxels of the last solve, or of the mesh which would be solved.
        The bind pose is shown along with them, as that is what they fill.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self._shows_voxels:
            self._shows_voxels = False
            self._leave_bind_pose()
            self._update_drawing()
            self.changed.emit()
            return

        mesh = self._chosen_mesh()
        problem = "There is no mesh to show the voxels of" if mesh is None else self._voxel_problem(mesh=mesh)
        if not problem:
            problem = self._enter_bind_pose()
        if problem:
            self._refuse(text=problem)
            return

        self._shows_voxels = True
        if not self.is_solving():
            self._start(
                function=functools.partial(
                    solve.voxel_grid,
                    self._shape(mesh=mesh, joints=[]),
                    int(preferences.get_preference(preference_id=settings.RESOLUTION)),
                    self._cache,
                ),
                mesh=mesh,
                method="geodesic_voxel",
                joints=None,
                replaces=False,
                alpha=0.0,
            )
        self.changed.emit()

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def show_window(self, *args: Any) -> None:
        """
        Opens the window with the settings.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self._window is None:
            self._window = CreateSkinWindow(tool=self, parent=QtWidgets.QApplication.activeWindow())
            self._window.destroyed.connect(self._on_window_destroyed)
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()

    # ------------------------------------------------------------------------------------------------------------------
    def window_closed(self) -> None:
        """
        Stops solving, and drops what is kept to solve quickly unless it is shown. The
        window calls this.

        """
        self.cancel()
        if not self._shows_voxels:
            self._cache = None

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Skin", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "create_skin")
        for label, icon, tool_tip, operation in (
            (
                "Create Skin",
                "skin_create",
                "Choose a mesh and how to bind it to the selected bones, or to every\n"
                "bone when none are selected, as they are in the bind pose",
                self.show_window,
            ),
            (
                "Solve Again",
                "skin_solve_again",
                "Replace the last solve, with the bones which are selected now",
                self._solve_again_in_window,
            ),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(operation)
            container.add_widget(button, label=label)

        show = library.ColourButton(
            label="Show Voxels",
            colour=colour,
            icon_path=resources.icon("voxels"),
            tool_tip="Show the cells which Geodesic Voxel measures through, blue on the\n"
                     "surface and red inside. Limbs which are joined need a higher\n"
                     "resolution",
            is_switch=True,
        )
        show.setProperty("skinned_alive_tooltip", "create_skin_voxels")
        show.clicked.connect(self.toggle_voxels)
        show.follow(is_active=self.shows_voxels, changed=self.changed)
        container.add_widget(show, label="Show Voxels")
        return container

    # -- Gathering
    # ------------------------------------------------------------------------------------------------------------------
    def _chosen_mesh(self) -> Any:
        """
        Gives the mesh which the window has, or else which it would start with.

        Returns:
            The mesh item, or None when there are none.

        """
        if self._window is not None and self._window.isVisible():
            return self._window.mesh()
        if self.can_solve_again():
            return self._solved[0]()
        return next(iter(self.meshes()), None)

    # ------------------------------------------------------------------------------------------------------------------
    def _source_problem(self, mesh: Any) -> str:
        """
        Says why the mesh to copy from can not be used.

        Args:
            mesh: The mesh which gets the weights.

        Returns:
            The reason, or empty when it can be.

        """
        source = self.source()
        if source is None:
            return "Choose a mesh to copy from"
        if source is mesh:
            return "Choose another mesh to copy from"
        skins = skinned_alive.library("skinning").skins_on_mesh(mesh=source)
        if not skins or not skins[0].resolved_weights_array().any():
            return "The mesh to copy from has no weights"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _voxel_problem(mesh: Any) -> str:
        """
        Says why a mesh can not be filled with voxels.

        Args:
            mesh: The mesh item.

        Returns:
            The reason, or empty when it can be.

        """
        positions = skinned_alive.library("skinning").rest_positions(mesh=mesh)
        if not len(positions) or not np.ptp(positions, axis=0).any():
            return "That mesh has no size"
        if not len(_outward_triangles(mesh=mesh)):
            return "That mesh has no faces, so use another method"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _shape(mesh: Any, joints: list) -> solve.Shape:
        """
        Copies what is needed to solve a mesh.

        Args:
            mesh: The mesh item.
            joints: The bones.

        Returns:
            The shape.

        """
        return solve.Shape(
            positions=skinned_alive.library("skinning").rest_positions(mesh=mesh),
            triangles=_outward_triangles(mesh=mesh),
            segments=[
                _segments(bone=bone)
                for bone in joints
            ],
            limit=max(1, int(preferences.get_preference(preference_id="skin.influences.max"))),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _copy_function(self, mesh: Any) -> tuple[list, Callable]:
        """
        Copies what is needed to take the weights of another mesh.

        Args:
            mesh: The mesh which gets the weights.

        Returns:
            The bones of the other mesh, and what works out the weights.

        """
        skinning = skinned_alive.library("skinning")
        sampling = skinned_alive.library("surface_sampling")
        source_mesh = self.source()
        source = sampling.mesh_source(mesh=source_mesh)
        joints, rows = skinning.resolved_rows(
            skin=skinning.skins_on_mesh(mesh=source_mesh)[0],
            vertices=np.arange(len(source.positions)),
        )
        is_used = rows.any(axis=0)
        joints = [
            bone
            for bone, used in zip(joints, is_used)
            if used
        ]
        normals = None
        if preferences.get_preference(preference_id=settings.SKIP_BACK_FACES):
            normals = sampling.vertex_normals(source=sampling.mesh_source(mesh=mesh))
        return joints, functools.partial(
            _copied,
            self._shape(mesh=mesh, joints=joints),
            sampling.sample,
            source,
            rows[:, is_used],
            normals,
            preferences.get_preference(preference_id=settings.MAX_DISTANCE),
        )

    # -- The background
    # ------------------------------------------------------------------------------------------------------------------
    def _start(
        self,
        function: Callable,
        mesh: Any,
        method: str,
        joints: list | None,
        replaces: bool,
        alpha: float,
    ) -> None:
        """
        Runs something in the background, and looks at it from time to time.

        Args:
            function: Given something to call with how much is done, gives the result.
            mesh: The mesh item.
            method: The method.
            joints: The columns of the weights, or None for only the voxels.
            replaces: Whether it replaces the last solve.
            alpha: The alpha it was given.

        """
        self._running = _Running(
            job=Job(function=function),
            mesh=mesh,
            method=method,
            joints=joints,
            replaces=replaces,
            alpha=alpha,
            edits=self._edits,
        )
        self._timer = QtCore.QTimer()
        self._timer.setInterval(POLL_INTERVAL)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _stop_timer(self) -> None:
        """
        Stops looking at the background.

        """
        if self._timer is not None:
            self._timer.stop()
            self._timer.deleteLater()
            self._timer = None

    # ------------------------------------------------------------------------------------------------------------------
    def _poll(self) -> None:
        """
        Uses the result once it is ready.

        """
        running = self._running
        if running is None or not running.job.is_done():
            self.changed.emit()
            return

        self._running = None
        self._stop_timer()
        error = running.job.error
        if isinstance(error, MemoryError):
            self._refuse(text="There is not enough memory for that, so lower the resolution")
        elif error is not None and not isinstance(error, Cancelled):
            log.error("Solving a skin failed", exc_info=error)
            self._refuse(text="The solve failed. The log says why")
        elif error is None and running.joints is None:
            self._cache = running.job.result
        elif error is None:
            self._use(running=running)

        # -- Voxels which could not be made are not shown
        if error is not None and running.joints is None:
            self._shows_voxels = False
            self._leave_bind_pose()
        self._update_drawing()
        self.changed.emit()
        self.follow_alpha()

    # ------------------------------------------------------------------------------------------------------------------
    def _use(self, running: _Running) -> None:
        """
        Gives the mesh the weights which were worked out, in one step.

        Args:
            running: What was solved.

        """
        solved = running.job.result
        if solved.cache is not None:
            self._cache = solved.cache
        if running.edits != self._edits:
            self._refuse(text="The scene changed while the skin was being solved, so it was left alone")
            return

        # -- What the history holds was done outside of the bind pose which is shown with
        # -- the voxels
        self._leave_bind_pose()

        # -- Going back past the last solve also undoes what was selected since, so that
        # -- is put back
        selection = self.application().selection()
        selected = []
        if running.replaces:
            selected = _selected(selection=selection)
            skinned_alive.undo_stack().undo(count=skinned_alive.undo_stack().undo_labels.index(STEP_LABEL) + 1)
        with skinned_alive.undo_chunk(STEP_LABEL):
            for type_identifier, entries in selected:
                selection.select(type_identifier=type_identifier, entries=entries)
            bind_pose = skinned_alive.library("transforms").bind_pose(scene=self.application().scene())
            problem, _ = bind_pose.enter()
            if not problem:
                _bind(mesh=running.mesh, joints=running.joints, rows=solved.rows)
                bind_pose.leave()
        if self._shows_voxels:
            self._enter_bind_pose()
        if problem:
            self._refuse(text=problem)
            return
        self._solved = (
            weakref.ref(running.mesh),
            running.alpha if running.method == "geodesic_voxel" else None,
            self._edits,
        )

        count = len(running.joints)
        warnings = []
        if solved.unreached:
            warnings.append(f"{solved.unreached:,} vertices which no bone reached went to the nearest")
        if solved.far:
            warnings.append(f"{solved.far:,} past the max distance took the nearest vertex")
        text = f"Bound {running.mesh.name() or 'the mesh'} to {count} {'bone' if count == 1 else 'bones'}"
        self.send_message(**skinned_alive.library("skinning").edit_message(text=text, warnings=warnings))

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _enter_bind_pose(self) -> str:
        """
        Goes to the bind pose for as long as the voxels are shown. It is only a way of
        looking at the scene, so there is nothing to undo.

        Returns:
            Why it can not be done, or empty when it was.

        """
        bind_pose = skinned_alive.library("transforms").bind_pose(scene=self.application().scene())
        with skinned_alive.undo_suspended():
            problem, _ = bind_pose.enter()
        if not problem:
            self._bind_pose = bind_pose
        return problem

    # ------------------------------------------------------------------------------------------------------------------
    def _leave_bind_pose(self) -> None:
        """
        Puts the layers back, if the voxels have the bind pose shown.

        """
        if self._bind_pose is None:
            return
        with skinned_alive.undo_suspended():
            self._bind_pose.leave()
        self._bind_pose = None

    # ------------------------------------------------------------------------------------------------------------------
    def _on_save_started(self) -> None:
        """
        Puts the layers back for the file.

        """
        if self._bind_pose is not None:
            with skinned_alive.undo_suspended():
                self._bind_pose.leave()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_save_finished(self) -> None:
        """
        Goes back to the bind pose which is shown with the voxels.

        """
        if self._bind_pose is not None:
            with skinned_alive.undo_suspended():
                self._bind_pose.enter()

    # ------------------------------------------------------------------------------------------------------------------
    def _solve_again_in_window(self, *args: Any) -> None:
        """
        Solves again, with the window open to show how far it is.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self.solve_again():
            self.show_window()

    # ------------------------------------------------------------------------------------------------------------------
    def note_history(self, stack: Any) -> None:
        """
        Notes that something was done, undone or redone, unless it only changed what is
        selected. Saving the scene tells this too, but is none of them.

        Args:
            stack: The undo stack.

        """
        previous, self._history = self._history, (len(stack.undo_labels), len(stack.redo_labels))
        if self._history == previous and not stack.is_dirty:
            return

        # -- Undoing a step leaves it at the top of what can be redone, and anything else
        # -- leaves it at the top of what can be undone
        was_undone = self._history[1] > previous[1]
        label = stack.redo_label if was_undone else stack.undo_label
        if label not in SELECTION_LABELS:
            self._edits += 1

    # ------------------------------------------------------------------------------------------------------------------
    def _update_drawing(self, *args: Any) -> None:
        """
        Draws the voxels, if they are ready and wanted, or stops drawing them.

        Args:
            *args: Whatever a signal passes, which is not used.

        """
        if self._shows_voxels and self._cache is not None:
            self._drawing.show(viewports=self.application().viewports(), grid=self._cache.grid)
        else:
            self._drawing.hide()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Forgets everything about the last scene.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.cancel()
        self._cache, self._solved, self._source = None, None, None
        self._shows_voxels = False
        self._bind_pose = None
        self._drawing.hide()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_window_destroyed(self, *args: Any) -> None:
        """
        Forgets the window.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._window = None

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def _watch_history(tool: CreateSkinTool) -> None:
    """
    Tells a tool about every change to the undo history. The history outlives every app,
    so it must not keep the tool alive.

    Args:
        tool: The tool.

    """
    reference = weakref.ref(tool)

    def on_changed(stack: Any) -> None:
        """
        Passes it on, until the tool is gone.

        Args:
            stack: The undo stack.

        """
        alive = reference()
        if alive is None:
            stack.remove_listener(on_changed)
        else:
            alive.note_history(stack=stack)

    skinned_alive.undo_stack().add_listener(on_changed)


# ----------------------------------------------------------------------------------------------------------------------
def _selected(selection: Any) -> list[tuple[str, dict]]:
    """
    Copies everything which is selected.

    Args:
        selection: The selection.

    Returns:
        Each selection type and what it has, with the one which was changed last at the
        end, so that selecting them in turn gives the same active item.

    """
    factory = selection_type_factory()
    last_type = selection.last_type()
    return [
        (identifier, selection.get(type_identifier=identifier))
        for identifier in sorted(factory.identifiers(), key=lambda identifier: identifier == last_type)
        if not factory.is_disabled(identifier)
    ]


# ----------------------------------------------------------------------------------------------------------------------
def _has_locks(skin: Any) -> bool:
    """
    Says whether any weight of a skin is locked.

    Args:
        skin: The skin trait.

    Returns:
        True if one is.

    """
    if skin.locked_bones() or len(skin.locked_vertices()):
        return True
    return any(
        len(skin.locked_cells(bone=bone))
        for bone in skin.bones()
        if bone is not None
    )


# ----------------------------------------------------------------------------------------------------------------------
def _segments(bone: Any) -> np.ndarray:
    """
    Gives the lines from a joint to those below it, at rest. Something which is not a bone,
    such as a guide, is looked through.

    Args:
        bone: The bone.

    Returns:
        The two ends of each line, shape (N, 2, 3). One with nothing below it is one line
        with no length.

    """
    children, pending = [], list(bone.children())
    while pending:
        child = pending.pop(0)
        if child.has_trait("bone"):
            children.append(child)
        else:
            pending.extend(child.children())

    head, *ends = [
        item.trait("transform").base_world_matrix().raw()[:3, 3]
        for item in (bone, *children)
    ]
    return np.array(
        [
            (head, end)
            for end in ends or [head]
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def _outward_triangles(mesh: Any) -> np.ndarray:
    """
    Splits a mesh into triangles which face the way its normals do, as faces may be wound
    either way.

    Args:
        mesh: The mesh item.

    Returns:
        The vertices of each triangle, shape (T, 3).

    """
    mesh_data = mesh.trait("mesh").get_mesh_data()
    corners = skinned_alive.lib.types.mesh.triangulate(mesh_data=mesh_data)
    triangles = np.asarray(mesh_data.face_vertex_indices, dtype=np.int64)[corners].reshape(-1, 3)
    points = np.asarray(mesh_data.positions, dtype=np.float64).reshape(-1, 3)[triangles]
    faces = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])

    # -- A normal which has not been set is not a number
    normals = np.nan_to_num(np.asarray(mesh_data.corner_normals)[corners].reshape(-1, 3, 3)).sum(axis=1)
    is_inward = np.einsum("ij,ij->i", faces, normals) < 0.0

    # -- A mesh which is mirrored by its scale is turned inside out
    matrix = mesh.trait("transform").base_world_matrix().raw()
    is_inward ^= bool(np.linalg.det(matrix[:3, :3]) < 0.0)
    triangles[is_inward] = triangles[is_inward][:, ::-1]
    return triangles


# ----------------------------------------------------------------------------------------------------------------------
def _copied(
    shape: solve.Shape,
    sample: Callable,
    source: Any,
    source_rows: np.ndarray,
    normals: np.ndarray | None,
    max_distance: float,
    report: Callable[[float], None],
) -> solve.Solved:
    """
    Takes the weights at the closest point of another mesh.

    Args:
        shape: The mesh which gets them, and the bones of the other.
        sample: The sample of the surface_sampling library.
        source: The other mesh, prepared by that library.
        source_rows: Its weights.
        normals: The normals of the mesh which gets them, to skip back faces, or None.
        max_distance: How far to look before taking the nearest vertex instead, or 0 for
            no limit.
        report: Called with how much is done. It raises to stop.

    Returns:
        The weights.

    """
    samples = sample(source=source, points=shape.positions, normals=normals, on_progress=report)
    rows = samples.blended(rows=source_rows)
    far = np.flatnonzero(samples.distances > max_distance) if max_distance > 0.0 else np.zeros(0, dtype=np.int64)
    if len(far):
        nearest = sample(source=source, points=shape.positions[far], method="closest_vertex")
        rows[far] = nearest.blended(rows=source_rows)
    return solve.strongest(shape=shape, scores=rows)._replace(far=len(far))


# ----------------------------------------------------------------------------------------------------------------------
def _bind(mesh: Any, joints: list, rows: np.ndarray) -> None:
    """
    Gives a mesh a skin, or replaces the weights of the one it has and binds it where it is
    now.

    Args:
        mesh: The mesh item.
        joints: The bones.
        rows: The weights, one row per vertex and one column per bone.

    """
    skinning = skinned_alive.library("skinning")
    skins = skinning.skins_on_mesh(mesh=mesh)
    if skins:
        skin = skins[0]
    else:
        skin = skinning.add_skin(mesh=mesh)
    for bone in joints:
        skin.add_bone(bone=bone)

    if skins:
        skin.rebind()

        # -- The weights above the base were made for the ones which are being replaced
        for layer_name in skin.layers()[1:]:
            snapshot = skin.weights_snapshot(layer_name=layer_name)
            if snapshot.weights.any():
                skin.restore_weights(snapshot=snapshot._replace(weights=np.zeros_like(snapshot.weights)))
    skinning.write_rows(
        skin=skin,
        vertices=np.arange(len(rows)),
        bones=joints,
        rows=rows,
        layer_name=skin.base_layer,
    )
