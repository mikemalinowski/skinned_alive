"""
The core of Skinned Alive, with no GUI. It holds together the scene, the
tools, the shortcuts and the viewports, so that a script, a test or a Qt
window all drive the same thing:

    app = App()
    app.open("character.sa")
    app.handle_key("q")
    app.save("character.sa")

Every file is opened and saved through the App, as it owns the undo history
along with the scene. The history is shared by the whole process, so there
is one App per process.

A Qt window creates one App, gives it canvases to draw into, puts each
tool's ui() in a panel, and passes key presses to handle_key.
"""
import logging
import os
from collections.abc import Callable
from typing import Any

import signalling

from ..core import history
from ..core.item import Item
from ..core.scene import Scene
from ..core.selection import Selection
from ..extensions.domains.base import Domain, domain_factory
from ..extensions.libraries.base import LibraryNotFoundError, library
from ..extensions.tools.base import Tool, tool_factory
from ..extensions.translators.base import Translator, translator_factory
from ..viewport.viewport import Viewport
from . import _log, _shortcuts
from ._messages import Message, MessageKind

log = logging.getLogger(__name__)

# -- The transform layer every new scene starts with, above the bind transforms
OFFSET_LAYER = "Offset"


# ----------------------------------------------------------------------------------------------------------------------
class _LoadFailed(Exception):
    """
    Raised inside the load chunk when a translator returns False, so that
    whatever it added is rolled back.
    """


# ----------------------------------------------------------------------------------------------------------------------
class App:
    """
    The scene, tools, shortcuts and viewports of one working session.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, scene: Scene | None = None):
        """
        Creates the shortcuts first, so that tools can register with them
        when they are created, then creates each tool once. The history
        starts empty and clean, as it belongs to this App's scene.

        Args:
            scene: The scene to start with, which is left as it is. When None, one
                is made as new does.

        """
        # -- Emitted with the new scene whenever it is replaced, such as by
        # -- open or new, so that anything holding the old one can let go
        self.scene_changed = signalling.Signal()

        # -- Emitted with the viewport, or None, when the active one changes
        self.active_viewport_changed = signalling.Signal()

        # -- Emitted with each viewport which is added, before it becomes active
        self.viewport_added = signalling.Signal()

        # -- Emitted before and after a file is written, so that a tool which only
        # -- shows the scene in some way for a while can keep that out of the file
        self.save_started = signalling.Signal()
        self.save_finished = signalling.Signal()

        # -- Emitted with a list of messages when a translator has something to
        # -- say about a file, whether or not it worked, so it can be shown
        self.translator_messages = signalling.Signal()

        # -- Emitted with each Message a tool sends to the user
        self.message_sent = signalling.Signal()

        _log.start_log_file()

        self._scene = scene if scene is not None else self._new_scene()

        # -- The file the scene was opened from or last saved to, or None
        self._filepath: str | None = None

        # -- Asks the user about unsaved changes, if there is something which can
        self._unsaved_changes_question: Callable[[], bool] | None = None

        self._viewports: list[Viewport] = []
        self._active_viewport: Viewport | None = None

        # -- Nothing from before the App existed can be undone
        self._reset_history()

        # -- Owned here rather than being a singleton, so tools register
        # -- with this App's shortcuts
        self.shortcuts = _shortcuts.Shortcuts()

        # -- Undo and redo are shortcuts like any other, so a running
        # -- interaction sees the keys before they undo anything
        self.shortcuts.register_shortcut(
            identifier="app.undo",
            callable_object=history.undo,
            default_keys=["ctrl+z"],
            label="Undo",
        )
        self.shortcuts.register_shortcut(
            identifier="app.redo",
            callable_object=history.redo,
            default_keys=["ctrl+shift+z", "ctrl+y"],
            label="Redo",
        )

        # -- What every tool and viewport does, only so that the user can find it
        self.shortcuts.declare_key(
            identifier="app.stop",
            key="escape",
            label="Give up a drag, or stop the tool",
        )
        self.shortcuts.declare_key(
            identifier="app.camera",
            key="alt",
            label="Move the camera",
            action="drag",
        )

        # -- One instance of each domain, before the tools, so that a tool can use
        # -- its domain from the moment it is created
        self._domains: dict[str, Domain] = {
            domain_type.identifier: domain_type()
            for domain_type in domain_factory().domains()
        }

        # -- One instance of each tool which won its identifier. An overridden
        # -- tool is never created, so it never registers shortcuts.
        self._tools: dict[str, Tool] = {}
        for identifier in tool_factory().identifiers():
            tool_type = tool_factory().request(identifier)
            self._tools[identifier] = tool_type(application=self)

    # -- Scene
    # ------------------------------------------------------------------------------------------------------------------
    def scene(self) -> Scene:
        """
        Gives the scene being worked on.

        Returns:
            The current scene.

        """
        return self._scene

    # ------------------------------------------------------------------------------------------------------------------
    def selection(self) -> Selection:
        """
        Gives the selection of the current scene. Tools ask for it here, so
        they never keep hold of a scene which open or new has replaced.

        Returns:
            The current scene's selection.

        """
        return self._scene.selection()

    # ------------------------------------------------------------------------------------------------------------------
    def new(self) -> None:
        """
        Replaces the scene with one which holds nothing but its transform layers:
        the bind transforms, and an empty Offset above them which is active. The
        history starts empty and clean.

        """
        self._set_scene(
            scene=self._new_scene(),
            filepath=None,
        )

    # -- Files
    # ------------------------------------------------------------------------------------------------------------------
    def filepath(self) -> str | None:
        """
        Gives the scene's own file, which is what saving again should write to.
        Only a file which holds the whole scene counts, so importing or
        exporting an FBX leaves this alone, and opening one gives a scene
        with no file.

        Returns:
            The path, or None if the scene has no file yet.

        """
        return self._filepath

    # ------------------------------------------------------------------------------------------------------------------
    def open(self, filepath: str, merge: bool = False, **kwargs) -> bool:
        """
        Loads a file using whichever translator reads its file type.

        By default the file replaces the scene, and the history starts empty
        and clean. With merge, the file is loaded into the current scene as
        one undo step instead, and the history is kept. A file with no
        transform layers of its own is given the Offset layer when it is opened.

        If the load fails, whether the translator returns False or raises,
        everything it added is rolled back, and the scene and history are
        left as they were.

        A file with vertices over the influence limit keeps its weights, and
        translator_messages says so.

        Args:
            filepath: The file to load.
            merge: When True, load into the current scene rather than
                replacing it.
            **kwargs: Passed on to the translator, such as remap_guids.

        Returns:
            True if the file was loaded.

        """
        translator: Translator | None = translator_factory().resolve_translator(filepath, "read")

        if not translator:
            self._report(messages=[f"There is no translator which reads {filepath}"])
            return False

        # -- A merge loads into the scene being worked on. Otherwise the file
        # -- gets a scene of its own, which only replaces ours if it loads.
        scene = self._scene if merge else Scene()
        camera_view = scene.camera_view()
        known = scene.all_items()

        # -- Anything raised inside the chunk rolls back everything recorded
        # -- in it, which includes every item the translator added
        try:
            with history.undo_chunk(label="Merge File" if merge else "Open File"):
                success = translator.load(
                    filepath=filepath,
                    scene=scene,
                    **kwargs
                )

                if not success:
                    raise _LoadFailed()

        except _LoadFailed:
            self._report(messages=translator.messages)
            return False

        except Exception as error:
            log.exception(f"Loading {filepath} failed")
            translator.messages.append(f"Loading {filepath} failed, so nothing was loaded: {error}")
            self._report(messages=translator.messages)
            return False

        warning = self._influence_limit_warning(scene=scene, known=known)
        self._report(messages=[*translator.messages, *([warning] if warning else [])])

        # -- A merge is one undo step in the current history. Opening starts
        # -- a new history, as the old one belongs to the scene replaced.
        if not merge:
            self._add_offset_layer(scene=scene)
            self._set_scene(
                scene=scene,
                filepath=os.path.abspath(filepath) if translator.remove_scene_dirty_flag else None,
            )
        else:
            # -- The scene is still looked at from where it was, not the file
            scene.set_camera_view(camera_view)

        return True

    # ------------------------------------------------------------------------------------------------------------------
    def save(self, filepath: str, save_only: list[Item] | None = None, **kwargs) -> bool:
        """
        Saves the scene using whichever translator writes the file type.

        A full save marks the history clean, so is_dirty is False until the
        next change, and makes this the scene's own file. That is only when
        the translator has remove_scene_dirty_flag set, as other formats do
        not hold the whole scene. Saving only some items does neither.

        The camera of the active viewport is saved with the scene, by a format
        which holds it. Moving the camera does not make the scene dirty.

        Args:
            filepath: The file to write.
            save_only: If given, only these items are saved.
            **kwargs: Passed on to the translator.

        Returns:
            True if the file was written.

        """
        translator: Translator | None = translator_factory().resolve_translator(filepath, "write")

        if not translator:
            self._report(messages=[f"There is no translator which writes {filepath}"])
            return False

        # -- Without a viewport, the scene keeps the view it was opened with
        if self._active_viewport is not None:
            self._scene.set_camera_view(self._active_viewport.navigation.view())

        self.save_started.emit()
        try:
            success = translator.save(
                filepath=filepath,
                scene=self._scene,
                save_only=save_only,
                **kwargs
            )
        finally:
            self.save_finished.emit()

        # -- Before the messages, so that whatever shows them sees the result
        if success and save_only is None and translator.remove_scene_dirty_flag:
            self._filepath = os.path.abspath(filepath)
            history.undo_stack().mark_clean()

        self._report(messages=translator.messages)

        return success

    # ------------------------------------------------------------------------------------------------------------------
    def set_unsaved_changes_question(self, question: Callable[[], bool]) -> None:
        """
        Sets what asks the user about unsaved changes, which the File menu does.

        Args:
            question: Asks, and saves if that is the answer. It gives True when
                the scene can be replaced.

        """
        self._unsaved_changes_question = question

    # ------------------------------------------------------------------------------------------------------------------
    def can_replace_scene(self) -> bool:
        """
        Says whether the scene can be replaced, asking the user first if that
        would lose unsaved changes. Neither open nor new asks, so call this
        before them when the user did not choose to lose anything.

        Returns:
            True if it can. With unsaved changes and nothing to ask the user
            with, it can not.

        """
        if not self.is_dirty():
            return True
        return self._unsaved_changes_question is not None and self._unsaved_changes_question()

    # ------------------------------------------------------------------------------------------------------------------
    def is_dirty(self) -> bool:
        """
        Says whether the scene has changed since it was opened, created or
        last saved in full.

        Returns:
            True if there are unsaved changes.

        """
        return history.undo_stack().is_dirty

    # ------------------------------------------------------------------------------------------------------------------
    def _new_scene(self) -> Scene:
        """
        Makes a scene which is ready to be worked in.

        Returns:
            The scene.

        """
        scene = Scene()
        self._add_offset_layer(scene=scene)
        return scene

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _add_offset_layer(scene: Scene) -> None:
        """
        Gives a scene its transform stack, with an empty layer which is active, so that
        moving things leaves the bind transforms alone. A scene which has a stack is
        left as it is. This is how a scene starts, so it is not part of the history.

        Args:
            scene: The scene.

        """
        if scene.items_with_traits("transform_stack"):
            return

        # -- A transform may have a layer of its own, which must not be taken over
        taken = {
            layer_name
            for item in scene.items_with_traits("transform")
            for layer_name in item.trait("transform").layers()
        }
        layer_name = OFFSET_LAYER
        number = 1
        while layer_name in taken:
            number += 1
            layer_name = f"{OFFSET_LAYER} {number}"

        with history.undo_suspended():
            stack = scene.add_item("transform_stack")
            stack.set_name("transform_stack")
            stack.add_layer(layer_name)
            stack.set_active_layer(layer_name)

    # ------------------------------------------------------------------------------------------------------------------
    def _set_scene(self, scene: Scene, filepath: str | None) -> None:
        """
        Swaps the scene and starts a new history. Interactions end first,
        as they may hold items from the old scene. The scene is swapped
        before the viewports are told, so anything they cause which asks
        for app.scene() gets the new one.

        Args:
            scene: The scene to work on from now on.
            filepath: The scene's own file, or None if it has none.

        """
        for viewport in self._viewports:
            viewport.end_interaction()

        self._scene = scene
        self._filepath = filepath
        self._reset_history()

        for viewport in self._viewports:
            viewport.set_scene(scene=scene)

        self.scene_changed.emit(scene)

        # -- Last, as it draws the scene to see how large it is, and by now nothing
        # -- holds on to the old one
        for viewport in self._viewports:
            viewport.reset_view()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _reset_history() -> None:
        """
        Empties the undo history and marks it clean. The history belongs to
        a scene, so it starts again whenever the scene is replaced.

        """
        history.undo_stack().clear()
        history.undo_stack().mark_clean()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _influence_limit_warning(scene: Scene, known: list[Item]) -> str:
        """
        Says so when what was loaded has vertices with too many bones.

        Args:
            scene: The scene it was loaded into.
            known: The items which were there before.

        Returns:
            The warning, or an empty string if there is nothing to say.

        """
        # -- A file can still be opened with the library disabled
        try:
            skinning = library("skinning")
        except LibraryNotFoundError:
            return ""
        return skinning.influence_limit_warning(scene=scene, known=known)

    # ------------------------------------------------------------------------------------------------------------------
    def _report(self, messages: list[str]) -> None:
        """
        Prints and logs messages about a file, and emits translator_messages, if
        there are any.

        Args:
            messages: The messages.

        """
        if messages:
            print("\n".join(messages))
            for message in messages:
                log.info(message, extra={"source": "translator"})
            self.translator_messages.emit(list(messages))

    # -- Messages
    # ------------------------------------------------------------------------------------------------------------------
    def send_message(
        self,
        text: str,
        kind: MessageKind = MessageKind.SUCCESS,
        source: str = "",
        in_view: bool = True,
    ) -> None:
        """
        Says something to the user, such as why a tool refused to do something.
        It is written to the log, and shown for a while over every viewport. A
        tool has a send_message of its own, which fills in the source.

        Args:
            text: What to say, as a sentence with no full stop.
            kind: What it is about, which decides how it is shown.
            source: What says it, such as the identifier of a tool.
            in_view: False to only log it, such as when the user can already
                see that it worked.

        """
        message = Message(
            text=text,
            kind=kind,
            source=source,
            in_view=in_view,
        )
        log.log(
            logging.WARNING if kind is MessageKind.REFUSAL else logging.INFO,
            "%s",
            text,
            extra={"source": source or "app"},
        )
        self.message_sent.emit(message)

        if in_view:
            for viewport in self._viewports:
                viewport.message_sent.emit(message)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def log_path() -> str | None:
        """
        Gives the log file of this session, which has every message along with
        any errors.

        Returns:
            The path, or None if it could not be made.

        """
        return _log.log_path()

    # -- Domains
    # ------------------------------------------------------------------------------------------------------------------
    def domain(self, identifier: str) -> Domain | None:
        """
        Gives the domain with this identifier.

        Args:
            identifier: The domain's identifier, such as "skinning".

        Returns:
            The domain, or None if there is no domain with that identifier.

        """
        return self._domains.get(identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def domains(self) -> list[Domain]:
        """
        Gives every domain.

        Returns:
            The domains, in the order to show them.

        """
        return list(self._domains.values())

    # -- Tools
    # ------------------------------------------------------------------------------------------------------------------
    def tool(self, identifier: str) -> Tool | None:
        """
        Gives the tool with this identifier.

        Args:
            identifier: The tool's identifier, such as "weight_brush".

        Returns:
            The tool, or None if there is no tool with that identifier.

        """
        return self._tools.get(identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def tools(self) -> list[Tool]:
        """
        Gives every tool, such as for the GUI to build its panels.

        Returns:
            The tools, in the order they were created.

        """
        return list(self._tools.values())

    # -- Viewports
    # ------------------------------------------------------------------------------------------------------------------
    def add_viewport(self, canvas: Any = None) -> Viewport:
        """
        Creates a viewport onto the current scene. The app never creates a
        window itself: the GUI makes the canvas and passes it in. The first
        viewport added becomes the active one.

        Args:
            canvas: The render canvas to draw into, such as a rendercanvas.qt
                widget. When None, the viewport makes its own window.

        Returns:
            The new viewport.

        """
        viewport = Viewport(scene=self._scene, canvas=canvas)
        self._viewports.append(viewport)
        self.viewport_added.emit(viewport)
        viewport.reset_view()

        if self._active_viewport is None:
            self.set_active_viewport(viewport=viewport)
        return viewport

    # ------------------------------------------------------------------------------------------------------------------
    def remove_viewport(self, viewport: Viewport) -> None:
        """
        Closes a viewport and stops tracking it. Closing ends any
        interaction running in it, destroys its drawables and disconnects it
        from the scene. The GUI still owns and destroys the canvas.

        Args:
            viewport: The viewport to remove.

        """
        viewport.close()
        self._viewports.remove(viewport)

        if viewport is self._active_viewport:
            self.set_active_viewport(viewport=self._viewports[0] if self._viewports else None)

    # ------------------------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """
        Closes every viewport, such as when the main window closes. The App
        can still be used afterwards, and new viewports added.

        """
        for viewport in list(self._viewports):
            self.remove_viewport(viewport=viewport)

    # ------------------------------------------------------------------------------------------------------------------
    def viewports(self) -> list[Viewport]:
        """
        Gives every viewport.

        Returns:
            The viewports, in the order they were added.

        """
        return list(self._viewports)

    # ------------------------------------------------------------------------------------------------------------------
    def active_viewport(self) -> Viewport | None:
        """
        Gives the viewport which tools and shortcuts act in: the one the user
        last worked in.

        Returns:
            The active viewport, or None if there are none.

        """
        return self._active_viewport

    # ------------------------------------------------------------------------------------------------------------------
    def set_active_viewport(self, viewport: Viewport | None) -> None:
        """
        Makes a viewport the active one. The GUI calls this when a viewport
        takes focus.

        Args:
            viewport: The viewport to make active, or None.

        """
        if viewport is self._active_viewport:
            return

        self._active_viewport = viewport
        self.active_viewport_changed.emit(viewport)

    # -- Input
    # ------------------------------------------------------------------------------------------------------------------
    def handle_key(self, key: str) -> bool:
        """
        Handles a key press. The interaction running in the active viewport
        sees the key first, such as Esc ending a brush. Only if it does not
        handle the key is the key looked up in the shortcuts.

        Args:
            key: The key in canonical form, such as "b" or "ctrl+shift+z".
                The GUI converts its key events to this form.

        Returns:
            True if something handled the key.

        """
        viewport = self._active_viewport

        # -- Gives True when the running interaction's key_down handler used
        # -- the key
        if viewport is not None and viewport.handle_interaction_key(key=key):
            return True

        callable_object = self.shortcuts.get_registered_callable(shortcut_key=key)
        if callable_object is None:
            return False

        callable_object()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def handle_key_up(self, key: str) -> None:
        """
        Tells the interaction running in each viewport that a key was let go of, as
        another viewport may have become the active one while it was held.

        Args:
            key: The key in the form which handle_key was given.

        """
        for viewport in self.viewports():
            viewport.handle_interaction_key_up(key=key)
