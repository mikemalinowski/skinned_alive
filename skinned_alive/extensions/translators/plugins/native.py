import json

import skinned_alive
from skinned_alive.core import guids
from skinned_alive.core.camera_view import CameraView
from skinned_alive.extensions.traits.base import trait_factory


# ----------------------------------------------------------------------------------------------------------------------
class NativeFormatTranslator(skinned_alive.Translator):
    """
    Reads and writes the skinned alive format, which is the serialised data of
    every trait of every item, and where the scene is looked at from, as json.
    """

    identifier = "native"

    # -- This should list supported filetypes
    supported_read_filetypes: list[str] = [".sa"]
    supported_write_filetypes: list[str] = [".sa"]

    # -- Everything in the scene is in the file, so nothing is left unsaved
    remove_scene_dirty_flag = True

    # ------------------------------------------------------------------------------------------------------------------
    def load(self, filepath: str, scene: skinned_alive.Scene, remap_guids: bool = False, **kwargs) -> bool:
        """
        Reads the given file and adds its items to the scene. Nothing is added
        if the file uses a trait which is not available, or (unless remap_guids
        is given) has an item whose guid is already in the scene.

        A scene has one transform stack, so when it already has one the layers of
        the file go into that. Layers with the same name become one, which keeps
        the strength it has in the scene.

        A trait which raises while it is deserialised is not caught here, so
        that the load can be rolled back.

        Args:
            filepath: The file to read.
            scene: The scene to add the items to.
            remap_guids: If True, items whose guids are already in the scene are
                given new ones, along with every reference to them in the file.

        Returns:
            True if the items were loaded, False if nothing was added.

        """
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        # -- Check everything we can before any item is made, so that a file we
        # -- cannot load leaves the scene alone
        filedata = json.loads(text)
        item_definitions = filedata.get("items", [])

        if not self._supports_all_traits(item_definitions=item_definitions):
            return False

        # -- The layers of the file join those of the scene, so its stack is not made
        stacks = scene.items_with_traits("transform_stack")
        file_layers = []
        if stacks:
            file_layers = [
                layer
                for item_definition in item_definitions
                for layer in (item_definition["traits"].get("transform_stack") or {}).get("layers", [])
            ]
            item_definitions = self._without_stacks(item_definitions=item_definitions)

        colliding_guids = [
            item_definition["guid"]
            for item_definition in item_definitions
            if scene.find_item(guid=item_definition["guid"]) is not None
        ]

        if colliding_guids and not remap_guids:
            self.messages.append(
                f"{len(colliding_guids)} item(s) in {filepath} are already in the scene, "
                f"pass remap_guids=True to load them as new items: {', '.join(colliding_guids)}",
            )
            return False

        # -- Give the colliding items new guids. Only the guids of items defined
        # -- in the file are changed, so a reference to an item which is only in
        # -- the scene still links up to it
        if colliding_guids:
            remapped_text = self._remap_guids(
                text=text,
                guids_to_remap_guids=colliding_guids,
            )
            item_definitions = json.loads(remapped_text).get("items", [])
            if stacks:
                item_definitions = self._without_stacks(item_definitions=item_definitions)

        # -- Before the items, as they take the layers of the stack when they arrive
        if stacks:
            self._add_layers(stack=stacks[0], file_layers=file_layers)

        # -- We build our items before setting any of our trait data. This
        # -- is because we need all the guid's to exist before we ask our
        # -- traits to deserialise.
        assignable_trait_data = dict()

        for item_definition in item_definitions:
            item = scene.add_item(
                trait_types=list(item_definition["traits"].keys()),
                guid=item_definition["guid"],
            )
            assignable_trait_data[item] = item_definition["traits"]

        # -- Now we can deserialise our traits. A trait which was bound because
        # -- another requires it may have no data in the file, so it keeps its
        # -- defaults
        for item, trait_data in assignable_trait_data.items():
            for trait in item.traits():
                data = trait_data.get(trait.identifier)

                if data is None:
                    continue

                self.messages.extend(trait.deserialise(data) or [])

        # -- What was loaded was in step with the stack of the file
        if stacks:
            stacks[0].set_active_layer(stacks[0].active_layer())

        # -- A file from before the camera was saved has none
        if filedata.get("camera") is not None:
            self._load_camera(scene=scene, data=filedata["camera"])

        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _load_camera(self, scene: skinned_alive.Scene, data: dict) -> None:
        """
        Gives the scene the camera of the file. One which can not be used is left out
        with a message, as the items matter more.

        Args:
            scene: The scene.
            data: The camera read from the file.

        """
        try:
            scene.set_camera_view(CameraView.deserialise(data))
        except ValueError as error:
            self.messages.append(f"The camera in the file was not used: {error}")

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _without_stacks(item_definitions: list[dict]) -> list[dict]:
        """
        Leaves out the transform stack.

        Args:
            item_definitions: The items read from the file.

        Returns:
            The other items.

        """
        return [
            item_definition
            for item_definition in item_definitions
            if "transform_stack" not in item_definition["traits"]
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _add_layers(self, stack: skinned_alive.Item, file_layers: list[dict]) -> None:
        """
        Adds the layers which the stack of the scene does not have, above its own.

        Args:
            stack: The stack of the scene.
            file_layers: The layers of the stack in the file, lowest first.

        """
        for layer in file_layers:
            layer_name, alpha = layer["name"], float(layer["alpha"])
            if layer_name not in stack.layers():
                stack.add_layer(layer_name)
                stack.set_layer_alpha(layer_name, alpha)
            elif abs(stack.get_layer_alpha(layer_name) - alpha) > 1e-6:
                self.messages.append(
                    f"The transform layer {layer_name} is at {alpha:g} in the file, and was left at "
                    f"{stack.get_layer_alpha(layer_name):g} as it is in the scene",
                )

    # ------------------------------------------------------------------------------------------------------------------
    def save(
            self,
            filepath: str,
            scene: skinned_alive.Scene,
            save_only: list[skinned_alive.Item] | None = None,
            **kwargs,
    ) -> bool:
        """
        Writes the items of the scene to the given file, and where it is looked at
        from unless only some of the items are saved.

        Args:
            filepath: The file to write.
            scene: The scene to save.
            save_only: If given, only these items are saved. An empty list
                saves none.

        Returns:
            True once the file is written.

        """
        filedata = dict(
            items=[],
        )
        for item in scene.all_items():

            if save_only is not None and item not in save_only:
                continue

            item_definition = dict(
                guid=item.guid(),
                traits={},
            )

            for trait in item.traits():
                item_definition["traits"][trait.identifier] = trait.serialise()

            filedata["items"].append(item_definition)

        # -- Only some of the items are better seen whole when they are opened
        if save_only is None and scene.camera_view() is not None:
            filedata["camera"] = scene.camera_view().serialise()

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(json.dumps(filedata, indent=4, sort_keys=True))

        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _supports_all_traits(self, item_definitions: list[dict]) -> bool:
        """
        Checks that every trait the file uses is available, adding a message
        listing any which are not.

        Args:
            item_definitions: The items read from the file.

        Returns:
            True if every trait is available, False otherwise.

        """
        available = set(trait_factory().identifiers())

        missing = sorted(
            {
                identifier
                for item_definition in item_definitions
                for identifier in item_definition["traits"]
                if identifier not in available
            },
        )

        if missing:
            self.messages.append(f"The file uses traits which are not available: {', '.join(missing)}")
            return False

        return True

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _remap_guids(text: str, guids_to_remap_guids: list[str]) -> str:
        """
        Gives each of the given guids a new guid everywhere it appears in the
        text of the file.

        Args:
            text: The text of the file.
            guids_to_remap_guids: The guids to replace.

        Returns:
            The text with the guids replaced.

        """
        mapping = {
            guid: guids.make_guid()
            for guid in guids_to_remap_guids
        }

        # -- Only whole guids are matched, and any guid which is not being
        # -- remapped is put back as it was
        return guids.GUID_PATTERN.sub(
            lambda match: mapping.get(match.group(0), match.group(0)),
            text,
        )
