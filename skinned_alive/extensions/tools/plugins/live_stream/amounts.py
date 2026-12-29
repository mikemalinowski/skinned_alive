"""
Sets the amounts of blendshape targets as they are in Maya or Blender.
"""
from collections.abc import Mapping, Sequence
from typing import Any

import skinned_alive
from skinned_alive.extensions.parameters.base import parameter_factory
from .matching import matching


# ----------------------------------------------------------------------------------------------------------------------
class StreamedAmounts:
    """
    Drives the amounts which are sent, each with a parameter of its own. What the user had
    set stays underneath, and can not be changed by accident while something arrives.

    An amount which something else already drives is left alone. A target keeps following
    what it was found for, even when it is renamed.

        amounts = StreamedAmounts()
        amounts.apply(scene=scene, sent={("body", "smile"): 0.4})      # for every pose
        amounts.keep()                                                  # at the end
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts without driving anything.

        """
        # -- {(mesh, target) as they were sent: (what drives the amount, the amount)}. A
        # -- parameter holds what drives it weakly, so this is what keeps those.
        self._driven: dict[tuple[str, str], tuple[Any, Any]] = {}

    # ------------------------------------------------------------------------------------------------------------------
    def apply(self, scene: skinned_alive.Scene, sent: Mapping[tuple[str, str], float]) -> None:
        """
        Sets the amounts. This is not part of the history.

        Args:
            scene: The scene.
            sent: The amounts, as {(mesh, target): amount}.

        """
        if not sent:
            return

        new = [
            key
            for key in sent
            if key not in self._driven
        ]
        with skinned_alive.undo_suspended():
            for key, amount in (matching_amounts(scene=scene, keys=new) if new else {}).items():
                driver = parameter_factory().request("float")(value=sent[key])
                if driver.connect(amount):
                    self._driven[key] = (driver, amount)

            for key, (driver, _) in self._driven.items():
                if key in sent:
                    driver.set(sent[key])

    # ------------------------------------------------------------------------------------------------------------------
    def keep(self, still_sent: Sequence[tuple[str, str]] = ()) -> None:
        """
        Stops driving the amounts, which keep the last value they were given. That is one
        undo step, which goes back to what the user had set.

        Args:
            still_sent: Those to go on driving, as (mesh, target).

        """
        ended = {
            key: self._driven.pop(key)
            for key in list(self._driven)
            if key not in still_sent
        }
        if not ended:
            return

        with skinned_alive.undo_chunk("Keep streamed blendshape amounts"):
            for driver, amount in ended.values():
                # -- A script may have given it another driver, which it then keeps
                if amount.driving_parameter() is driver:
                    driver.disconnect()
                    amount.set(driver.get())

    # ------------------------------------------------------------------------------------------------------------------
    def forget(self) -> None:
        """
        Stops driving the amounts, which go back to what the user had set.

        """
        driven, self._driven = self._driven, {}
        for driver, _ in driven.values():
            driver.disconnect()


# ----------------------------------------------------------------------------------------------------------------------
def matching_amounts(scene: skinned_alive.Scene, keys: Sequence[tuple[str, str]]) -> dict[tuple[str, str], Any]:
    """
    Finds the amounts of blendshape targets, by the name of the mesh and of the target.

    Args:
        scene: The scene.
        keys: What was sent, as (mesh, target).

    Returns:
        {(mesh, target): the parameter of the amount}, without those the scene does not
        have.

    """
    # -- The targets of every blendshape on each mesh, in the order they are evaluated
    targets_by_mesh = {}
    for mesh in scene.items_with_traits("mesh"):
        targets = [
            (target_name, blendshape.amount_parameter(target_name=target_name))
            for blendshape in _blendshapes(mesh=mesh)
            for target_name in blendshape.targets()
        ]
        if targets:
            targets_by_mesh.setdefault(mesh.name(), targets)

    mesh_names = dict.fromkeys(
        mesh_name
        for mesh_name, _ in keys
    )
    found = {}
    for mesh_name, targets in matching(names=mesh_names, candidates=targets_by_mesh.items()).items():
        target_names = [
            target_name
            for sent_mesh_name, target_name in keys
            if sent_mesh_name == mesh_name
        ]
        for target_name, amount in matching(names=target_names, candidates=targets).items():
            found[mesh_name, target_name] = amount
    return found


# ----------------------------------------------------------------------------------------------------------------------
def _blendshapes(mesh: skinned_alive.Item) -> list[Any]:
    """
    Gives the blendshapes of a mesh.

    Args:
        mesh: The mesh item.

    Returns:
        The blendshape traits, in the order they are evaluated.

    """
    return [
        deformer.trait("blendshape")
        for child in mesh.children()
        if child.has_trait("deformer_stack")
        for deformer in child.deformers()
        if deformer.has_trait("blendshape")
    ]
