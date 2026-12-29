# -- The version is only written here. pyproject.toml reads it, so keep it a plain string.
__version__ = "0.1.0"

# -- Expose the undo stack so plugin developers can easily
# -- integrate undo into their methods.
from .core.history import (
    redo,
    undo,
    undo_chunk,
    undo_stack,
    undo_suspended,
    undoable,
    IgnoreUndo,
    UndoError,
)

# -- The maths shared by the model and the viewport, in numpy
from . import lib

from .core.item import Item
from .core.scene import Scene
from .core.selection import SelectionModifier

from .extensions.libraries.base import Library, LibraryNotFoundError, library
from .extensions.domains.base import Domain
from .extensions.traits.base import ItemTrait
from .extensions.drawables.base import Drawable
from .extensions.translators.base import Translator
from .extensions.selectors.base import SelectionType
from .extensions.tools.base import Tool
from .extensions.panels.base import Panel, Placement
from .extensions.hud.base import HudElement, HudPointerEvent
from .extensions.parameters.base import Parameter
from .extensions.preference_widgets.base import PreferenceWidget
from .extensions.preference_widgets.base import get_preference_widget

from . import application
from .application import App, Message, MessageKind
from . import viewport
from . import preferences
from .preferences import Preferences
from . import resources

from .ui.widgets.main_window import SkinnedAliveWidget, SkinnedAliveWindow
