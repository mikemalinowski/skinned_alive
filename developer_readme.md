# Developer readme

This is for anyone changing Skinned Alive, and in particular for **AI instances** asked to work on it. Read it
before changing anything. [`readme.md`](readme.md) describes the application for the people who use it.

## The rules which matter most

> [!IMPORTANT]
> 1. **Put code in a plugin, not in the core.** As much as possible of what the application does belongs in
>    `skinned_alive/extensions/<kind>/plugins/`.
> 2. **Ask before changing the core.** If something can not be done without it, stop and raise it with the
>    developer *before* writing the code. Carry on only once they have said they are happy with it.
> 3. **Follow [`codestyle.md`](codestyle.md)**, and run `stylecheck.py` before you say you are done.

### What counts as the core

| Plugins: work here | Core: ask first |
| --- | --- |
| `skinned_alive/extensions/<kind>/plugins/` | `skinned_alive/core/` |
| A folder of your own in `SKINNED_ALIVE_PLUGIN_PATHS` | `skinned_alive/application/` |
| | `skinned_alive/viewport/` |
| | `skinned_alive/ui/` |
| | `skinned_alive/lib/` |
| | `skinned_alive/preferences.py`, `constants.py` and the other modules beside them |
| | `skinned_alive/extensions/<kind>/base.py`, and anything else in `extensions` outside a `plugins` folder |

The last row is easy to miss. The base classes are in the `extensions` folder, but every plugin of that kind
depends on them, studio plugins included. Changing one is a core change.

A request to add a feature is not permission to change the core for it. Neither is a core change being small,
or being the quickest way.

### Before you ask

Most things which seem to need the core do not. Check these first:

1. **Is there already a way?** Look at the base class of the plugin kind, its page in `docs/developer-documentation/factories/`, and at
   how a similar plugin does it.
2. **Can the plugin do its own work?** A plugin should do its job itself, rather than through hooks spread over
   other kinds of plugin.
3. **Is it code which several plugins share?** That goes in a **Library** plugin, in
   `extensions/libraries/plugins/`, and is reached with `skinned_alive.library("topology")`.
4. **Is it something a tool has to remember?** Declare a preference in the plugin. An identifier starting with
   `internal.` is kept, but not shown to the user.

### How to ask

Say it plainly, before writing it:

- what you are trying to do, and why a plugin can not do it
- which core files would change, and what would be added
- what else it could affect, such as existing plugins, saved files or studio plugins
- the closest thing which could be done with plugins only, and what would be lost

If you can not ask, do the part which needs no core change, and report the rest. Never leave a core change to be
found in the diff.

> **The test:** could a studio delete your plugin, and have everything else carry on as if it had never been
> there? If the application has to know the name of your tool, the code is in the wrong place.

## How it fits together

Skinned Alive is a Python package with a Qt window (PySide6, through `Qt`) and a viewport which draws with
pygfx and wgpu.

```
skinned_alive/
    core/           Scene, items, selection, undo history
    application/    App: the scene, tools, shortcuts, messages and files. It has no window
    viewport/       Drawing, picking, camera and pointer events
    lib/            Vectors, matrices and quaternions
    ui/             The window, and the widgets which plugins build with
    extensions/     Every kind of plugin: a base.py, and a plugins/ folder for each
dcc_plugins/        The Maya and Blender sides of the live stream
docs/               The User Documentation and the Developer Documentation, as plain HTML
scripts/            Tools for building help clips and the DCC plugins, and checking requirements
tests/              pytest
vendor/             The Autodesk FBX modules
run_skinned_alive.bat   Sets up the environment if it has to, then starts the application
```

A few ideas explain most of the code:

- **Items have traits.** An `Item` does nothing by itself. A mesh is an item with the `mesh` trait, which brings
  its methods and data. Traits can require others.
- **Everything goes through the App.** The window, scripts and tests all drive the same `App`. There is one per
  process, as the undo history is shared.
- **One undo history.** What the user does is one step, however much it changes. A drag is one step, not hundreds.
- **Tools do not draw and drawables do not edit.** A tool changes the scene, and drawables show what is there.
- **Files need no help.** The `.sa` format saves whatever the traits declare, so a new trait is saved without
  touching the translator. Renaming a parameter breaks files which already exist.

The best places to go next are [`docs/developer-documentation/architecture.html`](docs/developer-documentation/architecture.html) and
[`docs/developer-documentation/concepts/`](docs/developer-documentation/concepts/).

### The kinds of plugin

| Kind | In `extensions/` | What it is for |
| --- | --- | --- |
| Trait | `traits` | What an item is, and the data it holds |
| Skin layer | `traits/plugins/skin` | A layer of weights in a skin |
| Tool | `tools` | Something the user does, with its buttons, shortcuts and viewport handling |
| Library | `libraries` | Code which several plugins share |
| Drawable | `drawables` | Something the viewport draws |
| Hud element | `hud` | Something drawn flat over the viewport |
| Selection type | `selectors` | Something which can be selected |
| Panel | `panels` | A dockable part of the window |
| Domain | `domains` | A group of tools, with an icon and a colour |
| Translator | `translators` | Reads and writes a file format |
| Parameter | `parameters` | A type of value a trait can hold |
| Preference widget | `preference_widgets` | How a type of preference is edited |

Each has a page in [`docs/developer-documentation/factories/`](docs/developer-documentation/factories/) or [`docs/developer-documentation/concepts/`](docs/developer-documentation/concepts/). `extensions/help/`
holds the pages shown when shift is held over a tool: a folder named after the tool, with a `help.md` and a clip.

## Writing a tool

A tool can be a single file. This is a whole one, which would go in
`skinned_alive/extensions/tools/plugins/select_all_bones.py`:

```python
"""
Selects every bone in the scene.
"""
from typing import Any

from Qt import QtWidgets

import skinned_alive
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class SelectAllBonesTool(skinned_alive.Tool):
    """
    Selects the bones of the scene, as one undo step.
    """
    identifier = "select_all_bones"
    label = "Select All Bones"
    expose_to_domains = ["selection"]
    order = 90

    # ------------------------------------------------------------------------------------------------------------------
    def select(self, *args: Any) -> None:
        """
        Selects every bone.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        bones = self.application().scene().items_with_traits("bone")

        # -- Say why nothing happened, rather than doing nothing
        if not bones:
            self.send_message(
                text="There are no bones",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return
        self.application().selection().select(type_identifier="bones", entries=bones)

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
        container = library.tool_container(label="Bones", colour=colour)
        container.setProperty("skinned_alive_tooltip", self.identifier)
        button = library.ColourButton(
            label=self.label,
            colour=colour,
            tool_tip="Select every bone in the scene",
        )
        button.clicked.connect(self.select)
        container.add_widget(button, label=self.label)
        return container
```

Nothing has to be registered. A complete tool also has:

- tests in `tests/`
- a help page in `extensions/help/plugins/<identifier>/`
- a page in `docs/user-documentation/tools/` for whoever uses it, and one in `docs/developer-documentation/plugins/tools/` for the class.
  Add them to `USER_NAV` and `DEVELOPER_NAV` in `docs/assets/site.js`, and the first to `docs/user-documentation/tools/index.html`

## Code style

[`codestyle.md`](codestyle.md) is the whole guide, and it is short, so read it. In brief:

- **Docstrings** on every function and method, including private ones, starting on a new line, with `Args:` and
  `Returns:`.
- **Separators**: a `# ----` line ending at column 120 above every class, function and method, and above its
  decorators.
- **Named arguments** where they help, with one on each line once there are more than two.
- **Trailing commas**, and the closing bracket on its own line.
- **Comprehensions** take one line for each part, even the trivial ones.
- **Comments** start with `# --`, and say what is happening and why for each block.
- **Early out** instead of nesting.
- **Imports** in three groups: standard library, third party, relative.
- **Plugins import `skinned_alive` by name**, never relatively. Relative imports are only for files in the
  plugin's own folder.
- **Readable beats compact**, always.

Two more things which the checker can not see:

- **Names say what a thing is, and relative to what.** Prefer `_drawable_for_slot` to `_get_drawable`. Avoid words
  which could mean anything, such as `data`, `handle`, `process` or `manager`.
- **Text for the user is plain and short.** A tool which can not do something says why, with `send_message`.

Check it with:

```powershell
.\venv\Scripts\python.exe stylecheck.py
```

## Working on it

Set it up as [`readme.md`](readme.md#installing-it) describes, with the test packages as well:

```powershell
.\venv\Scripts\python.exe -m pip install -e .[test]
```

Run the tests with:

```powershell
.\venv\Scripts\python.exe -m pytest
```

Run them **before** you change anything too, so that you know which failures were already there. Report those, and
do not fix them unless you are asked to.

| After changing | Do this |
| --- | --- |
| Any code | Run the tests and `stylecheck.py` |
| A method, signature or docstring | Run `docs\_tools\reference.py`, which refreshes the listings in the docs |
| What something does | Update its pages in `docs/`, for users and for developers, and its help page |
| `dcc_plugins/shared/` | Run `scripts\build_dcc_plugins.py`, which copies it into the Maya and Blender plugins. Never edit between their two `BUNDLED` lines |
| How a tool looks or behaves | Remake its clip with `scripts\help_clips\make.py` |

Things which are easy to get wrong:

- **Tests use a real `App`.** `PYSCRIBBLE_STORAGE_DIR` changes where preferences are kept. Point it at a temporary
  folder in your own scripts, or you will change the developer's settings.
- **The FBX modules** in `vendor/` are for Windows and Python 3.11 to 3.15, and are only found from the project folder.
- **The live stream is tested with stand-ins for Maya and Blender.** Passing tests do not show that it works in the
  real applications, so say so when you change it.

## Before you say it is done

- [ ] Everything new is in a plugin, or the developer agreed to the core change
- [ ] The application does not mention the plugin by name
- [ ] Shared code is in a library, and not copied
- [ ] What the user does is one undo step
- [ ] There are tests, and no failures which were not there before
- [ ] `stylecheck.py` finds nothing new
- [ ] The docs and the help page match what it does
- [ ] You have said what you could not check
