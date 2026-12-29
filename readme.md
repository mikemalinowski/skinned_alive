# Skinned Alive

> [!IMPORTANT]
> **Skinned Alive is in beta.**
>
> Things will change, and some of them will break. Keep a copy of your original files, save often, and
> check the weights in your own application before relying on them. File formats, preferences and the
> Python API may still change between versions.
> 
> Bug reports, contributions and testers are always welcome. As of right now this has only been tested on Windows and the primary DCC Connection testing has been done through Maya 2026.

Skinned Alive is a standalone application for skinning 3D geometry. Open an FBX, paint and edit its
weights, pose it to see how it deforms, and send the result back. It can also follow a skeleton live
from **Maya** or **Blender** while you work.

It is written in Python, and nearly everything in it is a plugin, so a studio can add its own tools,
panels, shading and file formats without changing the application.

![The Skinned Alive window, showing the weights of one spine bone of a hammerhead shark](docs/assets/images/window.webp)

- [What it does](#what-it-does)
- [Installing it](#installing-it)
- [A first look](#a-first-look)
- [Seeing the weights](#seeing-the-weights)
- [The tools](#the-tools)
- [Posing](#posing)
- [Working with Maya and Blender](#working-with-maya-and-blender)
- [Files](#files)
- [User Documentation](docs/user-documentation/index.html)
- [For developers](#for-developers)
- [License](#license)

## What it does

You can watch a quick intro here: 
https://youtu.be/7HzO-o5X_is

Or a complete end to end walkthrough of skinning an asset here: 
https://youtu.be/Gv83IQoT0Js

- **Paint** weights with a brush which can replace, add, subtract, scale and smooth.
- **Skin whole areas at once** with tools made for tubes, tentacles, seams, sleeves and symmetrical characters.
- **Create a first skin** through the inside of the mesh, by distance, or by copying another mesh.
- **Work in layers**, so that a change can be kept apart from the weights below it.
- **See problems early**, such as vertices with too many bones, or bones which reach too far.
- **Pose without fear**. Posing goes on layers as well, and the bind pose is always there to go back to.
- **Undo anything**. Everything which changes the scene shares one history.

## Installing it

You need **Windows** and a 64-bit **Python**, from 3.11 to 3.15. If you have none, install the newest of these
from [python.org](https://www.python.org/downloads/windows/).

### The easy way

1. Download the project. If it is a zip, extract all of it.
2. Double-click **`run_skinned_alive.bat`**.

> [!IMPORTANT]
>The first time, it finds the newest Python it can use and installs everything the application 
>needs, inside the
>project folder. That takes a few minutes and needs the internet. After that, the same file just 
>starts the
>application. Windows may warn you about a file from the internet: choose *More info*, then *Run > anyway*.


### By hand

From the project folder:

```powershell
python -m venv venv
```

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\venv\Scripts\python.exe -m pip install -e .
```

Then start it:

```powershell
.\venv\Scripts\python.exe -m skinned_alive
```

FBX files only open when it is installed with `-e`, as above, because the FBX modules stay in the
project folder.

## A first look

Open an FBX or `.sa` file from the menu at the top left. Textures are shown when the files they point to
can be found.

![A textured giraffe with its skeleton drawn over it](docs/assets/images/textures.webp)

| Where | What is there |
| --- | --- |
| Left | The **panels**: Explorer, Bone List, Transform Layers and Traits to begin with. More can be opened, and any of them can float |
| Top | How the mesh, bones and grid are **drawn** |
| Top right | The **domains**, which choose the tools below them |
| Right | The **tools** of the domain |

### Hold shift for help

Rest the mouse on a tool and hold <kbd>Shift</kbd>. Most of them show a short animation and explain how
to use them.

![The help of Brush, Copy Seam, Match Sides and Tube Skin](docs/assets/images/help.webp)

### Moving around

| Keys | What they do |
| --- | --- |
| <kbd>Alt</kbd> + left, middle or right drag | Orbit, pan or zoom |
| <kbd>F</kbd> / <kbd>A</kbd> | See the selection / see everything |
| <kbd>Q</kbd> | Go back to selecting |
| <kbd>Shift</kbd> / <kbd>Ctrl</kbd> while selecting | Select more / deselect |
| <kbd>+</kbd> / <kbd>-</kbd> | Expand or contract the selected vertices |
| <kbd>W</kbd> <kbd>E</kbd> <kbd>R</kbd> | Move, Rotate, Scale |
| <kbd>B</kbd> | The brush. Hold it and drag for the radius |
| <kbd>1</kbd> to <kbd>6</kbd> | Change domain |
| <kbd>Ctrl</kbd> + <kbd>Z</kbd> / <kbd>Ctrl</kbd> + <kbd>Y</kbd> | Undo / redo |
| <kbd>Esc</kbd> | Give up a drag, or stop the tool |

These are the keys it starts with. Most can be changed in *Edit > Shortcuts*, where many other tools can be
given one too.

## Seeing the weights

The same weights can be drawn in several ways, as each makes a different problem easy to spot.

| | | |
| :---: | :---: | :---: |
| ![Weight bands](docs/assets/images/surface-weight-bands.webp) | ![Weight contours](docs/assets/images/surface-weight-contours.webp) | ![Bone territories](docs/assets/images/surface-bone-territories.webp) |
| **Bands** of the selected bone. The dark line is where it has half | **Contours** of the selected bone, over a plain mesh | **Territories**: the strongest bone at each place |
| ![Bone colours](docs/assets/images/surface-bone-colours.webp) | ![Share dots](docs/assets/images/surface-bone-share-dots.webp) | ![Bone patterns](docs/assets/images/surface-bone-patterns.webp) |
| **Bone colours**, blended by weight | **Dots** showing how the weight is shared | **Patterns**, which tell bones apart by more than colour |

Vertices with more bones than your limit, which is 4 to begin with, can be marked in red.

![Red marks on the vertices which have too many bones](docs/assets/images/over-limit.webp)

## The tools

Tools are grouped into six domains. Choose one at the top right, or with the keys 1 to 6.

![The tools of each domain](docs/assets/images/domains.webp)

### Painting

Select a bone and paint. The circle turns red when a lock or the bone limit held some weight back, so you
always know why a stroke did less than expected. Hold <kbd>Shift</kbd> to smooth, or <kbd>Ctrl</kbd> to do
the opposite of the mode.

![The brush on the dorsal fin of the shark](docs/assets/images/brush.webp)

**Flood** does the same to everything selected at once.

### Skinning whole areas

These replace a lot of painting.

| | |
| --- | --- |
| ![Tube Skin](skinned_alive/extensions/help/plugins/tube_skin/clip.webp) | **Tube Skin** gives each ring of a sleeve, tail or tube the same weights, so it keeps its shape as it bends. Weight one line of vertices, and it does the rest |
| ![Flood Line](skinned_alive/extensions/help/plugins/flood_line/clip.webp) | **Flood Line** spreads bones along a line of vertices, such as down a tentacle or a belt |
| ![Gradient Stroke](skinned_alive/extensions/help/plugins/gradient_stroke/clip.webp) | **Gradient Stroke** spreads bones along a line you draw in the viewport |
| ![Forward Flood](skinned_alive/extensions/help/plugins/forward_flood/clip.webp) | **Forward Flood** gives each vertex to the last bone it is in front of. A quick start for a spine or a tail |
| ![Skin Lerp](skinned_alive/extensions/help/plugins/skin_lerp/clip.webp) | **Skin Lerp** blends vertices between the weights of two others, with a slider |
| ![Copy Seam](skinned_alive/extensions/help/plugins/seam_copy/clip.webp) | **Copy Seam** keeps the join between two meshes closed, such as a head and a body |
| ![Match Sides](skinned_alive/extensions/help/plugins/match_sides/clip.webp) | **Match Sides** makes both sides of something thick move together, such as a coat and its lining |
| ![Mirror Weights](skinned_alive/extensions/help/plugins/mirror_weights/clip.webp) | **Mirror Weights** gives one side of a mesh the weights of the other. The vertices do not have to match |

There is also copy and paste, smoothing, moving weights from one bone to another, a bone limit, an
optimiser which removes tiny weights, vertex locks, and saving weights to a file.

### Exact numbers

The **Weight Editor** is a table of the selected vertices and their bones. Vertices and bones can both be
locked here.

![The Weight Editor](docs/assets/images/weight-editor.webp)

**Skin Layers** keeps changes apart. Add a layer to try something, change how strongly it applies, mask
where it applies, or remove it, and the weights below are as they were. When you export, the layers are
combined into one skin.

### Creating

**Create Skin** gives a mesh its first weights. *Geodesic Voxel* measures through the inside of the mesh,
so legs which nearly touch stay apart. *Linear Distance* is simpler, and *Copy from Mesh* takes the weights
of another mesh.

![Create Skin](skinned_alive/extensions/help/plugins/create_skin/clip.webp)

The same domain creates bones, builds chains of them, duplicates and mirrors them, and makes a
**mid surface**: a thin copy of something thick, which is easier to skin and can hand its weights back.

## Posing

Pose the character to see what the weights do, with Move, Rotate and Scale, or by typing numbers. Match,
Aim, Align and Mirror are there for skeletons.

Poses go on **transform layers**. Turn a layer down, or take it away, and the bind pose is underneath.

![The neck of the giraffe bent, with the rotate handles on one of its bones](docs/assets/images/pose.webp)

## Working with Maya and Blender

The **live stream** joins Skinned Alive to the application your character is animated in. Move the skeleton
there, or play an animation, and the character moves here at the same time. You can carry on skinning with
the real motion in front of you.

![The Live Stream help](skinned_alive/extensions/help/plugins/live_stream/clip.webp)

| | Maya 2024 or newer | Blender 3.6 or newer |
| --- | :---: | :---: |
| Bones move here as they do there | Yes | Yes |
| Blendshape or shape key amounts follow | Yes | Yes |
| **Stream as New Scene**: open the selected meshes and skeletons here | Yes | |
| **Pull Skin**: put the weights from here back on the meshes | Yes | |

### Setting it up

**Maya**: put [`dcc_plugins/maya/skinned_alive_stream.py`](dcc_plugins/maya/skinned_alive_stream.py) in a
folder Maya looks for plug-ins in, such as `Documents/maya/2025/plug-ins`. Load it in *Windows >
Settings/Preferences > Plug-in Manager*. It adds a **Skinned Alive** menu.

**Blender**: install
[`dcc_plugins/blender/skinned_alive_stream.py`](dcc_plugins/blender/skinned_alive_stream.py) from
*Edit > Preferences > Add-ons > Install from Disk*, and turn it on. It adds a **Skinned Alive** tab to the
sidebar of the 3D view, which <kbd>N</kbd> shows.

### Using it

1. In Skinned Alive, go to the **Connection** domain and press **Connect**. Its icon pulses blue while it waits.
2. In Maya or Blender, select the skeleton or armature and press **Connect** in the plugin. The icon turns green.
3. Move something.

A few things which are good to know:

- Bones are matched **by name**, and a Maya namespace does not matter.
- The motion goes on its own transform layer, called **Live Stream**. Removing it removes the motion.
- Only this computer can connect, on port 47700. If you change the port, change it in both places.
- **Pull Skin** is a single undo in Maya. It skips a mesh whose vertices differ, and lists whatever it
  left out in the Script Editor.
- **Stream as New Scene** replaces the scene here, and asks first if you have unsaved changes.

The [live stream page](docs/user-documentation/tools/live-stream.html) has the details.

## Files

| Format | Open | Save | What it holds |
| --- | :---: | :---: | --- |
| `.sa` | Yes | Yes | Everything, including the layers. Use this while you work |
| `.fbx` | Yes | Yes | Skeletons, meshes, skins, blendshapes and basic materials. Layers are combined on the way out |

Weights can also be saved and loaded by themselves, with the weight file buttons in the Skinning domain.

The [User Documentation](docs/user-documentation/index.html) has a page for every tool, and covers the
interface, the preferences and the shortcuts. Open it in a browser.

## For developers

Everything in the application can be driven from Python as well:

```python
import skinned_alive

app = skinned_alive.App()
app.open("character.fbx")

for item in app.scene().items_with_traits("bone"):
    print(item.name())

app.save("character.sa")
```

Tools, panels, traits, shading, file formats and more are found as plugins. Put your own in any folder, and
list it in `SKINNED_ALIVE_PLUGIN_PATHS`, with a semicolon between folders:

```powershell
$env:SKINNED_ALIVE_PLUGIN_PATHS = "D:\studio\sa_plugins"
```

A plugin with the same identifier as a built-in one and a higher priority replaces it.

| Read | For |
| --- | --- |
| [`docs/developer-documentation/index.html`](docs/developer-documentation/index.html) | The Developer Documentation: plugins, how to write them, and the API. Open it in a browser, there is nothing to build |
| [`docs/developer-documentation/getting-started.html`](docs/developer-documentation/getting-started.html) | Installing it, and a first script |
| [`docs/developer-documentation/factories/index.html`](docs/developer-documentation/factories/index.html) | Every kind of plugin, each with an example |
| [`developer_readme.md`](developer_readme.md) | How to work on the project itself. Read this before changing it, **whether you are a person or an AI** |
| [`codestyle.md`](codestyle.md) | The code style |

To run the tests:

```powershell
.\venv\Scripts\python.exe -m pip install -e .[test]
```

```powershell
.\venv\Scripts\python.exe -m pytest
```

## License

Skinned Alive is released under the [MIT License](LICENSE).

The FBX modules in `vendor` are built from Autodesk's FBX SDK. They are not covered by the MIT License, but by Autodesk's own license, which asks for this notice:

> This software contains Autodesk® FBX® code developed by Autodesk, Inc. Copyright 2019 Autodesk, Inc. All rights, reserved. Such code is provided “as is” and Autodesk, Inc. disclaims any and all warranties, whether express or implied, including without limitation the implied warranties of merchantability, fitness for a particular purpose or non-infringement of third party rights. In no event shall Autodesk, Inc. be liable for any direct, indirect, incidental, special, exemplary, or consequential damages (including, but not limited to, procurement of substitute goods or services; loss of use, data, or profits; or business interruption) however caused and on any theory of liability, whether in contract, strict liability, or tort (including negligence or otherwise) arising in any way out of such code.
