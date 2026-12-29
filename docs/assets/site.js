/* ==========================================================================
   Skinned Alive documentation — shared page chrome.

   Every page is plain HTML with a <main class="content"> and a body
   attribute data-root, the relative path back to the docs folder. This
   script adds the top bar, the sidebar, the search, the table of contents,
   the prev/next links and the Python highlighting, so the pages open
   straight from disk with no build step and no server.
   ========================================================================== */
(function () {
    "use strict";

    const ROOT = document.body.dataset.root || "";

    // -- The pages of each side in reading order, relative to the folder of the side.
    // -- kind sets the colour.
    const USER_NAV = [
        {
            title: "Start here", kind: "core", pages: [
                ["index.html", "Overview"],
                ["installing.html", "Installing and starting"],
            ],
        },
        {
            title: "The interface", kind: "core", pages: [
                ["interface.html", "The window"],
                ["viewport.html", "The viewport"],
                ["seeing-the-weights.html", "Seeing the weights"],
                ["files.html", "Files"],
                ["preferences.html", "Preferences"],
                ["shortcuts.html", "Shortcuts"],
            ],
        },
        {
            title: "Panels", kind: "core", pages: [
                ["panels/explorer.html", "Explorer"],
                ["panels/bone-list.html", "Bone List"],
                ["panels/transform-layers.html", "Transform Layers"],
                ["panels/traits.html", "Traits"],
                ["panels/skin-layers.html", "Skin Layers"],
                ["panels/weight-editor.html", "Weight Editor"],
            ],
        },
        {
            title: "Tools", kind: "core", pages: [
                ["tools/index.html", "Every tool"],
            ],
            groups: [
                {
                    title: "Selection", kind: "selection", pages: [
                        ["tools/select.html", "Select"],
                        ["tools/resize-selection.html", "Resize Selection"],
                        ["tools/isolate.html", "Isolate"],
                        ["tools/focus.html", "Focus"],
                    ],
                },
                {
                    title: "Painting", kind: "painting", pages: [
                        ["tools/weight-brush.html", "Brush"],
                        ["tools/weight-flood.html", "Flood"],
                    ],
                },
                {
                    title: "Skinning", kind: "skinning", pages: [
                        ["tools/copy-paste-weights.html", "Copy and Paste Weights"],
                        ["tools/seam-copy.html", "Copy Seam"],
                        ["tools/match-sides.html", "Match Sides"],
                        ["tools/skin-lerp.html", "Skin Lerp"],
                        ["tools/forward-flood.html", "Forward Flood"],
                        ["tools/tube-skin.html", "Tube Skin"],
                        ["tools/flood-line.html", "Flood Line"],
                        ["tools/gradient-stroke.html", "Gradient Stroke"],
                        ["tools/copy-weights-to-target-vertices.html", "Copy From Mesh"],
                        ["tools/mirror-weights.html", "Mirror Weights"],
                        ["tools/move-weights-to-bone.html", "Move Weights To Bone"],
                        ["tools/bone-limit.html", "Bone Per Vertex Limit"],
                        ["tools/optimise-skin.html", "Optimise Skin"],
                        ["tools/add-all-bones-to-all-skins.html", "Add All Bones To All Skins"],
                        ["tools/smooth-selected.html", "Smooth Selected"],
                        ["tools/vertex-locks.html", "Vertex Locks"],
                        ["tools/weight-files.html", "Weight Files"],
                    ],
                },
                {
                    title: "Transformation", kind: "transformation", pages: [
                        ["tools/move.html", "Move"],
                        ["tools/rotate.html", "Rotate"],
                        ["tools/scale.html", "Scale"],
                        ["tools/match.html", "Match"],
                        ["tools/aim.html", "Aim"],
                        ["tools/mirror-transforms.html", "Mirror Transforms"],
                        ["tools/align-axis.html", "Align Axis"],
                    ],
                },
                {
                    title: "Creation", kind: "creation", pages: [
                        ["tools/transform-creation.html", "Create Transform"],
                        ["tools/bone-creation.html", "Create Bone"],
                        ["tools/build-chain.html", "Build Chain"],
                        ["tools/duplicate-bones.html", "Duplicate Bones"],
                        ["tools/duplicate-mesh.html", "Duplicate Mesh"],
                        ["tools/mid-surface.html", "Mid Surface"],
                        ["tools/create-skin.html", "Create Skin"],
                    ],
                },
                {
                    title: "Connection", kind: "connection", pages: [
                        ["tools/live-stream.html", "Live Stream"],
                    ],
                },
            ],
        },
    ];

    const DEVELOPER_NAV = [
        {
            title: "Start here", kind: "core", pages: [
                ["index.html", "Overview"],
                ["getting-started.html", "Getting started"],
                ["architecture.html", "Architecture map"],
            ],
        },
        {
            title: "Implementing plugins", kind: "core", pages: [
                ["factories/index.html", "Every kind of plugin"],
                ["factories/traits.html", "Traits", "trait"],
                ["factories/skin-layers.html", "Skin layers", "layer"],
                ["factories/drawables.html", "Drawables", "drawable"],
                ["factories/selectors.html", "Selection types", "selector"],
                ["factories/tools.html", "Tools", "tool"],
                ["factories/translators.html", "Translators", "translator"],
                ["factories/panels.html", "Panels", "panel"],
                ["factories/domains.html", "Domains"],
                ["factories/hud.html", "Hud elements"],
                ["factories/help.html", "Help pages"],
            ],
        },
        {
            title: "Built-in plugins", kind: "core", groups: [
                {
                    title: "Traits", kind: "trait", pages: [
                        ["plugins/traits/default.html", "default"],
                        ["plugins/traits/hierarchical.html", "hierarchical"],
                        ["plugins/traits/transform.html", "transform"],
                        ["plugins/traits/bone.html", "bone"],
                        ["plugins/traits/mesh.html", "mesh"],
                        ["plugins/traits/mid_surface.html", "mid_surface"],
                        ["plugins/traits/deformer.html", "deformer"],
                        ["plugins/traits/deformer_stack.html", "deformer_stack"],
                        ["plugins/traits/skin.html", "skin"],
                        ["plugins/traits/blendshape.html", "blendshape"],
                        ["plugins/traits/transform_stack.html", "transform_stack"],
                        ["plugins/traits/material.html", "material"],
                        ["plugins/traits/texture.html", "texture"],
                    ],
                },
                {
                    title: "Skin layers", kind: "layer", pages: [
                        ["plugins/skin-layers/override.html", "override"],
                        ["plugins/skin-layers/transparent.html", "transparent"],
                    ],
                },
                {
                    title: "Drawables", kind: "drawable", pages: [
                        ["plugins/drawables/transform.html", "transform"],
                        ["plugins/drawables/bone.html", "bone"],
                        ["plugins/drawables/mesh.html", "mesh"],
                        ["plugins/drawables/mesh-shaded.html", "mesh.shaded"],
                        ["plugins/drawables/mesh-shaded-textured.html", "mesh.shaded_textured"],
                        ["plugins/drawables/mesh-wireframe.html", "mesh.wireframe"],
                        ["plugins/drawables/mesh-bone-colours.html", "mesh.bone_colours"],
                        ["plugins/drawables/mesh-selected-bone-weights.html", "mesh.selected_bone_weights"],
                        ["plugins/drawables/mesh-selected-bone-weights-constant.html", "mesh.selected_bone_weights_constant"],
                        ["plugins/drawables/mesh-weight-contours.html", "mesh.weight_contours"],
                        ["plugins/drawables/mesh-weight-bands.html", "mesh.weight_bands"],
                        ["plugins/drawables/mesh-any-bone-weight.html", "mesh.any_bone_weight"],
                        ["plugins/drawables/mesh-bone-territories.html", "mesh.bone_territories"],
                        ["plugins/drawables/mesh-bone-share-dots.html", "mesh.bone_share_dots"],
                        ["plugins/drawables/mesh-bone-patterns.html", "mesh.bone_patterns"],
                        ["plugins/drawables/mesh-layer-mask.html", "mesh.layer_mask"],
                        ["plugins/drawables/mesh-polygon-edges.html", "mesh.polygon_edges"],
                        ["plugins/drawables/mesh-vertices.html", "mesh.vertices"],
                        ["plugins/drawables/mesh-bones-per-vertex.html", "mesh.bones_per_vertex"],
                        ["plugins/drawables/mesh-locked-vertices.html", "mesh.locked_vertices"],
                        ["plugins/drawables/transform-link.html", "transform_link"],
                        ["plugins/drawables/label.html", "label_draw"],
                    ],
                },
                {
                    title: "Selection types", kind: "selector", pages: [
                        ["plugins/selectors/transforms.html", "transforms"],
                        ["plugins/selectors/bones.html", "bones"],
                        ["plugins/selectors/vertices.html", "vertices"],
                        ["plugins/selectors/items.html", "items"],
                    ],
                },
                {
                    title: "Tools", kind: "tool", pages: [
                        ["plugins/tools/select.html", "select"],
                        ["plugins/tools/resize-selection.html", "resize_selection"],
                        ["plugins/tools/isolate.html", "isolate"],
                        ["plugins/tools/smooth-selected.html", "smooth_selected"],
                        ["plugins/tools/move-weights-to-bone.html", "move_weights_to_bone"],
                        ["plugins/tools/bone-limit.html", "bone_limit"],
                        ["plugins/tools/optimise-skin.html", "optimise_skin"],
                        ["plugins/tools/add-all-bones-to-all-skins.html", "add_all_bones_to_all_skins"],
                        ["plugins/tools/vertex-locks.html", "vertex_locks"],
                        ["plugins/tools/copy-paste-weights.html", "copy_paste_weights"],
                        ["plugins/tools/seam-copy.html", "seam_copy"],
                        ["plugins/tools/match-sides.html", "match_sides"],
                        ["plugins/tools/forward-flood.html", "forward_flood"],
                        ["plugins/tools/tube-skin.html", "tube_skin"],
                        ["plugins/tools/skin-lerp.html", "skin_lerp"],
                        ["plugins/tools/weight-flood.html", "weight_flood"],
                        ["plugins/tools/weight-brush.html", "weight_brush"],
                        ["plugins/tools/flood-line.html", "flood_line"],
                        ["plugins/tools/gradient-stroke.html", "gradient_stroke"],
                        ["plugins/tools/move.html", "move"],
                        ["plugins/tools/rotate.html", "rotate"],
                        ["plugins/tools/scale.html", "scale"],
                        ["plugins/tools/match.html", "match"],
                        ["plugins/tools/aim.html", "aim"],
                        ["plugins/tools/mirror-transforms.html", "mirror_transforms"],
                        ["plugins/tools/align-axis.html", "align_axis"],
                        ["plugins/tools/transform-creation.html", "transform_creation"],
                        ["plugins/tools/bone-creation.html", "bone_creation"],
                        ["plugins/tools/duplicate-bones.html", "duplicate_bones"],
                        ["plugins/tools/duplicate-mesh.html", "duplicate_mesh"],
                        ["plugins/tools/mid-surface.html", "mid_surface"],
                        ["plugins/tools/copy-weights-to-target-vertices.html", "copy_weights_to_target_vertices"],
                        ["plugins/tools/mirror-weights.html", "mirror_weights"],
                        ["plugins/tools/weight-files.html", "weight_files"],
                        ["plugins/tools/live-stream.html", "live_stream"],
                        ["plugins/tools/build-chain.html", "build_chain"],
                        ["plugins/tools/create-skin.html", "create_skin"],
                        ["plugins/tools/focus.html", "view_focus"],
                    ],
                },
                {
                    title: "Panels", kind: "panel", pages: [
                        ["plugins/panels/about.html", "about"],
                        ["plugins/panels/bone-list.html", "bone_list"],
                        ["plugins/panels/explorer.html", "explorer"],
                        ["plugins/panels/preferences.html", "preferences"],
                        ["plugins/panels/shortcuts.html", "shortcuts"],
                        ["plugins/panels/skin-layers.html", "skin_layers"],
                        ["plugins/panels/traits.html", "traits"],
                        ["plugins/panels/transform-layers.html", "transform_layers"],
                        ["plugins/panels/weight-editor.html", "weight_editor"],
                    ],
                },
                {
                    title: "Translators", kind: "translator", pages: [
                        ["plugins/translators/fbx.html", "fbx (.fbx)"],
                        ["plugins/translators/native.html", "native (.sa)"],
                    ],
                },
            ],
        },
        {
            title: "API reference", kind: "core", pages: [
                ["api/index.html", "API index"],
                ["api/core.html", "skinned_alive (core)"],
                ["api/extensions.html", "Plugin base classes"],
                ["api/traits.html", "Trait methods"],
                ["api/viewport.html", "skinned_alive.viewport"],
                ["api/lib.html", "skinned_alive.lib"],
                ["api/application.html", "skinned_alive.application"],
                ["api/preferences.html", "skinned_alive.preferences"],
            ],
        },
        {
            title: "How it works", kind: "core", pages: [
                ["concepts/scene-model.html", "Scenes, items & traits"],
                ["concepts/plugin-system.html", "The plugin system"],
                ["concepts/undo.html", "Undo & redo"],
                ["concepts/selection.html", "Selection"],
                ["concepts/transforms.html", "Transforms & layers"],
                ["concepts/deformation.html", "Meshes & deformation"],
                ["concepts/viewport.html", "The viewport"],
                ["concepts/preferences.html", "Preferences"],
                ["concepts/file-io.html", "Saving & loading"],
            ],
        },
    ];

    // -- The two halves of the docs. links go in the top bar while that side is read.
    const SIDES = [
        {
            title: "User Documentation", label: "User", folder: "user-documentation/", nav: USER_NAV,
            placeholder: "Search tools, panels, settings…",
            links: [
                ["interface.html", "Interface"],
                ["tools/index.html", "Tools"],
                ["preferences.html", "Preferences"],
                ["shortcuts.html", "Shortcuts"],
            ],
        },
        {
            title: "Developer Documentation", label: "Developer", folder: "developer-documentation/", nav: DEVELOPER_NAV,
            placeholder: "Search pages, classes, methods…",
            links: [
                ["getting-started.html", "Guide"],
                ["factories/index.html", "Implementing plugins"],
                ["api/index.html", "API"],
                ["concepts/scene-model.html", "How it works"],
            ],
        },
    ];

    // -- Symbols of the developer side for the search box, beyond the page titles.
    // -- [name, page#anchor, description]
    const SYMBOLS = [
        ["skinned_alive_tooltip", "factories/help.html#widget", "The property which gives a widget a help page"],
        ["Scene", "api/core.html#Scene", "Container of items, owns the guid registry"],
        ["Scene.add_item", "api/core.html#Scene.add_item", "Create an item with traits (undoable)"],
        ["Scene.remove_item", "api/core.html#Scene.remove_item", "Take an item out of the scene"],
        ["Scene.find_item", "api/core.html#Scene.find_item", "Item by guid"],
        ["Scene.items_with_traits", "api/core.html#Scene.items_with_traits", "Items having all given traits"],
        ["Scene.root_items", "api/core.html#Scene.root_items", "Items with no parent"],
        ["Scene.describe", "api/core.html#Scene.describe", "Print an ascii tree of the scene"],
        ["Scene.selection", "api/core.html#Scene.selection", "The scene's Selection"],
        ["Item", "api/core.html#Item", "A thing in a scene, made of traits"],
        ["Item.trait", "api/core.html#Item.trait", "Bound trait by identifier"],
        ["Item.has_trait", "api/core.html#Item.has_trait", "Is a trait bound?"],
        ["Item.delete", "api/core.html#Item.delete", "Delete the item as one undo step"],
        ["Item.guid", "api/core.html#Item.guid", "The SA_GUID[...] of the item"],
        ["Selection", "api/core.html#Selection", "One selection per selection type"],
        ["Selection.select", "api/core.html#Selection.select", "Change the selection of one type"],
        ["Selection.get", "api/core.html#Selection.get", "{item: components} of one type"],
        ["SelectionModifier", "api/core.html#SelectionModifier", "REPLACE / ADD / REMOVE / TOGGLE"],
        ["App.open", "api/application.html#App.open", "Open or merge a file through a translator"],
        ["App.save", "api/application.html#App.save", "Save the scene through a translator"],
        ["undoable", "api/core.html#undoable", "Decorator for undoable methods"],
        ["undo_chunk", "api/core.html#undo_chunk", "Group calls into one undo step"],
        ["undo_suspended", "api/core.html#undo_suspended", "Record nothing inside it"],
        ["IgnoreUndo", "api/core.html#IgnoreUndo", "Undo data meaning 'nothing changed'"],
        ["undo", "api/core.html#undo", "Undo steps"],
        ["redo", "api/core.html#redo", "Redo steps"],
        ["undo_stack", "api/core.html#undo_stack", "The shared undo stack"],
        ["guids.make_guid", "api/core.html#guids", "Make a new SA_GUID"],
        ["ItemTrait", "api/extensions.html#ItemTrait", "Base class of trait plugins"],
        ["Drawable", "api/extensions.html#Drawable", "Base class of drawable plugins"],
        ["Drawable.watch", "api/extensions.html#Drawable.watch", "Listen to a signal, mark dirty or rebind"],
        ["SelectionType", "api/extensions.html#SelectionType", "Base class of selection type plugins"],
        ["Tool", "api/extensions.html#Tool", "Base class of tool plugins"],
        ["Translator", "api/extensions.html#Translator", "Base class of file translators"],
        ["SkinLayer", "api/extensions.html#SkinLayer", "Base class of skin layer types"],
        ["DisplaySettings", "api/extensions.html#DisplaySettings", "Per-viewport choice of drawables"],
        ["trait_factory", "api/extensions.html#factories", "Shared factory of traits"],
        ["drawable_factory", "api/extensions.html#factories", "Shared factory of drawables"],
        ["selection_type_factory", "api/extensions.html#factories", "Shared factory of selection types"],
        ["tool_factory", "api/extensions.html#factories", "Shared factory of tools"],
        ["translator_factory", "api/extensions.html#factories", "Shared factory of translators"],
        ["skin_layer_factory", "api/extensions.html#factories", "Shared factory of skin layer types"],
        ["Viewport", "api/viewport.html#Viewport", "pygfx viewport onto a scene"],
        ["Viewport.begin_interaction", "api/viewport.html#Viewport.begin_interaction", "Let a tool take over input"],
        ["Viewport.display_settings", "api/viewport.html#Viewport", "The viewport's DisplaySettings"],
        ["Viewport.close", "api/viewport.html#Viewport.close", "Stop a viewport for good"],
        ["Viewport.navigation", "concepts/viewport.html#camera", "Orbit, look along an axis, perspective or orthographic"],
        ["HudElement", "factories/hud.html", "A control drawn over the viewport"],
        ["layers", "api/viewport.html#layers", "Render order layers"],
        ["Library", "api/extensions.html#Library", "Base class of libraries, which plugins share code through"],
        ["SkinningLibrary", "api/extensions.html#SkinningLibrary", "Finds the skins of a mesh or a selection"],
        ["WeightShadingLibrary", "api/extensions.html#WeightShadingLibrary", "Draws weights as lines, bands, dots and patterns"],
        ["MeshObject", "api/viewport.html#MeshObject", "The pygfx mesh MeshDraw owns"],
        ["PixelMaterial", "api/viewport.html#PixelMaterial", "A material whose colour is worked out for every pixel"],
        ["Vector3", "api/lib.html#Vector3", "Immutable 3D vector"],
        ["Quaternion", "api/lib.html#Quaternion", "Immutable [x, y, z, w] rotation"],
        ["Matrix3", "api/lib.html#Matrix3", "Immutable 3x3 rotation matrix"],
        ["Matrix4", "api/lib.html#Matrix4", "Immutable 4x4 transform matrix"],
        ["Matrix4.compose", "api/lib.html#Matrix4", "Build from position, rotation, scale"],
        ["MeshData", "api/lib.html#MeshData", "Numpy arrays describing a mesh"],
        ["transformation", "api/lib.html#transformation", "Batch numpy transform maths"],
        ["App", "api/application.html#App", "Scene, tools, shortcuts, viewports and undo history"],
        ["App.handle_key", "api/application.html#App.handle_key", "Route a key press"],
        ["App.is_dirty", "api/application.html#App.is_dirty", "Unsaved changes since open, new or save"],
        ["App.close", "api/application.html#App.close", "Close every viewport"],
        ["App.remove_viewport", "api/application.html#App.remove_viewport", "Close a viewport and stop tracking it"],
        ["canonical_key", "api/application.html#key-form", "The form of a key, such as ctrl+shift+z"],
        ["ui.install_key_filter", "api/application.html#qt", "Pass Qt key presses to the App"],
        ["KeyFilter", "api/application.html#KeyFilter", "The Qt filter that gives keys to the App"],
        ["Tool.ui", "factories/tools.html#ui", "Build a tool panel that manages its own connections"],
        ["Shortcuts", "api/application.html#Shortcuts", "Key bindings of one App"],
        ["get_preference", "api/preferences.html#get_preference", "Stored value, default or fallback"],
        ["set_preference", "api/preferences.html#set_preference", "Store a preference"],
        ["declared_preferences", "api/preferences.html#declared_preferences", "Every declared default"],
        ["SKINNED_ALIVE_PLUGIN_PATHS", "concepts/plugin-system.html#envvar", "Extra plugin folders"],
        ["check_undo", "concepts/undo.html#testing", "Test that a trait's undo puts everything back"],
        ["set_name", "plugins/traits/default.html", "default trait: rename (unique names)"],
        ["rename_layer", "plugins/traits/transform_stack.html", "transform stack: rename a layer on every transform"],
        ["last_item", "concepts/selection.html#last-item", "Selection: what was selected last, in any type"],
        ["set_visibility", "plugins/traits/default.html", "default trait: hide or show an item"],
        ["set_parent", "plugins/traits/hierarchical.html", "hierarchical trait"],
        ["add_child", "plugins/traits/hierarchical.html", "hierarchical trait"],
        ["world_matrix", "plugins/traits/transform.html", "transform trait"],
        ["set_position", "plugins/traits/transform.html", "transform trait"],
        ["set_euler_rotation", "plugins/traits/transform.html", "transform trait"],
        ["set_faces", "plugins/traits/mesh.html", "mesh trait: build from faces"],
        ["set_topology", "plugins/traits/mesh.html", "mesh trait: flat layout"],
        ["get_deformed_positions", "plugins/traits/mesh.html", "mesh trait: positions after deformers"],
        ["compute_normals", "plugins/traits/mesh.html", "mesh trait"],
        ["add_bone", "plugins/traits/skin.html", "skin trait"],
        ["set_weights", "plugins/traits/skin.html", "skin trait"],
        ["add_layer", "plugins/traits/skin.html", "skin / transform layer"],
        ["rebind", "plugins/traits/skin.html", "skin trait: new bind pose"],
        ["add_target", "plugins/traits/blendshape.html", "blendshape trait"],
        ["set_target_amount", "plugins/traits/blendshape.html", "blendshape trait"],
        ["add_deformer", "plugins/traits/deformer_stack.html", "deformer_stack trait"],
        ["create_deformer", "plugins/traits/deformer_stack.html", "deformer_stack trait"],
        ["set_transforms_on_layer", "plugins/traits/transform_stack.html", "transform_stack trait"],
    ];

    const KIND_VAR = {
        core: "--core", trait: "--trait", layer: "--layer", drawable: "--drawable",
        selector: "--selector", tool: "--tool", translator: "--translator", runtime: "--runtime",
        selection: "--selection", painting: "--painting", skinning: "--skinning",
        transformation: "--transformation", creation: "--creation", connection: "--connection",
    };

    // -- Where this page sits, relative to the docs root
    const here = (function () {
        const path = decodeURIComponent(location.pathname).replace(/\\/g, "/");
        const depth = (ROOT.match(/\.\.\//g) || []).length;
        const parts = path.split("/");
        const page = parts.slice(parts.length - 1 - depth).join("/");
        return page === "" || page.endsWith("/") ? page + "index.html" : page;
    })();

    // -- The side being read, or undefined on the landing page
    const side = SIDES.find(each => here.startsWith(each.folder));

    // -- Every page of a side, flattened, for the pager and the search
    const pagesOf = each => {
        const flat = [];
        each.nav.forEach(section => {
            (section.pages || []).forEach(([href, title, kind]) => flat.push({
                href: each.folder + href, title, kind: kind || section.kind, section: section.title,
            }));
            (section.groups || []).forEach(group => group.pages.forEach(([href, title]) => flat.push({
                href: each.folder + href, title, kind: group.kind, section: section.title + " · " + group.title,
            })));
        });
        return flat;
    };

    // -- Top bar ----------------------------------------------------------
    const logo = `<svg class="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
        <defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2dd4bf"/><stop offset=".55" stop-color="#a78bfa"/><stop offset="1" stop-color="#f472b6"/></linearGradient></defs>
        <rect x="1" y="1" width="30" height="30" rx="8" fill="#151a22" stroke="url(#lg)" stroke-width="1.5"/>
        <path d="M9 23 L14 15 L20 12 L24 7" stroke="url(#lg)" stroke-width="2" fill="none" stroke-linecap="round"/>
        <circle cx="9" cy="23" r="2.4" fill="#2dd4bf"/><circle cx="14" cy="15" r="2.4" fill="#7dd3fc"/>
        <circle cx="20" cy="12" r="2.4" fill="#a78bfa"/><circle cx="24" cy="7" r="2.4" fill="#f472b6"/></svg>`;

    const topLink = (href, label, cls, active) =>
        `<a class="${cls}${active ? " active" : ""}" href="${ROOT}${href}">${label}</a>`;
    const sideLinks = SIDES.map(each => topLink(each.folder + "index.html", each.label, "side", each === side));
    const pageLinks = (side ? side.links : []).map(([href, label]) => {
        const path = side.folder + href;
        const isIn = href.includes("/") && here.startsWith(path.slice(0, path.lastIndexOf("/") + 1));
        return topLink(path, label, "", here === path || isIn);
    });
    const topbar = document.createElement("header");
    topbar.className = "topbar";
    topbar.innerHTML = `
        <a class="brand" href="${ROOT}index.html">${logo}<span>Skinned Alive <small>docs</small></span></a>
        <nav class="toplinks">${sideLinks.join("")}${pageLinks.length ? `<span class="rule"></span>` : ""}${pageLinks.join("")}</nav>
        <div class="spacer"></div>
        <div class="search">
            <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2"><circle cx="8.5" cy="8.5" r="6"/><path d="M13 13l5 5"/></svg>
            <input type="search" placeholder="${side ? side.placeholder : "Search the documentation…"}" aria-label="Search">
            <kbd>/</kbd>
            <div class="search-results"></div>
        </div>`;
    document.body.prepend(topbar);

    // -- Sidebar ----------------------------------------------------------
    const main = document.querySelector("main.content");
    const layout = document.createElement("div");
    layout.className = "layout";
    main.parentNode.insertBefore(layout, main);

    const sidebar = document.createElement("aside");
    sidebar.className = "sidebar";

    const link = (href, title, kind, cls) => {
        const active = href === here ? " active" : "";
        const colour = `style="--accent: var(${KIND_VAR[kind] || "--core"})"`;
        return `<a class="${cls || ""}${active}" ${colour} href="${ROOT}${href}">${title}</a>`;
    };

    // -- The landing page only has the first section of each side
    let html = "";
    if (!side) SIDES.forEach(each => {
        html += `<h4>${each.title}</h4>`;
        each.nav[0].pages.forEach(([href, title]) => { html += link(each.folder + href, title, "core"); });
        each.links.forEach(([href, title]) => {
            if (!each.nav[0].pages.some(page => page[0] === href)) html += link(each.folder + href, title, "core");
        });
    });
    (side ? side.nav : []).forEach(section => {
        html += `<h4>${section.title}</h4>`;
        (section.pages || []).forEach(([href, title, kind]) => { html += link(side.folder + href, title, kind || section.kind); });
        (section.groups || []).forEach(group => {
            const open = group.pages.some(page => side.folder + page[0] === here) ? " open" : "";
            html += `<details${open}><summary><span style="color: var(${KIND_VAR[group.kind] || "--core"})">●</span> ${group.title}</summary>`;
            group.pages.forEach(([href, title]) => { html += link(side.folder + href, title, group.kind, "sub"); });
            html += `</details>`;
        });
    });
    sidebar.classList.toggle("user", side === SIDES[0]);
    sidebar.innerHTML = html;
    layout.appendChild(sidebar);
    layout.appendChild(main);

    const activeLink = sidebar.querySelector("a.active");
    if (activeLink) activeLink.scrollIntoView({ block: "center" });

    // -- Heading anchors and table of contents ---------------------------
    const headings = main.querySelectorAll("h2, h3");
    const slug = text => text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
    const tocItems = [];
    headings.forEach(heading => {
        if (!heading.id) heading.id = slug(heading.textContent);
        if (heading.closest(".api-class, .card, .widget")) return;
        const anchor = document.createElement("a");
        anchor.className = "anchor";
        anchor.href = "#" + heading.id;
        anchor.textContent = "#";
        heading.appendChild(anchor);
        if (heading.tagName === "H2") tocItems.push(heading);
    });
    if (tocItems.length > 2) {
        const toc = document.createElement("nav");
        toc.className = "toc";
        // -- Without the # of the anchor, which is the last thing in each heading
        toc.innerHTML = "<h5>On this page</h5>" + tocItems.map(h => `<a href="#${h.id}">${h.textContent.slice(0, -1)}</a>`).join("");
        document.body.appendChild(toc);
    }

    // -- Prev / next ------------------------------------------------------
    const flat = side ? pagesOf(side) : [];
    const index = flat.findIndex(page => page.href === here);
    if (index >= 0 && !main.hasAttribute("data-no-pager")) {
        const prev = flat[index - 1];
        const next = flat[index + 1];
        const pager = document.createElement("nav");
        pager.className = "pager";
        pager.innerHTML =
            (prev ? `<a class="prev" href="${ROOT}${prev.href}"><small>← Previous</small><span>${prev.title}</span></a>` : "") +
            (next ? `<a class="next" href="${ROOT}${next.href}"><small>Next →</small><span>${next.title}</span></a>` : "");
        main.appendChild(pager);
    }
    const footer = document.createElement("footer");
    footer.className = "site";
    footer.innerHTML = "Skinned Alive 0.1.0 · Python ≥ 3.11 · numpy · factories · signalling · scribble · pygfx · PySide6";
    main.appendChild(footer);

    // -- Search -----------------------------------------------------------
    // -- Both sides are searched, with the one being read first where they are as good
    const entries = [];
    SIDES.forEach(each => {
        const add = (name, href, desc, kind) => entries.push({
            name, href, kind, desc: `${each.label} · ${desc}`, isOther: Boolean(side) && each !== side,
        });
        pagesOf(each).forEach(page => add(page.title, page.href, page.section, page.kind));
        if (each.nav === DEVELOPER_NAV) SYMBOLS.forEach(([name, href, desc]) => add(name, each.folder + href, desc, "symbol"));
    });
    const input = topbar.querySelector(".search input");
    const results = topbar.querySelector(".search-results");
    let focus = -1;

    const render = () => {
        const query = input.value.trim().toLowerCase();
        if (!query) { results.classList.remove("open"); return; }
        const scored = entries
            .map(entry => {
                const name = entry.name.toLowerCase();
                let score = -1;
                if (name === query) score = 100;
                else if (name.startsWith(query)) score = 80;
                else if (name.includes(query)) score = 60;
                else if (entry.desc.toLowerCase().includes(query)) score = 30;
                if (score >= 0 && entry.isOther) score -= 15;
                return { entry, score };
            })
            .filter(result => result.score >= 0)
            .sort((a, b) => b.score - a.score)
            .slice(0, 14);
        focus = -1;
        results.innerHTML = scored.length
            ? scored.map(({ entry }) => {
                const colour = entry.kind === "symbol" ? "#7dd3fc" : `var(${KIND_VAR[entry.kind] || "--core"})`;
                return `<a href="${ROOT}${entry.href}"><span class="sr-name" style="color:${colour}">${entry.name}</span><span class="sr-desc">${entry.desc}</span></a>`;
            }).join("")
            : `<div class="empty">Nothing matches “${input.value}”.</div>`;
        results.classList.add("open");
    };
    input.addEventListener("input", render);
    input.addEventListener("focus", render);
    input.addEventListener("keydown", event => {
        const links = [...results.querySelectorAll("a")];
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            focus = (focus + (event.key === "ArrowDown" ? 1 : -1) + links.length) % links.length;
            links.forEach((a, i) => a.classList.toggle("focus", i === focus));
        } else if (event.key === "Enter" && links.length) {
            location.href = links[Math.max(focus, 0)].href;
        } else if (event.key === "Escape") {
            input.blur(); results.classList.remove("open");
        }
    });
    document.addEventListener("click", event => { if (!event.target.closest(".search")) results.classList.remove("open"); });
    document.addEventListener("keydown", event => {
        if (event.key === "/" && document.activeElement !== input && !/input|textarea|select/i.test(document.activeElement.tagName)) {
            event.preventDefault(); input.focus();
        }
    });

    // -- Python highlighting and copy buttons -----------------------------
    const KEYWORDS = new Set("and as assert break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield None True False".split(" "));
    const BUILTINS = new Set("print len range list dict set tuple str int float bool isinstance super enumerate zip sorted any all getattr setattr hasattr type object property classmethod staticmethod".split(" "));
    const escapeHtml = text => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

    const highlight = source => {
        const pattern = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|[rf]?"(?:\\.|[^"\\\n])*"|[rf]?'(?:\\.|[^'\\\n])*')|(@[\w.]+)|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;
        let out = "";
        let last = 0;
        let previousWord = "";
        source.replace(pattern, (match, comment, string, decorator, number, word, offset) => {
            out += escapeHtml(source.slice(last, offset));
            last = offset + match.length;
            if (comment) out += `<span class="tk-com">${escapeHtml(comment)}</span>`;
            else if (string) out += `<span class="tk-str">${escapeHtml(string)}</span>`;
            else if (decorator) out += `<span class="tk-dec">${escapeHtml(decorator)}</span>`;
            else if (number) out += `<span class="tk-num">${number}</span>`;
            else if (word) {
                let cls = "";
                if (KEYWORDS.has(word)) cls = "tk-kw";
                else if (word === "self" || word === "cls") cls = "tk-self";
                else if (previousWord === "def") cls = "tk-fn";
                else if (previousWord === "class" || /^[A-Z][a-z]\w*$/.test(word)) cls = "tk-cls";
                else if (BUILTINS.has(word)) cls = "tk-bi";
                out += cls ? `<span class="${cls}">${word}</span>` : word;
                previousWord = word;
            }
            return match;
        });
        return out + escapeHtml(source.slice(last));
    };

    document.querySelectorAll("pre > code").forEach(code => {
        const pre = code.parentElement;
        const text = code.textContent.replace(/^\n/, "");
        if (!pre.classList.contains("plain")) code.innerHTML = highlight(text);
        const button = document.createElement("button");
        button.className = "copy";
        button.textContent = "Copy";
        button.addEventListener("click", () => {
            navigator.clipboard.writeText(text).then(() => {
                button.textContent = "Copied";
                setTimeout(() => { button.textContent = "Copy"; }, 1200);
            });
        });
        pre.appendChild(button);
    });

    // -- Interactive pieces declared by the page --------------------------
    if (typeof window.pageInit === "function") window.pageInit();
})();
