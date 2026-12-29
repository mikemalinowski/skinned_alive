# Skinned Alive documentation

Open `index.html` in a browser. The pages are plain HTML, CSS and JavaScript, so there is no build step and no server to run.

There are two halves. The top bar switches between them, and the search covers both.

| Folder | Who it is for | What is in it |
| --- | --- | --- |
| `user-documentation/` | Riggers and artists who use the application | The interface, the preferences, the shortcuts, and a page for each panel and tool |
| `developer-documentation/` | Whoever writes plugins or scripts | Implementing plugins, the built-in plugins, and the API reference |

They share `assets/`, which has `site.css` (the theme) and `site.js` (navigation, search, table of contents, highlighting). `assets/images/` has the pictures, which the main `readme.md` uses too.

## User Documentation

| In `user-documentation/` | What is in it |
| --- | --- |
| `index.html`, `installing.html` | Where to start |
| `interface.html`, `viewport.html`, `seeing-the-weights.html`, `files.html` | The interface |
| `preferences.html`, `shortcuts.html` | Every preference and default key |
| `panels/` | One page per panel |
| `tools/` | One page per tool. `tools/index.html` lists them all by domain |

These pages use the names on the buttons, and leave out classes and identifiers. The animations are those of the help in the application, linked from `skinned_alive/extensions/help/plugins/`, so the docs have to stay beside the code for them to show.

## Developer Documentation

| In `developer-documentation/` | What is in it |
| --- | --- |
| `index.html`, `getting-started.html`, `architecture.html` | The overview |
| `factories/` | Implementing plugins: one page per kind of plugin, each with a tested example |
| `plugins/` | One page per built-in plugin |
| `api/` | The class and function reference, with a filterable index |
| `concepts/` | How the parts work: scene model, plugins, undo, selection, transforms, deformation, viewport, preferences, files |

### Keeping the reference up to date

The method listings on the plugin and API pages come from the source code: signatures, docstrings, undo labels and signals. Each listing sits between two markers, such as:

```html
<!-- members:plugin:traits:skin -->
...
<!-- /members -->
```

After changing the code, refresh every listing from the repository root:

```powershell
.\venv\Scripts\python.exe docs\_tools\reference.py
```

Prose, diagrams and examples are written by hand and are not touched by the refresh.

## Adding a page

Copy a page from the same folder, keep `data-root` on `<body>` pointing back to `docs/`, and add the page to `USER_NAV` or `DEVELOPER_NAV` in `assets/site.js` so it appears in the sidebar, the search and the previous/next links. A page script goes in `window.pageInit` inside `<main>`, before `site.js` is loaded.

A new tool or panel needs a page on both sides. A new preference or default key needs a row in `user-documentation/preferences.html` or `user-documentation/shortcuts.html`.
