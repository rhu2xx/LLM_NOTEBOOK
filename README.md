# LLM Notebook

A [Jupyter Book](https://jupyterbook.org/) containing notes and examples on
Python, CUDA, C++, LLMs, and agent workflows. The project uses
[uv](https://docs.astral.sh/uv/) for reproducible Python environments. The
generated site is published to GitHub Pages manually with `ghp-import`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `docs/` | Markdown pages and Jupyter notebooks that make up the book. |
| `intro.md` | The book landing page. |
| `_toc.yml` | Navigation and chapter order. |
| `_config.yml` | Jupyter Book, Sphinx, and rendering configuration. |
| `pyproject.toml` | Direct Python dependencies and uv configuration. |
| `uv.lock` | Locked dependency graph; commit it with dependency changes. |
| `.github/workflows/deploy.yml` | GitHub Actions build check (does not deploy). |
| `_build/html/` | Generated local HTML output; ignored by Git. |

## Prerequisites

- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

Python is pinned in `.python-version`. uv downloads the required interpreter
when it is not already available.

> **CUDA note:** the documentation build uses CPU-only PyTorch. CUDA drivers,
> the CUDA toolkit, `nvcc`, and profiling tools are host-managed and are not
> installed by uv.

## Set up the environment

Clone the repository and install exactly the versions in `uv.lock`:

```bash
git clone https://github.com/rhu2xx/LLM_NOTEBOOK.git
cd LLM_NOTEBOOK
uv sync --locked
```

`uv sync` creates `.venv/`, which is intentionally not committed. To run the
small Python entry point:

```bash
uv run python main.py
```

### Change dependencies

Declare direct dependencies in `pyproject.toml` (or use `uv add <package>`),
then refresh the lockfile and verify the environment:

```bash
uv lock
uv sync --locked
git add pyproject.toml uv.lock
```

Do not manually edit `uv.lock`. The legacy `requirements.txt` is retained for
reference; uv uses `pyproject.toml` and `uv.lock` as the source of truth. If you
still install from `requirements.txt` elsewhere, update it separately when
adding dependencies.

## Write and organize content

1. Add a Markdown (`.md`) page or Jupyter notebook (`.ipynb`) below `docs/`.
2. Add its extensionless path to `_toc.yml`; otherwise it does not appear in
   book navigation.
3. Configure Jupyter Book and Sphinx features in `_config.yml`.
4. Build locally before committing.

Mermaid diagrams require MyST directive syntax:

````markdown
```{mermaid}
flowchart LR
    Source --> Build --> Pages
```
````

The required `sphinxcontrib-mermaid` extension is already declared in
`pyproject.toml`.

## Build and preview locally

### Excalidraw diagrams in book navigation

Edit or add any `.excalidraw` file under `docs/`, then build normally.
The local Sphinx extension `_extensions/excalidraw_pages.py` automatically
registers `.excalidraw` as a document format and generates a book page at the
same relative path:

```text
docs/3_Agents/UI_term.excalidraw
→ _build/html/docs/3_Agents/UI_term.html
```

No Markdown, notebook, manual SVG export, or handwritten HTML is needed.
After starting the preview server below, open
<http://localhost:8000/docs/3_Agents/UI_term.html>.
Viewers support pan/zoom but do not provide editing tools. To include a diagram
in the book sidebar, add its extensionless source path to `_toc.yml`, just like
a Markdown page:

```yaml
  - caption: Agents
    chapters:
      - file: docs/3_Agents/UI_term
```

The page title defaults to the filename stem (`UI_term`). You may set a `title:`
on the `_toc.yml` entry to override its navigation label. The diagram is shown
inside the normal book layout, with its sidebar and previous/next navigation.
Source changes participate in Sphinx's normal incremental rebuilds.

Scene data (including embedded images) is included in the generated page.
The build itself does not download viewer dependencies. Viewing requires
JavaScript, a modern browser with import-map support, and internet access to
`esm.sh` (React/Excalidraw modules) and `unpkg.com` (styles/fonts).
Versions are pinned in the extension; these CDN dependencies are not vendored
for offline viewing. No additional Python or Node dependencies are needed.

All `.excalidraw` files discovered by Sphinx are supported, subject to the book's
normal exclusions and `only_build_toc_files` setting. Non-HTML builds show an
explanatory placeholder instead of an interactive diagram.
After removing or renaming documents, use a clean build before publishing to
avoid retaining stale output files (the same applies to Markdown pages).

### Build commands

Build the static site:

```bash
uv run jupyter-book build .
```

The HTML site is written to `_build/html/`. Preview it with a local HTTP
server:

```bash
uv run python -m http.server 8000 --directory _build/html
```

Then open <http://localhost:8000>.

Notebook execution is disabled in `_config.yml`, so builds render saved
notebook outputs without requiring a GPU, CUDA, network access, or long-running
experiments. To intentionally execute notebooks, change
`execute.execute_notebooks` to `auto`, `cache`, `force`, or `inline`; run the
build in an environment that provides every notebook dependency.

For a clean rebuild:

```bash
rm -rf _build
uv run jupyter-book build .
```

To make warnings fail the local build:

```bash
uv run jupyter-book build --warningiserror .
```

## Deploy to GitHub Pages (manual `ghp-import`)

In the GitHub repository, open **Settings → Pages → Build and deployment**.
Select **Deploy from a branch**, choose the `gh-pages` branch and `/ (root)`,
then save. This is different from choosing **GitHub Actions** as the Pages
source.

From the repository root, build and publish:

```bash
uv sync --locked
uv run jupyter-book build .
uv run ghp-import -n -p -f _build/html
```

`ghp-import` is included in the uv environment. `-n` adds `.nojekyll`, `-p`
pushes the generated site to `origin/gh-pages`, and `-f` force-pushes that
branch. **Check the target branch before using `-f`**: do not keep hand-edited
files or unrelated history there. The command does not push source changes on
`main`; commit and push those separately when ready. Never run it merely to
test a build locally.

The workflow at
[`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) only checks
that the book builds on pushes to `main` or `master`; it does **not** publish
the site. After publishing, check the Pages URL shown under **Settings →
Pages**. A Pages branch-source deployment may also show a separate GitHub
Actions Pages run when GitHub processes the pushed `gh-pages` branch.

## Troubleshooting

| Symptom | Resolution |
| --- | --- |
| `uv sync --locked` reports a stale lockfile | Run `uv lock`, review the changes, and commit both `pyproject.toml` and `uv.lock`. |
| A page does not appear in navigation | Check that its extensionless path is listed in `_toc.yml`. |
| `myst.xref_missing` warning | Update or remove the link; the target page must exist in the book. |
| `Pygments lexer name 'mermaid' is not known` | Use a MyST `{mermaid}` directive instead of a plain `mermaid` code fence. |
| Site does not update after `ghp-import` | Confirm Pages uses **Deploy from a branch → gh-pages → / (root)** and inspect the Pages deployment status in GitHub. |
