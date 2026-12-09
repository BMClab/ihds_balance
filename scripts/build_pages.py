"""Build the IHDS Balance GitHub Pages site in _site/ from the READMEs and marimo examples.

For every marimo notebook in ``examples/``, this script generates:

1. A pre-executed static HTML page (``_site/notebooks/<name>.html``) containing
   both the rendered output of every cell and the source code, decorated with a
   top navigation bar offering **Edit in browser**, **Open in molab**, and
   **Open in marimo.app**.
2. An editable WebAssembly (Pyodide) HTML page (``_site/edit/<name>.html``)
   decorated with a top navigation bar linking back to **Saved output**,
   **All examples**, and **Source on GitHub**.
3. Rendered HTML guide pages for ``README.md`` (``_site/index.html``) and
   ``examples/README.md`` (``_site/examples/index.html``) with rewritten links.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from html import escape
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from xml.etree import ElementTree as ET

import markdown
from markdown.treeprocessors import Treeprocessor

ROOT = Path(__file__).resolve().parents[1]
REPO_SLUG = "BMClab/ihds_balance"
CATALOG = Path("examples/README.md")
CATALOG_URL = "https://bmclab.github.io/ihds_balance/examples/"
SOURCE_URL = f"https://github.com/{REPO_SLUG}"
SOURCE_LINK = f'<a href="{SOURCE_URL}">Source on GitHub</a>'
MOLAB_BADGE = "https://marimo.io/molab-shield.svg"
MARIMO_BADGE = "https://marimo.io/shield.svg"
GUIDES = (
    Path("README.md"),
    CATALOG,
)
HIDE_CODE_NOTEBOOKS = {
    Path("examples/05_interactive_balance_explorer.py"),
}
STYLE = """
:root { color-scheme: light dark; font: 1rem/1.6 Inter, system-ui, sans-serif; }
body { max-width: 65rem; margin: auto; padding: 1.5rem; }
a { text-underline-offset: .15em; }
img { max-width: 100%; height: auto; }
p[align="center"] { text-align: center; margin: 0 0 .4rem; }
table { display: block; overflow-x: auto; border-collapse: collapse; }
td, th { text-align: left; padding: .4rem .7rem; border-bottom: 1px solid GrayText; }
pre { overflow-x: auto; padding: 1rem; border: 1px solid GrayText; border-radius: .3rem; }
"""
NAV_STYLE = (
    '<style id="ihds-nav-style">'
    ".ihds-nav{--ihds-nav-h:28px;position:relative;z-index:1;flex:none;display:flex;flex-wrap:wrap;"
    "align-items:center;justify-content:space-between;gap:.5rem 1rem;padding:.5rem 1rem;"
    "background:var(--background,Canvas);color:var(--foreground,CanvasText);"
    "border-bottom:1px solid var(--border,color-mix(in srgb,currentColor 18%,transparent));"
    "font:500 .85rem/1 var(--marimo-text-font,var(--text-font,system-ui,sans-serif))}"
    ".ihds-nav-group{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem}"
    ".ihds-nav-btn{display:inline-flex;align-items:center;gap:.35rem;box-sizing:border-box;"
    "min-height:var(--ihds-nav-h);padding:0 .65rem;border-radius:5px;"
    "border:1px solid var(--input,color-mix(in srgb,currentColor 25%,transparent));"
    "background:var(--secondary,ButtonFace);color:var(--secondary-foreground,ButtonText);"
    "text-decoration:none;white-space:nowrap;transition:background-color .15s ease,border-color .15s ease}"
    ".ihds-nav-btn:hover{background:var(--accent,color-mix(in srgb,CanvasText 10%,Canvas));"
    "color:var(--accent-foreground,CanvasText)}"
    ".ihds-nav-btn svg{flex:none;width:14px;height:14px}"
    ".ihds-nav-badge{display:inline-flex;align-items:center;border-radius:4px;line-height:0;"
    "text-decoration:none;transition:opacity .15s ease}"
    ".ihds-nav-badge:hover{opacity:.88}"
    ".ihds-nav-badge img{display:block;height:var(--ihds-nav-h);width:auto}"
    ".ihds-nav a:focus-visible{outline:2px solid var(--ring,Highlight);outline-offset:2px}"
    "@media print{.ihds-nav{display:none}}"
    "</style>"
)
STATIC_LAYOUT = (
    "<style>body{display:flex;flex-direction:column;height:100dvh;margin:0}"
    "#root{position:relative;flex:1;min-height:0;overflow:auto;transform:translateZ(0)}"
    '[data-testid="static-notebook-banner"]{display:none!important}</style>'
)
EDITOR_LAYOUT = (
    "<style>body{display:flex;flex-direction:column;height:100dvh;margin:0}"
    "#root{position:relative;flex:1;min-height:0}</style>"
)
NAV_ICONS = {
    "examples": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'
        '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>'
    ),
    "github": (
        '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true" focusable="false">'
        '<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
        "0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 "
        "1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 "
        "0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 "
        "2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 "
        '1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/></svg>'
    ),
    "edit": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'
        '<path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/>'
        '<path d="m18.5 2.5 3 3L12 15l-4 1 1-4Z"/></svg>'
    ),
    "saved": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/>'
        '<polyline points="14 2 14 8 20 8"/></svg>'
    ),
}


def nav_button(href: str, label: str, icon: str = "", *, external: bool = False) -> str:
    attrs = f'href="{escape(href, quote=True)}"'
    if external:
        attrs += ' target="_blank" rel="noopener noreferrer"'
    return f'<a {attrs} class="ihds-nav-btn">{NAV_ICONS.get(icon, "")}<span>{escape(label)}</span></a>'


def nav_badge(href: str, image_url: str, label: str) -> str:
    escaped_label = escape(label, quote=True)
    return (
        f'<a href="{escape(href, quote=True)}" target="_blank" rel="noopener noreferrer" '
        f'class="ihds-nav-badge" aria-label="{escaped_label}">'
        f'<img src="{escape(image_url, quote=True)}" alt="{escaped_label}" height="28"></a>'
    )


def notebook_nav(primary: tuple[str, ...], actions: tuple[str, ...] = ()) -> str:
    groups = [f'<div class="ihds-nav-group">{"".join(primary)}</div>']
    if actions:
        groups.append(f'<div class="ihds-nav-group">{"".join(actions)}</div>')
    return f'<nav class="ihds-nav" aria-label="Notebook navigation">{"".join(groups)}</nav>'


def is_notebook(path: Path) -> bool:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    constructors: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            constructors.update(f"{a.asname or a.name}.App" for a in node.names if a.name == "marimo")
        elif isinstance(node, ast.ImportFrom) and node.module == "marimo":
            constructors.update(a.asname or a.name for a in node.names if a.name == "App")
    return any(isinstance(node, ast.Call) and ast.unparse(node.func) in constructors for node in ast.walk(tree))


class ExportTags(HTMLParser):
    """Locate the end of ``<head>`` and the opening ``<body>`` tag in a marimo export."""

    def __init__(self) -> None:
        super().__init__()
        self.head_end: tuple[int, int] | None = None
        self.body_start: tuple[int, int] | None = None
        self.body_tag: str = ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "head" and self.head_end is None:
            self.head_end = self.getpos()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body" and self.body_start is None:
            self.body_start = self.getpos()
            self.body_tag = self.get_starttag_text() or "<body>"


def add_navigation(output: Path, navigation: str, style: str = "") -> None:
    document = output.read_text(encoding="utf-8")
    tags = ExportTags()
    offsets = [0]
    for line in StringIO(document):
        tags.feed(line)
        if tags.body_start is not None:
            break
        offsets.append(offsets[-1] + len(line))
    if tags.head_end is None or tags.body_start is None or tags.head_end >= tags.body_start:
        raise ValueError(f"Unexpected marimo HTML in {output}")
    line, col = tags.head_end
    head = offsets[line - 1] + col
    line, col = tags.body_start
    body = offsets[line - 1] + col + len(tags.body_tag)
    output.write_text(
        document[:head] + style + document[head:body] + navigation + document[body:],
        encoding="utf-8",
    )


def relative_url(target: Path, directory: Path) -> str:
    return quote(target.relative_to(directory, walk_up=True).as_posix())


class ImageSources(HTMLParser):
    """Collect image ``src`` attributes from rendered guide HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.sources: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            src = dict(attrs).get("src") or ""
            if src:
                self.sources.append(src)


def copy_guide_images(body: str, guide: Path, site: Path) -> None:
    parser = ImageSources()
    parser.feed(body)
    for src in parser.sources:
        url = urlsplit(src)
        if url.scheme or url.netloc or not url.path:
            continue
        target = (ROOT / guide.parent / unquote(url.path)).resolve().relative_to(ROOT)
        if not (ROOT / target).is_file():
            raise ValueError(f"Missing image in {guide}: {src}")
        output = site / target
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / target, output)


class PageLinks(Treeprocessor):
    def __init__(self, source: Path, pages: dict[Path, Path], notebooks: set[Path], revision: str) -> None:
        super().__init__()
        self.source = source
        self.pages = pages
        self.notebooks = notebooks
        self.revision = revision

    def run(self, root: ET.Element) -> None:
        listed: set[Path] = set()
        for link in root.iter("a"):
            href = link.get("href", "")
            url = urlsplit(href)
            if href == CATALOG_URL:
                target = CATALOG
            elif url.scheme or url.netloc or not url.path:
                continue
            else:
                target = (ROOT / self.source.parent / unquote(url.path)).resolve().relative_to(ROOT)
                if target == Path("examples"):
                    target = CATALOG
            full = ROOT / target
            if not full.exists():
                raise ValueError(f"Missing link in {self.source}: {href}")
            if target in self.pages:
                path = relative_url(self.pages[target], self.pages[self.source].parent)
                link.set("href", urlunsplit(("", "", path, url.query, url.fragment)))
                listed.add(target)
            elif full.is_dir():
                path = f"/{REPO_SLUG}/tree/{self.revision}/{quote(target.as_posix())}"
                link.set("href", urlunsplit(("https", "github.com", path, url.query, url.fragment)))
            else:
                path = f"/{REPO_SLUG}/blob/{self.revision}/{quote(target.as_posix())}"
                link.set("href", urlunsplit(("https", "github.com", path, url.query, url.fragment)))

        if self.source == CATALOG:
            missing = sorted(self.notebooks - listed)
            if missing:
                ul = ET.SubElement(root, "ul")
                for source in missing:
                    href = relative_url(self.pages[source], self.pages[CATALOG].parent)
                    ET.SubElement(ET.SubElement(ul, "li"), "a", href=href).text = source.stem


def github_slugify(value: str, separator: str = "-") -> str:
    """Match GitHub's heading anchor slugifier (preserving double hyphens where punctuation like '&' is stripped)."""
    slug = value.strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug, flags=re.UNICODE)
    slug = slug.replace(" ", separator)
    return slug


class FragmentChecker(HTMLParser):
    """Verify every same-document ``#fragment`` link in a rendered guide page resolves to an element ``id``."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.fragments: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
        if tag == "a":
            href = attr_map.get("href") or ""
            if href.startswith("#") and len(href) > 1:
                self.fragments.append(unquote(href[1:]))


def verify_same_document_fragments(html_text: str, guide: Path) -> None:
    checker = FragmentChecker()
    checker.feed(html_text)
    broken = sorted({frag for frag in checker.fragments if frag not in checker.ids})
    if broken:
        raise ValueError(f"Broken same-document anchor fragment(s) in rendered {guide}: {broken}")


def build(site: Path) -> None:
    notebooks = {p.relative_to(ROOT) for p in (ROOT / "examples").glob("*.py") if is_notebook(p)}
    if not notebooks:
        raise ValueError("No marimo notebooks found in examples/")
    pages: dict[Path, Path] = {
        g: g.parent / "index.html" if g.name == "README.md" else g.with_suffix(".html") for g in GUIDES
    }
    pages.update({n: Path("notebooks") / n.with_suffix(".html").name for n in notebooks})

    revision = quote(os.environ.get("GITHUB_SHA") or "main", safe="")
    for guide in GUIDES:
        md = markdown.Markdown(
            extensions=["tables", "fenced_code", "toc", "md_in_html"],
            extension_configs={"toc": {"slugify": github_slugify}},
        )
        md.treeprocessors.register(PageLinks(guide, pages, notebooks, revision), "site-links", 1)
        raw_md = (ROOT / guide).read_text(encoding="utf-8")
        # Enable Markdown parsing inside <details> disclosures without altering raw GitHub README.md
        raw_md = raw_md.replace("<details>", '<details markdown="1">')
        body = md.convert(raw_md)
        copy_guide_images(body, guide, site)
        title = md.toc_tokens[0]["name"] if md.toc_tokens else guide.stem
        page = site / pages[guide]
        page.parent.mkdir(parents=True, exist_ok=True)
        nav = ""
        if guide != Path("README.md"):
            home = relative_url(site / "index.html", page.parent)
            nav = f'<nav aria-label="Site navigation"><a href="{home}">IHDS Balance home</a> · {SOURCE_LINK}</nav>'
        rendered = (
            f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{title}</title><style>{STYLE}</style></head><body>{nav}<main>{body}</main></body></html>"
        )
        verify_same_document_fragments(rendered, guide)
        page.write_text(rendered, encoding="utf-8")

    (site / "notebooks").mkdir(parents=True, exist_ok=True)
    (site / "edit").mkdir(parents=True, exist_ok=True)
    github_button = nav_button(SOURCE_URL, "Source on GitHub", "github", external=True)
    examples_button = nav_button("../examples/index.html", "All examples", "examples")
    export_env = {**os.environ, "MPLBACKEND": os.environ.get("MPLBACKEND", "Agg")}

    for source in sorted(notebooks):
        page = site / pages[source]
        editor = site / "edit" / page.name
        code_flag = "--no-include-code" if source in HIDE_CODE_NOTEBOOKS else "--include-code"
        print(f"Exporting {source.as_posix()} (static HTML [{code_flag}] + editable WASM)...", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "marimo",
                "export",
                "html",
                str(ROOT / source),
                code_flag,
                "--no-sandbox",
                "--force",
                "-o",
                str(page),
            ],
            cwd=ROOT,
            env=export_env,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "marimo",
                "export",
                "html-wasm",
                str(ROOT / source),
                "--mode",
                "edit",
                "--single-file",
                "--no-sandbox",
                "--force",
                "-o",
                str(editor),
            ],
            cwd=ROOT,
            env=export_env,
            check=True,
        )
        shutil.copyfile(ROOT / source, page.with_suffix(".py"))
        blob = f"{REPO_SLUG}/blob/{revision}/{quote(source.as_posix())}"
        nav = notebook_nav(
            (github_button, examples_button),
            (
                nav_button(f"../edit/{quote(editor.name)}", "Edit in browser", "edit"),
                nav_badge(f"https://molab.marimo.io/github/{blob}", MOLAB_BADGE, "Open in molab"),
                nav_badge(f"https://marimo.app/github.com/{blob}", MARIMO_BADGE, "Open in marimo"),
            ),
        )
        editor_nav = notebook_nav(
            (github_button, examples_button),
            (nav_button(f"../notebooks/{quote(page.name)}", "Saved output", "saved"),),
        )
        add_navigation(page, nav, NAV_STYLE + STATIC_LAYOUT)
        # Fit the absolutely positioned editor beneath the site's navigation bar.
        add_navigation(editor, editor_nav, NAV_STYLE + EDITOR_LAYOUT)

    print(f"Built {len(notebooks)} notebooks and {len(GUIDES)} guide pages in {site}.")


def main() -> None:
    with TemporaryDirectory(dir=ROOT, prefix=".pages-build-") as temporary:
        site = Path(temporary) / "site"
        build(site)
        output = ROOT / "_site"
        if output.exists():
            shutil.rmtree(output)
        site.rename(output)


if __name__ == "__main__":
    main()
