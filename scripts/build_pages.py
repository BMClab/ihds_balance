"""Build the IHDS Balance GitHub Pages site in _site/ from the READMEs and marimo examples.

For every marimo notebook in ``examples/``, this script generates:

1. A pre-executed static HTML page (``_site/notebooks/<name>.html``) containing
   both the rendered output of every cell and (for tutorial notebooks) the
   source code. Rather than stacking a second navigation bar above marimo's
   built-in static banner, the page enhances marimo's native
   ``[data-testid="static-notebook-banner"]`` with **Edit in browser**,
   **marimo.app**, and a compact **GitHub** link alongside marimo's native
   **Run or Edit** dialog (which provides local ``uv``/``pip``/``conda``
   commands, **Open in molab**, **Copy code**, and **Download**). For
   ``--no-include-code`` app pages (where marimo omits its static banner),
   a matching marimo-styled sky banner provides the same actions.
2. An editable WebAssembly (Pyodide) HTML page (``_site/edit/<name>.html``)
   decorated with a matching slim marimo-styled top bar linking back to
   **Saved output**, **marimo.app**, and **GitHub**.
3. Rendered HTML guide pages for ``README.md`` (``_site/index.html``) and
   ``examples/README.md`` (``_site/examples/index.html``) with rewritten links.
"""

from __future__ import annotations

import ast
import json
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
BANNER_STYLE = (
    '<style id="ihds-banner-style">'
    '[data-testid="static-notebook-banner"]{flex-wrap:wrap;row-gap:.5rem}'
    ".ihds-banner-actions{display:inline-flex;flex-wrap:wrap;align-items:center;gap:.5rem}"
    ".ihds-banner-inline-btn{display:inline-flex;align-items:center;gap:.3rem;text-decoration:none!important;"
    "white-space:nowrap;cursor:pointer}"
    ".ihds-banner-inline-btn svg,.ihds-banner-btn svg{flex:none;width:13px;height:13px}"
    ".ihds-banner-links{display:inline-flex;flex-wrap:wrap;align-items:center;gap:.35rem}"
    ".ihds-banner-link{color:inherit;font-weight:500;text-decoration:underline;text-underline-offset:2px}"
    ".ihds-banner-link:hover{opacity:.8}"
    ".ihds-banner-sep{opacity:.45;user-select:none}"
    ".ihds-banner{position:relative;z-index:1;flex:none;display:flex;flex-wrap:wrap;"
    "align-items:center;justify-content:space-between;gap:.5rem 1rem;padding:.5rem 1rem;"
    "background:var(--sky-2,#f1fafd);color:var(--sky-11,#00749e);"
    "border-bottom:1px solid var(--sky-7,#8dcae3);"
    "font:400 .875rem/1.25rem var(--marimo-text-font,var(--text-font,system-ui,sans-serif))}"
    ".ihds-banner-btn{display:inline-flex;align-items:center;justify-content:center;gap:.3rem;"
    "box-sizing:border-box;height:1.75rem;padding:0 .5rem;border-radius:.375rem;"
    "border:1px solid var(--border,color-mix(in srgb,currentColor 28%,transparent));"
    "background:var(--background,Canvas);color:var(--foreground,CanvasText);"
    "font-size:.75rem;line-height:1rem;font-weight:500;text-decoration:none;white-space:nowrap;"
    "box-shadow:0 1px 2px 0 rgb(0 0 0/.05);"
    "transition:background-color .15s ease,border-color .15s ease,color .15s ease}"
    ".ihds-banner-btn:hover{background:var(--accent,color-mix(in srgb,CanvasText 8%,Canvas));"
    "color:var(--accent-foreground,CanvasText);border-color:var(--primary,currentColor)}"
    ".ihds-banner a:focus-visible,[data-testid=\"static-notebook-banner\"] a:focus-visible{"
    "outline:2px solid var(--ring,Highlight);outline-offset:2px}"
    "@media (max-width:640px){"
    ".ihds-banner,[data-testid=\"static-notebook-banner\"]{padding:.4rem .65rem;gap:.35rem .5rem;font-size:.8rem;line-height:1.15rem}"
    ".ihds-banner-actions{gap:.35rem}"
    "}"
    "@media print{.ihds-banner{display:none}}"
    "</style>"
)
FALLBACK_STATIC_LAYOUT = (
    "<style>body{display:flex;flex-direction:column;height:100dvh;margin:0}"
    "#root{position:relative;flex:1;min-height:0;overflow:auto;transform:translateZ(0)}</style>"
)
EDITOR_LAYOUT = (
    "<style>body{display:flex;flex-direction:column;height:100dvh;margin:0}"
    "#root{position:relative;flex:1;min-height:0}</style>"
)
NAV_ICONS = {
    "edit": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'
        '<path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/>'
        '<path d="m18.5 2.5 3 3L12 15l-4 1 1-4Z"/></svg>'
    ),
    "external": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'
        '<path d="M15 3h6v6"/><path d="M10 14 21 3"/>'
        '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/></svg>'
    ),
    "saved": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/>'
        '<polyline points="14 2 14 8 20 8"/></svg>'
    ),
}


def banner_button(href: str, label: str, icon: str = "", *, external: bool = False) -> str:
    attrs = f'href="{escape(href, quote=True)}"'
    if external:
        attrs += ' target="_blank" rel="noopener noreferrer"'
    return f'<a {attrs} class="ihds-banner-btn">{NAV_ICONS.get(icon, "")}<span>{escape(label)}</span></a>'


def fallback_banner(status_html: str, actions: tuple[str, ...]) -> str:
    nav_links = (
        '<span class="ihds-banner-links">'
        f'<a href="{escape(SOURCE_URL, quote=True)}" target="_blank" rel="noopener noreferrer" '
        'class="ihds-banner-link">GitHub</a>'
        '<span class="ihds-banner-sep" aria-hidden="true">|</span>'
        f"<span>{status_html}</span>"
        "</span>"
    )
    action_group = f'<span class="ihds-banner-actions">{"".join(actions)}</span>'
    return f'<nav class="ihds-banner" aria-label="Notebook navigation">{nav_links}{action_group}</nav>'


def enhance_static_banner_script(edit_href: str, marimo_app_href: str) -> str:
    """Return an inline script that injects Edit in browser, marimo.app, and GitHub into marimo's native banner."""
    cfg = json.dumps(
        {
            "editHref": edit_href,
            "marimoAppHref": marimo_app_href,
            "githubHref": SOURCE_URL,
            "editIcon": NAV_ICONS["edit"],
            "externalIcon": NAV_ICONS["external"],
        }
    ).replace("</", "<\\/")
    return (
        '<script id="ihds-banner-enhance">(function(){'
        f"var C={cfg};"
        "function makeLink(href,text,ext){"
        'var a=document.createElement("a");a.href=href;a.textContent=text;a.className="ihds-banner-link";'
        'if(ext){a.target="_blank";a.rel="noopener noreferrer";}return a;}'
        "function makeSep(ch){"
        'var s=document.createElement("span");s.className="ihds-banner-sep";'
        's.setAttribute("aria-hidden","true");s.textContent=ch;return s;}'
        "function makeBtn(cls,href,label,iconSvg,ext,tag){"
        'var a=document.createElement("a");a.href=href;a.className=cls+" ihds-banner-inline-btn";'
        'a.setAttribute("data-ihds",tag);'
        'if(ext){a.target="_blank";a.rel="noopener noreferrer";}'
        'a.innerHTML=iconSvg+"<span></span>";a.lastChild.textContent=label;return a;}'
        "function enhance(){"
        'var banner=document.querySelector(\'[data-testid="static-notebook-banner"]\');'
        'if(!banner)return false;'
        'var trigger=banner.querySelector(\'[data-testid="static-notebook-dialog-trigger"]\');'
        "if(!trigger||!trigger.parentElement)return false;"
        'var left=banner.firstElementChild;'
        'if(left&&!banner.querySelector(\'[data-ihds="nav"]\')){'
        'var wrap=document.createElement("span");wrap.className="ihds-banner-links";wrap.setAttribute("data-ihds","nav");'
        'wrap.appendChild(makeLink(C.githubHref,"GitHub",true));'
        'wrap.appendChild(makeSep("|"));'
        'wrap.appendChild(document.createTextNode(" "));'
        "left.insertBefore(wrap,left.firstChild);}"
        'var box=trigger.parentElement;box.classList.add("ihds-banner-actions");'
        'if(!box.querySelector(\'[data-ihds="edit"]\')){'
        'box.insertBefore(makeBtn(trigger.className,C.editHref,"Edit in browser",C.editIcon,false,"edit"),trigger);}'
        'if(!box.querySelector(\'[data-ihds="marimo-app"]\')){'
        'box.insertBefore(makeBtn(trigger.className,C.marimoAppHref,"marimo.app",C.externalIcon,true,"marimo-app"),trigger);}'
        "return true;}"
        'if(!enhance()){var obs=new MutationObserver(function(){enhance();});'
        'obs.observe(document.documentElement,{childList:true,subtree:true});}'
        "})();</script>"
    )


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
            tab_length=2,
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
    export_env = {**os.environ, "MPLBACKEND": os.environ.get("MPLBACKEND", "Agg")}

    for source in sorted(notebooks):
        page = site / pages[source]
        editor = site / "edit" / page.name
        hide_code = source in HIDE_CODE_NOTEBOOKS
        code_flag = "--no-include-code" if hide_code else "--include-code"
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
        edit_href = f"../edit/{quote(editor.name)}"
        marimo_app_href = f"https://marimo.app/github.com/{blob}"
        molab_href = f"https://molab.marimo.io/github/{blob}"
        if hide_code:
            # Marimo omits its native static banner under --no-include-code, so render a matching sky banner.
            app_banner = fallback_banner(
                'Static <a href="https://github.com/marimo-team/marimo" target="_blank" '
                'rel="noopener noreferrer" class="ihds-banner-link">marimo</a> app',
                (
                    banner_button(edit_href, "Edit in browser", "edit"),
                    banner_button(marimo_app_href, "marimo.app", "external", external=True),
                    banner_button(molab_href, "molab", "external", external=True),
                ),
            )
            add_navigation(page, app_banner, BANNER_STYLE + FALLBACK_STATIC_LAYOUT)
        else:
            # Keep marimo's native [data-testid="static-notebook-banner"] and inject Edit in browser + marimo.app.
            add_navigation(
                page,
                "",
                BANNER_STYLE + enhance_static_banner_script(edit_href, marimo_app_href),
            )
        editor_banner = fallback_banner(
            'Interactive <a href="https://github.com/marimo-team/marimo" target="_blank" '
            'rel="noopener noreferrer" class="ihds-banner-link">marimo</a> WASM editor',
            (
                banner_button(f"../notebooks/{quote(page.name)}", "Saved output", "saved"),
                banner_button(marimo_app_href, "marimo.app", "external", external=True),
            ),
        )
        # Fit the absolutely positioned editor beneath the slim marimo-styled top bar.
        add_navigation(editor, editor_banner, BANNER_STYLE + EDITOR_LAYOUT)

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
