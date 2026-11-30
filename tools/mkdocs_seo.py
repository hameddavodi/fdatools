"""MkDocs hook that helps search engines and AI assistants understand the docs.

It does four things, with no extra dependency:

- gives every page a ``<lastmod>`` date in ``sitemap.xml`` taken from git, so a
  date only moves when the page (or, for API pages, the source code) changes;
- gives every page its own meta description: the ``description`` front matter,
  or else the first paragraph of the page;
- marks internal developer notes (``dev/``) as ``noindex`` and keeps them
  out of ``sitemap.xml`` and ``llms.txt``;
- writes ``llms.txt``, a short Markdown index of the site for AI tools
  (https://llmstxt.org);
- leaves everything else to the theme overrides in ``overrides/main.html``.

MkDocs renders templates without autoescaping, so descriptions are stored
HTML-escaped in ``page.meta`` and kept as plain text for ``llms.txt``.
"""

from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path
from typing import Any

from mkdocs.config.defaults import MkDocsConfig
from mkdocs.structure.files import Files
from mkdocs.structure.nav import Navigation
from mkdocs.structure.pages import Page

_MAX_DESCRIPTION = 160
_MIN_DESCRIPTION = 40
_PRIVATE_PREFIXES = ("dev/",)
_FIRST_PARAGRAPH = re.compile(r"<p>(.*?)</p>", re.DOTALL)
_TAG = re.compile(r"<[^>]+>")

_descriptions: dict[str, str] = {}
_nav: Navigation | None = None


def _git_date(root: Path, paths: list[str]) -> str | None:
    """Return the date (YYYY-MM-DD) of the last commit that touched ``paths``."""
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%cs", "--", *paths],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    date = result.stdout.strip()
    return date if result.returncode == 0 and date else None


def _shorten(text: str) -> str:
    """Cut ``text`` at a word boundary so it fits a search result snippet."""
    if len(text) <= _MAX_DESCRIPTION:
        return text
    cut = text[: _MAX_DESCRIPTION - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "…"


def on_nav(nav: Navigation, config: MkDocsConfig, files: Files) -> Navigation:
    """Keep the navigation so ``llms.txt`` can follow its order."""
    global _nav
    _nav = nav
    _descriptions.clear()
    return nav


def _is_private(page: Page) -> bool:
    """Tell whether ``page`` is an internal note that search engines should skip."""
    return page.file.src_uri.startswith(_PRIVATE_PREFIXES)


def on_page_markdown(markdown: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    """Set the sitemap date of ``page`` from git history; hide internal notes."""
    if _is_private(page):
        page.meta["robots"] = "noindex"
    root = Path(config.config_file_path).parent
    source = Path(config.docs_dir) / page.file.src_path
    paths = [str(source.relative_to(root))]
    if page.file.src_uri.startswith("api/"):
        # API pages are rendered from docstrings, so source changes count too.
        paths.append("src")
    date = _git_date(root, paths)
    if date:
        page.update_date = date
    return markdown


def on_page_content(html_text: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    """Give ``page`` its own meta description."""
    description = str(page.meta.get("description") or "").strip()
    if not description:
        match = _FIRST_PARAGRAPH.search(html_text)
        if match:
            text = html.unescape(_TAG.sub("", match.group(1)))
            text = " ".join(text.split())
            if len(text) >= _MIN_DESCRIPTION:
                description = _shorten(text)
    if not description:
        description = config.site_description or ""
    _descriptions[page.file.src_uri] = description
    page.meta["description"] = html.escape(description, quote=True)
    return html_text


def _llms_lines(config: MkDocsConfig) -> list[str]:
    """Build the lines of ``llms.txt`` from the navigation."""
    extra: dict[str, Any] = dict(config.extra)
    lines = [f"# {config.site_name}", "", f"> {config.site_description}", ""]
    if extra.get("llms_details"):
        lines += [str(extra["llms_details"]).strip(), ""]
    if config.repo_url:
        lines += [f"Source code: {config.repo_url}", ""]
    sections: dict[str, list[str]] = {}
    for page in _nav.pages if _nav else []:
        if not page.canonical_url or _is_private(page):
            continue
        section = page.parent.title if page.parent and page.parent.title else "Docs"
        title = page.title or page.file.name
        description = _descriptions.get(page.file.src_uri, "")
        entry = f"- [{title}]({page.canonical_url})"
        sections.setdefault(section, []).append(f"{entry}: {description}" if description else entry)
    for section, entries in sections.items():
        lines += [f"## {section}", "", *entries, ""]
    return lines


def on_post_build(config: MkDocsConfig) -> None:
    """Write ``llms.txt`` next to ``sitemap.xml``."""
    target = Path(config.site_dir) / "llms.txt"
    target.write_text("\n".join(_llms_lines(config)), encoding="utf-8")
