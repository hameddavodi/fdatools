"""Tests for the docs search-engine tools: ``tools/search_ping.py`` and the built site."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "search_ping.py"

_spec = importlib.util.spec_from_file_location("search_ping", TOOL)
assert _spec is not None
assert _spec.loader is not None
sp = importlib.util.module_from_spec(_spec)
sys.modules["search_ping"] = sp
_spec.loader.exec_module(sp)

SITE = "https://example.github.io/docs/"


def _sitemap(path: Path, entries: dict[str, str]) -> Path:
    urls = "".join(
        f"<url><loc>{loc}</loc>" + (f"<lastmod>{mod}</lastmod>" if mod else "") + "</url>"
        for loc, mod in entries.items()
    )
    path.write_text(f'<?xml version="1.0"?><urlset>{urls}</urlset>', encoding="utf-8")
    return path


def test_read_sitemap_missing_file_is_empty(tmp_path: Path) -> None:
    assert sp.read_sitemap(tmp_path / "absent.xml") == {}


def test_changed_lists_new_and_redated_pages_only(tmp_path: Path) -> None:
    old = _sitemap(
        tmp_path / "old.xml",
        {SITE: "2026-01-01", f"{SITE}a/": "2026-01-01", f"{SITE}gone/": "2026-01-01"},
    )
    new = _sitemap(
        tmp_path / "new.xml",
        {SITE: "2026-01-01", f"{SITE}a/": "2026-02-01", f"{SITE}b/": ""},
    )
    assert sp.changed_urls(sp.read_sitemap(old), sp.read_sitemap(new)) == [
        f"{SITE}a/",
        f"{SITE}b/",
    ]


def test_first_deploy_sends_every_page(tmp_path: Path) -> None:
    new = _sitemap(tmp_path / "new.xml", {SITE: "2026-01-01", f"{SITE}a/": "2026-01-01"})
    assert sp.changed_urls({}, sp.read_sitemap(new)) == [SITE, f"{SITE}a/"]


def test_indexnow_rejects_urls_of_another_host() -> None:
    with pytest.raises(SystemExit, match="outside"):
        sp.submit_indexnow(["https://evil.example/x"], "abcdef123456", f"{SITE}key.txt")


def test_indexnow_rejects_a_malformed_key(tmp_path: Path) -> None:
    urls = tmp_path / "urls.txt"
    urls.write_text(f"{SITE}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="key"):
        sp.main(["indexnow", str(urls), "--key", "bad key!", "--key-location", f"{SITE}k.txt"])


def test_indexnow_with_no_changes_sends_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    urls = tmp_path / "urls.txt"
    urls.write_text("\n", encoding="utf-8")
    assert sp.main(["indexnow", str(urls), "--key", "abcdef123456", "--key-location", SITE]) == 0
    assert "nothing to send" in capsys.readouterr().out


def test_indexnow_key_file_is_published() -> None:
    """The key in the docs workflow must be served from docs/<key>.txt."""
    workflow = (REPO_ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    key = next(
        line.split(":", 1)[1].strip()
        for line in workflow.splitlines()
        if line.strip().startswith("INDEXNOW_KEY:")
    )
    assert (REPO_ROOT / "docs" / f"{key}.txt").read_text(encoding="utf-8") == key


def test_search_console_verification_file_is_kept() -> None:
    """Deploys replace the whole site, so the Google verification file lives in docs/."""
    assert list((REPO_ROOT / "docs").glob("google*.html")), "Search Console would lose access"
