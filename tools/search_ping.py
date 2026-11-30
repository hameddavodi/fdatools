"""Tell search engines which docs pages changed after a deploy.

Two commands, standard library only:

``changed OLD NEW``
    Compare two ``sitemap.xml`` files and print every URL that is new in NEW or
    whose ``<lastmod>`` moved. OLD may be missing or empty (first deploy).

``indexnow URLS_FILE``
    Send the URLs in URLS_FILE (one per line) to IndexNow, which shares them
    with Bing, Yandex, Seznam and others. The key is public by design: the
    same key is served at ``<site>/<key>.txt`` to prove the site is ours.
    Google does not use IndexNow; the docs workflow submits the sitemap to
    Google Search Console instead.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

INDEXNOW_ENDPOINT = "https://api.indexnow.org/indexnow"
_URL_BLOCK = re.compile(r"<url>(.*?)</url>", re.DOTALL)
_LOC = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>")
_LASTMOD = re.compile(r"<lastmod>\s*([^<\s]+)\s*</lastmod>")
_KEY = re.compile(r"[A-Za-z0-9-]{8,128}")


def read_sitemap(path: Path) -> dict[str, str]:
    """Map each ``<loc>`` of a sitemap to its ``<lastmod>`` ("" when absent).

    A sitemap is simple and comes from our own build, so a regular expression
    is enough and avoids parsing XML from the network with a full XML parser.
    """
    if not path.is_file():
        return {}
    entries: dict[str, str] = {}
    for block in _URL_BLOCK.findall(path.read_text(encoding="utf-8", errors="replace")):
        loc = _LOC.search(block)
        if loc:
            lastmod = _LASTMOD.search(block)
            entries[loc.group(1)] = lastmod.group(1) if lastmod else ""
    return entries


def changed_urls(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """Return the URLs of ``new`` that are absent from ``old`` or have a new date."""
    return [url for url, lastmod in new.items() if old.get(url) != lastmod]


def submit_indexnow(urls: list[str], key: str, key_location: str) -> None:
    """Send ``urls`` to IndexNow, retrying while the new deploy propagates."""
    host = urlsplit(key_location).hostname
    if not host:
        raise SystemExit(f"bad key location: {key_location}")
    foreign = [url for url in urls if urlsplit(url).hostname != host]
    if foreign:
        raise SystemExit(f"URLs outside {host}: {foreign}")
    body = json.dumps(
        {"host": host, "key": key, "keyLocation": key_location, "urlList": urls}
    ).encode()
    for attempt in range(1, 6):
        request = urllib.request.Request(
            INDEXNOW_ENDPOINT,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
                print(f"IndexNow accepted {len(urls)} URLs (HTTP {response.status})")
                return
        except urllib.error.HTTPError as error:
            # 403 means the key file is not visible yet: GitHub Pages can take a
            # minute to serve a fresh deploy. 429 means slow down. Retry both.
            if error.code not in (403, 429) or attempt == 5:
                raise SystemExit(f"IndexNow refused the URLs: HTTP {error.code}") from error
        print(f"IndexNow not ready (attempt {attempt}), waiting")
        time.sleep(30 * attempt)


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    changed = commands.add_parser("changed", help="list URLs that changed between sitemaps")
    changed.add_argument("old", type=Path)
    changed.add_argument("new", type=Path)
    indexnow = commands.add_parser("indexnow", help="send changed URLs to IndexNow")
    indexnow.add_argument("urls_file", type=Path)
    indexnow.add_argument("--key", required=True)
    indexnow.add_argument("--key-location", required=True)
    args = parser.parse_args(argv)

    if args.command == "changed":
        for url in changed_urls(read_sitemap(args.old), read_sitemap(args.new)):
            print(url)
        return 0

    if not _KEY.fullmatch(args.key):
        raise SystemExit("IndexNow key must be 8-128 letters, digits or dashes")
    urls = [line.strip() for line in args.urls_file.read_text().splitlines() if line.strip()]
    if not urls:
        print("No changed pages: nothing to send to IndexNow")
        return 0
    # IndexNow takes at most 10,000 URLs per request; the docs have about 30.
    submit_indexnow(urls[:10_000], args.key, args.key_location)
    return 0


if __name__ == "__main__":
    sys.exit(main())
