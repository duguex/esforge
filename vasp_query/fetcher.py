"""Fetch VASP wiki data. Updates data/raw/vasp_wiki_all_data.json."""

import json
import time
import hashlib
import logging
from pathlib import Path
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup
from urllib.parse import quote, unquote, urljoin

from vasp_query._common import RAW_DIR, DATA_DIR

_RAW_WIKI = RAW_DIR / "vasp_wiki_all_data.json"
_RAW_META = RAW_DIR / "_meta.json"
_BASE = "https://vasp.at/wiki/"
logger = logging.getLogger(__name__)

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": _UA})
    return s


def list_all_pages() -> list[str]:
    """Get all page titles from the VASP wiki via Special:AllPages (A-Z)."""
    seen: set[str] = set()
    pages: list[str] = []
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    for char in alphabet:
        url = f"{_BASE}Special:AllPages?from={char}"
        while url:
            logger.info("  listing: %s", url.split("=")[-1][:30])
            r = _session().get(url, timeout=15)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            div = soup.find("div", {"id": "mw-content-text"})
            if div:
                for a in div.find_all("a", href=True):
                    href = a["href"]
                    # Skip Special: pages and non-wiki links
                    if not href.startswith("/wiki/") or "/wiki/Special:" in href:
                        continue
                    name = href.split("/wiki/", 1)[-1]
                    # Skip anchors and non-page links
                    if "#" in name or "?" in name or not name:
                        continue
                    if name not in seen:
                        seen.add(name)
                        pages.append(name)
            # Next page
            next_link = (
                soup.find("a", string=lambda t: t and "Next page" in t)
                or soup.find("a", string=">")
            )
            url = urljoin(_BASE, next_link["href"]) if next_link else None
            time.sleep(0.5)
    return pages


def _page_url(title: str) -> str:
    """Build a canonical wiki URL from either URL-encoded or plain titles."""
    return _BASE + quote(unquote(title).replace(" ", "_"), safe="/")


def fetch_page(title: str) -> dict | None:
    """Fetch a single page's content from the VASP wiki."""
    url = _page_url(title)
    try:
        r = _session().get(url, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        h1 = soup.find("h1", {"class": "firstHeading"})
        title_text = h1.get_text().strip() if h1 else title
        div = soup.find("div", {"id": "mw-content-text"})
        if div:
            for ed in div.find_all("div", {"class": "mw-editsection"}):
                ed.decompose()
            content = div.get_text(separator="\\n", strip=True)
        else:
            content = ""
        return {"title": title_text, "url": url, "content": content}
    except Exception as e:
        logger.warning("  failed: %s (%s)", title, e)
        return None


def fetch_all() -> int:
    """Scrape all VASP wiki pages and save to raw data file."""
    logger.info("Fetching VASP wiki page list...")
    titles = list_all_pages()
    logger.info("Found %d pages. Fetching content...", len(titles))

    from tqdm import tqdm
    data: list[dict] = []
    for title in tqdm(titles, desc="Fetching wiki pages", unit="page"):
        page = fetch_page(title)
        if page:
            data.append(page)
        time.sleep(0.5)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(_RAW_WIKI, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    _write_meta(len(data), titles)
    logger.info("Saved %d pages to %s", len(data), _RAW_WIKI)
    return len(data)


def _normalize_title(title: str) -> str:
    """Match MediaWiki's space/underscore spelling to scraped page titles."""
    from urllib.parse import unquote
    return unquote(title).replace("_", " ").strip()


def _list_all_pages_api() -> list[str]:
    """List every main-namespace page, following MediaWiki continuation tokens."""
    pages: list[str] = []
    continue_params: dict[str, str | int] = {}
    with _session() as s:
        while True:
            params = {
                "action": "query", "list": "allpages", "aplimit": "max",
                "format": "json", **continue_params,
            }
            r = s.get(f"{_BASE}api.php", params=params, timeout=15)
            r.raise_for_status()
            payload = r.json()
            pages.extend(p["title"] for p in payload.get("query", {}).get("allpages", []))
            apcontinue = payload.get("continue", {}).get("apcontinue")
            if not apcontinue:
                return pages
            continue_params = {"apcontinue": apcontinue}


def _last_modified() -> str:
    """Return the latest remote change timestamp, or an empty string on failure."""
    try:
        with _session() as s:
            rc = s.get(
                f"{_BASE}api.php",
                params={"action": "query", "list": "recentchanges",
                        "rcprop": "timestamp", "rclimit": 1, "format": "json"},
                timeout=15,
            )
            rc.raise_for_status()
            changes = rc.json().get("query", {}).get("recentchanges", [])
            return changes[0]["timestamp"] if changes else ""
    except Exception as exc:
        logger.warning("Could not read latest wiki change timestamp: %s", exc)
        return ""


def fetch_incremental() -> dict:
    """Fetch only missing pages and remove deleted ones without a full scrape.

    Existing content is retained verbatim. A failed page fetch aborts before
    either the raw data or its metadata is replaced.
    """
    remote_titles = _list_all_pages_api()
    remote_by_norm = {_normalize_title(t): t for t in remote_titles}
    if len(remote_by_norm) != len(remote_titles):
        raise RuntimeError("Remote allpages returned duplicate normalized titles")

    existing = json.loads(_RAW_WIKI.read_text(encoding="utf-8")) if _RAW_WIKI.exists() else []
    merged: dict[str, dict] = {}
    for item in existing:
        norm = _normalize_title(item.get("title", ""))
        if norm in remote_by_norm:
            merged[norm] = item
        else:
            logger.info("Removing deleted wiki page: %s", item.get("title"))

    missing = sorted(set(remote_by_norm) - set(merged))
    logger.info("Incremental fetch: retaining %d pages, fetching %d new pages",
                len(merged), len(missing))
    from tqdm import tqdm
    for norm in tqdm(missing, desc="Fetching new wiki pages", unit="page"):
        remote_title = remote_by_norm[norm]
        page = fetch_page(remote_title.replace(" ", "_"))
        if not page or not page.get("content"):
            raise RuntimeError(f"Failed to fetch required wiki page: {remote_title}")
        page["title"] = remote_title.replace(" ", "_")
        page["url"] = _page_url(page["title"])
        merged[norm] = page

    if len(merged) != len(remote_titles):
        raise RuntimeError(
            f"Merged page count {len(merged)} does not match remote count {len(remote_titles)}"
        )
    data = [merged[norm] for norm in sorted(merged)]
    titles = [item["title"] for item in data]
    _write_meta(len(data), titles, last_modified=_last_modified())

    # Replace the raw data only after both fetch and metadata succeed.
    temporary = _RAW_WIKI.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(_RAW_WIKI)
    logger.info("Saved %d pages (%d added, %d removed)",
                len(data), len(missing), len(existing) - len(data) + len(missing))
    return {"page_count": len(data), "new_count": len(missing),
            "removed_count": len(existing) - len(data) + len(missing)}


def fetch_check() -> dict:
    """Check remote wiki for changes via MediaWiki API (fast, ~2s).

    Returns dict with keys: page_count, last_modified, changed.
    """
    meta = _read_meta()
    remote_titles = _list_all_pages_api()
    remote_last_modified = _last_modified()
    local_count = meta.get("page_count", 0)
    local_titles = set(meta.get("page_titles", []))
    remote_norm = {_normalize_title(t) for t in remote_titles}
    local_norm = {_normalize_title(t) for t in local_titles}
    new_pages = sorted(remote_norm - local_norm)
    removed_pages = sorted(local_norm - remote_norm)
    changed = bool(new_pages) or bool(removed_pages) or remote_last_modified != meta.get("last_modified", "")
    return {
        "page_count": len(remote_titles),
        "last_page_count": local_count,
        "last_modified": remote_last_modified,
        "new_page_count": len(new_pages),
        "removed_page_count": len(removed_pages),
        "new_pages": new_pages,
        "removed_pages": removed_pages,
        "changed": changed,
    }


def _write_meta(count: int, titles: list[str], last_modified: str | None = None) -> None:
    """Write fetch metadata with page list hash."""
    h = hashlib.md5("".join(titles).encode()).hexdigest()
    if last_modified is None:
        last_modified = _last_modified()
    meta = {
        "last_fetch": datetime.now(timezone.utc).isoformat(),
        "last_modified": last_modified,
        "page_count": count,
        "page_titles_md5": h,
        "page_titles": titles,
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(_RAW_META, "w") as f:
        json.dump(meta, f, indent=2)


def _read_meta() -> dict:
    if _RAW_META.exists():
        return json.loads(_RAW_META.read_text())
    return {}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Refresh the VASP wiki raw data.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--incremental", action="store_true",
                      help="fetch only missing pages and remove deleted pages")
    mode.add_argument("--check", action="store_true", help="report remote changes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.check:
        print(json.dumps(fetch_check(), indent=2, ensure_ascii=False))
    else:
        result = fetch_incremental() if args.incremental else {"page_count": fetch_all()}
        print(json.dumps(result, indent=2, ensure_ascii=False))
