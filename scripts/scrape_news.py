"""Polite crawler for Amharic news sites.

Usage:
    python scripts/scrape_news.py --site bbc --max-pages 3000
    python scripts/scrape_news.py --site voa --max-pages 3000
    python scripts/scrape_news.py --site fana --max-pages 3000   # also: ena, dw

Output: data/raw/<site>.jsonl with one article per line:
    {"source", "url", "title", "text"}

The crawler is resumable (it skips URLs already in the output file), obeys
robots.txt and waits between requests. Site layouts change — if a site returns
0 articles, open one article in the browser, inspect it, and update
`article_pattern` / `content_selector` in SITES below.
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252, which can't print Fidel
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import json
import re
import socket
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urldefrag, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

try:  # use the operating system's certificate store; it can complete
    import truststore  # incomplete certificate chains (e.g. www.ena.et)
    truststore.inject_into_ssl()
except ImportError:
    pass

SITES = {
    "bbc": {
        "start": ["https://www.bbc.com/amharic"],
        "allow": r"^https://www\.bbc\.com/amharic",
        "article_pattern": r"^https://www\.bbc\.com/amharic/(articles/[a-z0-9]+|news-\d+)$",
        "content_selector": "main",
    },
    "voa": {
        "start": ["https://amharic.voanews.com/"],
        "allow": r"^https://amharic\.voanews\.com/",
        "article_pattern": r"^https://amharic\.voanews\.com/a/[^/]+/\d+\.html$",
        "content_selector": "div.wsw, div#article-content, article",
    },
    # ---- Local / other sites: "auto" mode (article_pattern=None) ----------
    # We don't hard-code their layouts: any page whose paragraphs contain at
    # least AUTO_MIN_CHARS of mostly-Amharic text is saved as an article.
    # Repeated boilerplate is removed later by sentence dedup.
    "fana": {  # fanabc.com now redirects to fanamc.com (Fana Media Corporation)
        "start": ["https://www.fanamc.com/"],
        "allow": r"^https://www\.fanamc\.com/(?!english|afaanoromoo|tigrigna|afar|arabic|somali)",
        "article_pattern": r"^https://www\.fanamc\.com/archives/\d+$",
        "content_selector": "article, div.entry-content, main",
    },
    "ena": {
        "start": ["https://www.ena.et/web/amh/"],
        "allow": r"^https://www\.ena\.et/web/amh",
        "article_pattern": None,
        "content_selector": "article, div.journal-content-article, main",
    },
    "dw": {
        "start": ["https://www.dw.com/am/"],
        "allow": r"^https://www\.dw\.com/am/",
        "article_pattern": None,
        "content_selector": "article, div.rich-text, main",
    },
    # press.et (Addis Zemen) is a JavaScript (Blazor) app: the HTML has no
    # articles until a browser runs it, so it can't be scraped this way.
}

AUTO_MIN_CHARS = 400        # min Amharic paragraph text for an "auto" article
AUTO_MIN_ETHIOPIC = 0.7     # min share of Ethiopic letters in that text


def _ethiopic_share(text: str) -> float:
    letters = [c for c in text if not c.isspace()]
    if not letters:
        return 0.0
    return sum(0x1200 <= ord(c) <= 0x139F for c in letters) / len(letters)

HEADERS = {"User-Agent": "Mozilla/5.0 (academic NLP project; Amharic GEC corpus)"}


def load_seen(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["url"] for line in f if line.strip()}


def extract(html: str, selector: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    title = soup.find("h1")
    title = title.get_text(" ", strip=True) if title else ""
    root = None
    for sel in selector.split(","):
        root = soup.select_one(sel.strip())
        if root:
            break
    root = root or soup
    paras = [p.get_text(" ", strip=True) for p in root.find_all("p")]
    paras = [p for p in paras if len(p) > 20]
    return title, "\n".join(paras)


def crawl(site: str, max_pages: int, delay: float, out_dir: Path) -> None:
    cfg = SITES[site]
    out_path = out_dir / f"{site}.jsonl"
    seen_articles = load_seen(out_path)
    allow = re.compile(cfg["allow"])
    is_article = re.compile(cfg["article_pattern"]) if cfg["article_pattern"] else None

    socket.setdefaulttimeout(30)  # robots.txt fetch has no timeout of its own
    print(f"[{site}] starting from {cfg['start'][0]} (progress every 10 pages, Ctrl+C to stop)", flush=True)
    robots = RobotFileParser()
    root = "{0.scheme}://{0.netloc}".format(urlparse(cfg["start"][0]))
    robots.set_url(root + "/robots.txt")
    try:
        robots.read()
    except Exception:
        robots = None

    session = requests.Session()
    session.headers.update(HEADERS)
    queue = deque(cfg["start"])
    visited: set[str] = set()

    try:
        _crawl_loop(site, cfg, queue, visited, seen_articles, session, robots,
                    allow, is_article, max_pages, delay, out_path)
    except KeyboardInterrupt:
        print(f"\n[{site}] stopped by user. Everything saved so far is kept; "
              "run the same command again to continue.")


def _crawl_loop(site, cfg, queue, visited, seen_articles, session, robots,
                allow, is_article, max_pages, delay, out_path):
    saved = 0
    why = {"robots_blocked": 0, "http_error": 0, "not_html": 0,
           "network_error": 0, "too_little_amharic": 0}
    http_codes: dict[int, int] = {}
    with out_path.open("a", encoding="utf-8") as out:
        while queue and len(visited) < max_pages:
            url = queue.popleft()
            if url in visited:
                continue
            visited.add(url)
            if len(visited) % 10 == 0:
                print(f"[{site}] visited {len(visited)} pages, saved {saved} new articles "
                      f"(total in file: {len(seen_articles)})", flush=True)
            first_page = len(visited) == 1
            if robots and not robots.can_fetch(HEADERS["User-Agent"], url):
                why["robots_blocked"] += 1
                if first_page:
                    print(f"[{site}] robots.txt does not allow crawling {url}")
                continue
            try:
                r = session.get(url, timeout=20)
            except requests.RequestException as e:
                why["network_error"] += 1
                print(f"[skip] {url}: {type(e).__name__}: {str(e)[:200]}")
                continue
            ctype = r.headers.get("content-type", "")
            if r.status_code != 200:
                why["http_error"] += 1
                http_codes[r.status_code] = http_codes.get(r.status_code, 0) + 1
                if first_page or why["http_error"] <= 3:
                    print(f"[{site}] HTTP {r.status_code} for {url} (final url: {r.url})")
                continue
            if "text/html" not in ctype:
                why["not_html"] += 1
                if first_page:
                    print(f"[{site}] not HTML ({ctype}) for {url}")
                continue
            if first_page:
                n_links = r.text.count("<a ")
                print(f"[{site}] first page OK: {len(r.text):,} chars, {n_links} links, "
                      f"final url {r.url}")

            if "charset" not in r.headers.get("content-type", "").lower():
                r.encoding = "utf-8"  # Amharic sites are UTF-8; default latin-1 garbles Fidel
            html = r.text
            if url not in seen_articles and (is_article is None or is_article.match(url)):
                title, text = extract(html, cfg["content_selector"])
                if is_article is None and (len(text) < AUTO_MIN_CHARS
                                           or _ethiopic_share(text) < AUTO_MIN_ETHIOPIC):
                    text = ""
                    why["too_little_amharic"] += 1
                if text:
                    out.write(json.dumps({"source": site, "url": url,
                                          "title": title, "text": text},
                                         ensure_ascii=False) + "\n")
                    out.flush()
                    seen_articles.add(url)
                    saved += 1

            for a in BeautifulSoup(html, "lxml").find_all("a", href=True):
                link, _ = urldefrag(urljoin(r.url, a["href"]))
                link = link.split("?")[0].rstrip("/") if not link.endswith(".html") else link.split("?")[0]
                if allow.match(link) and link not in visited:
                    # articles first, so we spend the page budget on content
                    first = is_article is not None and is_article.match(link)
                    (queue.appendleft if first else queue.append)(link)
            time.sleep(delay)

    print(f"[{site}] done: {saved} new articles -> {out_path}")
    print(f"[{site}] pages visited: {len(visited)}, skipped: {why}"
          + (f", HTTP codes: {http_codes}" if http_codes else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices=SITES, required=True)
    ap.add_argument("--max-pages", type=int, default=2000)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crawl(args.site, args.max_pages, args.delay, args.out_dir)


if __name__ == "__main__":
    main()
