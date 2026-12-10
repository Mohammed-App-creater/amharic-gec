"""Polite crawler for Amharic news sites.

Usage:
    python scripts/scrape_news.py --site bbc --max-pages 3000
    python scripts/scrape_news.py --site voa --max-pages 3000

Output: data/raw/<site>.jsonl with one article per line:
    {"source", "url", "title", "text"}

The crawler is resumable (it skips URLs already in the output file), obeys
robots.txt and waits between requests. Site layouts change — if a site returns
0 articles, open one article in the browser, inspect it, and update
`article_pattern` / `content_selector` in SITES below.
"""
from __future__ import annotations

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
}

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
    is_article = re.compile(cfg["article_pattern"])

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
    with out_path.open("a", encoding="utf-8") as out:
        while queue and len(visited) < max_pages:
            url = queue.popleft()
            if url in visited:
                continue
            visited.add(url)
            if len(visited) % 10 == 0:
                print(f"[{site}] visited {len(visited)} pages, saved {saved} new articles "
                      f"(total in file: {len(seen_articles)})", flush=True)
            if robots and not robots.can_fetch(HEADERS["User-Agent"], url):
                continue
            try:
                r = session.get(url, timeout=20)
                if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
                    continue
            except requests.RequestException as e:
                print(f"[skip] {url}: {e}")
                continue

            html = r.text
            if is_article.match(url) and url not in seen_articles:
                title, text = extract(html, cfg["content_selector"])
                if text:
                    out.write(json.dumps({"source": site, "url": url,
                                          "title": title, "text": text},
                                         ensure_ascii=False) + "\n")
                    out.flush()
                    seen_articles.add(url)
                    saved += 1

            for a in BeautifulSoup(html, "lxml").find_all("a", href=True):
                link, _ = urldefrag(urljoin(url, a["href"]))
                link = link.split("?")[0].rstrip("/") if not link.endswith(".html") else link.split("?")[0]
                if allow.match(link) and link not in visited:
                    # articles first, so we spend the page budget on content
                    (queue.appendleft if is_article.match(link) else queue.append)(link)
            time.sleep(delay)

    print(f"[{site}] done: {saved} new articles -> {out_path}")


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
