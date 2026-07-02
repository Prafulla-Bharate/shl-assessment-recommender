"""
Scrapes the SHL product catalog (Individual Test Solutions only) into
data/catalog.json.

The catalog listing is paginated and rendered client-side, so we drive a
real browser with Playwright rather than plain requests. For each listed
assessment we also visit its detail page to pull description/duration.

Usage:
    playwright install chromium   # one-time
    python scraper/scrape_shl.py --out ../data/catalog.json

Notes:
  - The listing is restricted to "Individual Test Solutions" via type=1,
    per the assignment brief (Pre-packaged Job Solutions are out of scope).
  - Selectors below match SHL's catalog table as of the time this was
    written. If SHL changes their markup, re-inspect the page in devtools
    and update SELECTORS below - the parsing logic itself (pagination,
    dedup, JSON writing) does not need to change.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

BASE_URL = "https://www.shl.com"
CATALOG_URL = (
    "https://www.shl.com/solutions/products/product-catalog/"
    "?type=1&start={start}"
)
PAGE_SIZE = 12  # SHL's catalog paginates 12 rows per page

SELECTORS = {
    "table_rows": "table tr",
    "name_link": "a",
    "type_badges": "span.product-catalogue__key, span.catalogue__type",
    "remote_yes": ".catalogue__circle.-yes, .-yes",
}

TEST_TYPE_CODE_RE = re.compile(r"^[A-E,K,P,S]$")


@dataclass
class ScrapedItem:
    id: str
    name: str
    url: str
    description: str = ""
    test_type: str = ""
    job_levels: List[str] = field(default_factory=list)
    duration_minutes: Optional[int] = None
    remote_testing: Optional[bool] = None
    adaptive_irt: Optional[bool] = None


def _slug(url: str) -> str:
    return url.rstrip("/").split("/")[-1]


def scrape_listing_page(page, start: int) -> List[dict]:
    page.goto(CATALOG_URL.format(start=start), wait_until="networkidle", timeout=30000)
    page.wait_for_timeout(500)  # let any lazy JS finish painting rows
    html = page.content()
    soup = BeautifulSoup(html, "html.parser")

    rows_out = []
    for tr in soup.select(SELECTORS["table_rows"]):
        link = tr.select_one(SELECTORS["name_link"])
        if not link or not link.get("href"):
            continue
        href = link["href"]
        if "/product-catalog/view/" not in href:
            continue  # skip nav/other links picked up by a loose selector

        name = link.get_text(strip=True)
        full_url = urljoin(BASE_URL, href)

        cells = tr.find_all("td")
        remote = None
        adaptive = None
        if len(cells) >= 3:
            remote = bool(cells[1].select_one(".-yes"))
            adaptive = bool(cells[2].select_one(".-yes"))

        type_codes = "".join(
            sorted(set(
                badge.get_text(strip=True)
                for badge in tr.select(SELECTORS["type_badges"])
                if TEST_TYPE_CODE_RE.match(badge.get_text(strip=True))
            ))
        )

        rows_out.append({
            "name": name,
            "url": full_url,
            "remote_testing": remote,
            "adaptive_irt": adaptive,
            "test_type": type_codes,
        })
    return rows_out


def scrape_detail_page(page, url: str) -> dict:
    page.goto(url, wait_until="networkidle", timeout=30000)
    html = page.content()
    soup = BeautifulSoup(html, "html.parser")

    description = ""
    desc_el = soup.select_one(".product-catalogue-training-calendar__description, article p")
    if desc_el:
        description = desc_el.get_text(" ", strip=True)

    duration_minutes = None
    duration_match = re.search(r"(\d+)\s*minutes", html, re.IGNORECASE)
    if duration_match:
        duration_minutes = int(duration_match.group(1))

    job_levels: List[str] = []
    levels_el = soup.find(string=re.compile("Job level", re.IGNORECASE))
    if levels_el and levels_el.parent:
        sibling_text = levels_el.parent.get_text(" ", strip=True)
        job_levels = [lvl.strip() for lvl in sibling_text.split(":")[-1].split(",") if lvl.strip()]

    return {"description": description, "duration_minutes": duration_minutes, "job_levels": job_levels}


def run(out_path: str, max_pages: int = 60, fetch_details: bool = True, sleep_s: float = 0.3):
    results: dict[str, ScrapedItem] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36"
        )
        page = context.new_page()

        start = 0
        empty_streak = 0
        for _ in range(max_pages):
            rows = scrape_listing_page(page, start)
            if not rows:
                empty_streak += 1
                if empty_streak >= 2:
                    break
            else:
                empty_streak = 0
                for row in rows:
                    item_id = _slug(row["url"])
                    if item_id in results:
                        continue
                    results[item_id] = ScrapedItem(
                        id=item_id,
                        name=row["name"],
                        url=row["url"],
                        test_type=row["test_type"],
                        remote_testing=row["remote_testing"],
                        adaptive_irt=row["adaptive_irt"],
                    )
            start += PAGE_SIZE
            time.sleep(sleep_s)

        if fetch_details:
            for item in results.values():
                try:
                    detail = scrape_detail_page(page, item.url)
                    item.description = detail["description"]
                    item.duration_minutes = detail["duration_minutes"]
                    item.job_levels = detail["job_levels"]
                except Exception as e:  # noqa: BLE001
                    print(f"[warn] failed to fetch detail for {item.url}: {e}")
                time.sleep(sleep_s)

        browser.close()

    items = [asdict(v) for v in results.values()]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(items)} catalog items to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/catalog.json")
    parser.add_argument("--max-pages", type=int, default=60)
    parser.add_argument("--no-details", action="store_true", help="skip per-item detail page fetch (faster)")
    args = parser.parse_args()
    run(args.out, max_pages=args.max_pages, fetch_details=not args.no_details)
