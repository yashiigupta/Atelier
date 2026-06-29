import asyncio
import json
import re
import urllib.parse
from bs4 import BeautifulSoup
from typing import List, Optional
from app.schemas.fashion import Product
from app.tools.search import fetch_engine

from app.core.logging_config import get_logger

log = get_logger(__name__)

# NOTE: We intentionally do NOT substitute stock/fallback images. A product
# with image_url == "" is excluded from visual re-ranking, so the 35% visual
# FARS component is only ever computed against the REAL product photo.

# Candidate-pool depth. Deeper pool => higher recall: the exact product is far
# more likely to appear if we pull several result pages. FashionCLIP scores the
# whole pool in <1s, so depth is cheap on the ranking side.
PAGES_PER_MARKETPLACE = 3
RESULTS_PER_MARKETPLACE = 48


def _dedupe(products: List[Product]) -> List[Product]:
    """Removes duplicate products (same URL path) while preserving order."""
    seen, unique = set(), []
    for p in products:
        key = p.url.split("?")[0]
        if key and key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


class MarketplaceScraper:
    """Base: thin wrapper around the shared fetch engine (httpx + headless
    browser escalation + bot-wall detection)."""

    async def get_html(
        self,
        url: str,
        referer: Optional[str] = None,
        wait_selector: Optional[str] = None,
        prefer_render: bool = False,
    ) -> Optional[str]:
        return await fetch_engine.get_html(
            url, referer=referer, wait_selector=wait_selector, prefer_render=prefer_render
        )

    async def fetch(self, url: str, timeout: int = 12, referer: Optional[str] = None):
        """Backwards-compatible raw fetch returning an httpx.Response (has
        .text and .content). Used by the calibration script for product-page
        HTML and image byte downloads."""
        return await fetch_engine.http_get(url, referer=referer, timeout=timeout)


class AmazonScraper(MarketplaceScraper):
    """Scrapes amazon.in search results for real titles, prices, product URLs
    and REAL product images. Escalates to a headless browser when Amazon serves
    its 'Robot Check' wall to the HTTP client (the usual reason results are
    empty on a server IP)."""

    SEARCH_SELECTOR = 'div[data-component-type="s-search-result"]'

    async def search(self, query: str, category: str, color: str) -> List[Product]:
        q = urllib.parse.quote_plus(query)

        async def fetch_page(page: int) -> List[Product]:
            url = f"https://www.amazon.in/s?k={q}&page={page}"
            html = await self.get_html(
                url,
                referer="https://www.google.com/",
                wait_selector=self.SEARCH_SELECTOR,
            )
            return self._parse_search_page(html) if html else []

        pages = await asyncio.gather(*(fetch_page(p) for p in range(1, PAGES_PER_MARKETPLACE + 1)))
        products = _dedupe([p for page in pages for p in page])

        # Last-resort recall net if Amazon blocked every page and no browser is
        # available: route the query through DuckDuckGo and enrich real images.
        if not products:
            ddg = DuckDuckGoScraper()
            products = await ddg.search_domain("amazon.in", query, "Amazon")
            await ddg.enrich_og_images(products, limit=5)

        return products[:RESULTS_PER_MARKETPLACE]

    def _parse_search_page(self, html: str) -> List[Product]:
        soup = BeautifulSoup(html, "html.parser")
        results = soup.select(self.SEARCH_SELECTOR)
        products = []

        for div in results:
            asin = div.get("data-asin", "")
            if not asin:
                continue

            # Title — several layouts across Amazon A/B tests
            title_el = (
                div.select_one("h2 span")
                or div.select_one("h2.a-text-normal")
                or div.select_one("span.a-text-normal")
                or div.select_one("h2 a span")
            )
            title = title_el.get_text(strip=True) if title_el else ""
            if not title:
                img_alt = div.select_one("img.s-image")
                if img_alt and img_alt.get("alt"):
                    title = re.sub(r"^Sponsored Ad\s*-\s*", "", img_alt["alt"]).strip()

            # Product link
            link_el = div.select_one("a.a-link-normal[href*='/dp/']") or div.select_one("h2 a")
            href = link_el.get("href", "") if link_el else ""
            if not href and asin:
                href = f"/dp/{asin}"
            product_url = urllib.parse.urljoin("https://www.amazon.in", href.split("?")[0])

            # Real product image — prefer the highest-res entry in the srcset
            img_el = div.select_one("img.s-image")
            image_url = ""
            if img_el:
                image_url = img_el.get("src", "")
                srcset = img_el.get("srcset", "")
                if srcset:
                    parts = [s.strip().split(" ")[0] for s in srcset.split(",") if s.strip()]
                    if parts:
                        image_url = parts[-1]  # last entry is the largest

            # Price — read the CLEAN a-offscreen string ("₹1,434.00") and take
            # the integer-rupee part. Using a-price-whole directly can splice
            # the whole and fraction spans together (e.g. 434 + 82 -> 43482).
            price_val = 0.0
            price_txt = ""
            off = div.select_one("span.a-price:not(.a-text-price) span.a-offscreen") \
                or div.select_one("span.a-price span.a-offscreen") \
                or div.select_one("span.a-offscreen")
            if off:
                price_txt = off.get_text()
            if not price_txt:
                pw = div.select_one("span.a-price-whole")
                if pw:
                    price_txt = pw.get_text()
            m = re.search(r"[\d,]+", price_txt)  # stops at the decimal point
            if m:
                try:
                    price_val = float(m.group(0).replace(",", ""))
                except ValueError:
                    price_val = 0.0

            # Brand
            brand = ""
            brand_el = (
                div.select_one("h2.a-size-mini span")
                or div.select_one("h5 span")
                or div.select_one("span.a-size-base-plus.a-color-base")
            )
            if brand_el:
                brand_text = brand_el.get_text(strip=True)
                if brand_text and brand_text != title and len(brand_text) < 40:
                    brand = brand_text
            if not brand and title:
                brand = title.split()[0]

            if title and image_url:
                products.append(Product(
                    title=title,
                    brand=brand or "Amazon Seller",
                    price=price_val,
                    url=product_url,
                    image_url=image_url,
                    marketplace="Amazon",
                    availability=True
                ))
        return products


class MyntraScraper(MarketplaceScraper):
    """Parses Myntra's server-rendered window.__myx JSON — real catalog data."""

    async def search(self, query: str, category: str, color: str) -> List[Product]:
        formatted_query = query.lower().strip().replace(" ", "-")
        rq = urllib.parse.quote_plus(query)

        async def fetch_page(page: int) -> List[Product]:
            url = f"https://www.myntra.com/{formatted_query}?rawQuery={rq}&p={page}"
            html = await self.get_html(url)
            products = self._parse_page(html) if html else []
            # __myx not present => likely a challenge; render and retry once
            if not products:
                rendered = await fetch_engine.render_get(url, wait_selector="script")
                if rendered:
                    products = self._parse_page(rendered)
            return products

        pages = await asyncio.gather(*(fetch_page(p) for p in range(1, PAGES_PER_MARKETPLACE + 1)))
        products = _dedupe([p for page in pages for p in page])
        return products[:RESULTS_PER_MARKETPLACE]

    def _parse_page(self, html: str) -> List[Product]:
        start_key = "window.__myx = "
        start_idx = html.find(start_key)
        if start_idx == -1:
            return []

        start_json = start_idx + len(start_key)
        brace_count = 0
        end_json = -1
        for i in range(start_json, len(html)):
            char = html[i]
            if char == "{":
                brace_count += 1
            elif char == "}":
                brace_count -= 1
                if brace_count == 0:
                    end_json = i + 1
                    break
        if end_json == -1:
            return []

        try:
            myx_data = json.loads(html[start_json:end_json])
        except Exception as e:
            log.warning(f"Myntra: window.__myx JSON parse failed: {e}")
            return []

        raw_products = myx_data.get("searchData", {}).get("results", {}).get("products", [])
        products = []
        for p in raw_products:
            image_url = p.get("searchImage", "") or ""
            products.append(Product(
                title=p.get("productName", ""),
                brand=p.get("brand", "Myntra Seller"),
                price=float(p.get("price", 0)),
                url=f"https://www.myntra.com/{p.get('landingPageUrl')}",
                image_url=image_url,
                marketplace="Myntra",
                availability=True
            ))
        return products


class AjioScraper(MarketplaceScraper):
    """Uses Ajio's public search JSON API. Falls back to DuckDuckGo if Akamai
    blocks the datacenter IP."""

    async def search(self, query: str, category: str, color: str) -> List[Product]:
        api_url = (
            "https://www.ajio.com/api/search?fields=SITE&currentPage=0&pageSize=45"
            f"&format=json&query={urllib.parse.quote_plus(query)}%3Arelevance"
            f"&text={urllib.parse.quote_plus(query)}"
        )
        html = await self.get_html(
            api_url,
            referer=f"https://www.ajio.com/search/?text={urllib.parse.quote_plus(query)}",
        )

        products: List[Product] = []
        if html:
            try:
                data = json.loads(html)
                for p in data.get("products", [])[:RESULTS_PER_MARKETPLACE]:
                    name = p.get("name", "")
                    brand = p.get("fnlColorVariantData", {}).get("brandName") or p.get("brandName", "AJIO")
                    price = 0.0
                    price_data = p.get("price") or {}
                    if isinstance(price_data, dict):
                        price = float(price_data.get("value") or 0)
                    image_url = ""
                    images = p.get("images") or []
                    if images and isinstance(images, list):
                        image_url = images[0].get("url", "")
                    rel_url = p.get("url", "")
                    if name:
                        products.append(Product(
                            title=name,
                            brand=brand,
                            price=price,
                            url=urllib.parse.urljoin("https://www.ajio.com", rel_url),
                            image_url=image_url,
                            marketplace="Ajio",
                            availability=True
                        ))
            except Exception as e:
                log.warning(f"Ajio: search API JSON parse failed: {e}")

        if not products:
            ddg = DuckDuckGoScraper()
            products = await ddg.search_domain("ajio.com", query, "Ajio")
            await ddg.enrich_og_images(products, limit=5)
        return products[:RESULTS_PER_MARKETPLACE]


class FlipkartScraper(MarketplaceScraper):
    """Flipkart is a JS-rendered SPA — render first so product tiles exist."""

    async def search(self, query: str, category: str, color: str) -> List[Product]:
        q = urllib.parse.quote_plus(query)

        async def fetch_page(page: int) -> List[Product]:
            url = f"https://www.flipkart.com/search?q={q}&page={page}"
            html = await self.get_html(url, wait_selector="a[href*='/p/']", prefer_render=True)
            return self._parse_page(html) if html else []

        pages = await asyncio.gather(*(fetch_page(p) for p in range(1, PAGES_PER_MARKETPLACE + 1)))
        products = _dedupe([p for page in pages for p in page])
        return products[:RESULTS_PER_MARKETPLACE]

    def _parse_page(self, html: str) -> List[Product]:
        soup = BeautifulSoup(html, "html.parser")
        product_map = {}

        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "/p/" in href:
                clean_path = href.split("?")[0]
                full_url = urllib.parse.urljoin("https://www.flipkart.com", href)
                if clean_path not in product_map:
                    product_map[clean_path] = {
                        "url": full_url,
                        "a_tags": [],
                        "parent": a.parent
                    }
                product_map[clean_path]["a_tags"].append(a)

        products = []
        for path, info in product_map.items():
            title = ""
            price_val = 0
            img_url = ""
            brand = ""
            prices = []

            for a in info["a_tags"]:
                text = a.get_text(strip=True)

                img = a.find("img")
                if img and img.get("src") and "rukminim" in img["src"]:
                    img_url = img["src"]

                if "₹" in text:
                    # Collect ALL rupee amounts in this anchor (sale, MRP, etc.)
                    for mm in re.finditer(r"₹\s*([\d,]{2,9})", text):
                        v = int(mm.group(1).replace(",", ""))
                        if v > 0:
                            prices.append(v)
                elif len(text) > 8 and not title:
                    title = text

            # The selling price is the smallest rupee amount on the card; taking
            # the min avoids MRP/strike-through and spurious concatenations.
            if prices:
                price_val = min(prices)

            parent = info["parent"]
            if parent and title:
                parent_text = parent.get_text(strip=True)
                idx = parent_text.find(title)
                if idx > 0:
                    brand = parent_text[:idx].strip()

            if not title:
                for a in info["a_tags"]:
                    img = a.find("img")
                    if img and img.get("alt"):
                        title = img["alt"]
                        break

            if title:
                products.append(Product(
                    title=title,
                    brand=brand if brand else "Flipkart Seller",
                    price=float(price_val if price_val > 0 else 0),
                    url=info["url"],
                    image_url=img_url,
                    marketplace="Flipkart",
                    availability=True
                ))
        return products


# DuckDuckGo rate-limits by IP (HTTP 202) and stays limited for minutes. When
# that happens, every DDG-backed marketplace previously kept retrying AND
# escalating to a 20s headless render per site per round — burning ~80s of a
# 120s search deadline on requests that could not succeed. Track consecutive
# failures process-wide and stop calling DDG entirely for a cooldown period.
_DDG_CONSECUTIVE_FAILS = 0
_DDG_DOWN_UNTIL = 0.0
DDG_FAILS_BEFORE_COOLDOWN = 3
DDG_COOLDOWN_S = 300.0


class DuckDuckGoScraper(MarketplaceScraper):
    """Fallback route: searches a specific domain via DuckDuckGo HTML search.
    Returns products WITHOUT images (image_url="") unless enriched afterwards."""

    async def search_domain(self, domain: str, query: str, marketplace: str) -> List[Product]:
        global _DDG_CONSECUTIVE_FAILS, _DDG_DOWN_UNTIL
        now = asyncio.get_event_loop().time()
        if now < _DDG_DOWN_UNTIL:
            return []

        ddg_query = f"site:{domain} {query}"
        url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(ddg_query)}"

        # html.duckduckgo.com is server-rendered: a browser render can never
        # succeed where plain HTTP got rate-limited, it only re-triggers the
        # limiter and wastes a 20s render timeout. HTTP only, no escalation.
        resp = await fetch_engine.http_get(url, retries=1)
        html = resp.text if resp else None
        if not html:
            _DDG_CONSECUTIVE_FAILS += 1
            if _DDG_CONSECUTIVE_FAILS >= DDG_FAILS_BEFORE_COOLDOWN:
                _DDG_DOWN_UNTIL = now + DDG_COOLDOWN_S
                log.warning(
                    f"DuckDuckGo rate-limited {_DDG_CONSECUTIVE_FAILS} times in a row — "
                    f"skipping DDG-backed marketplaces for {int(DDG_COOLDOWN_S)}s.")
            return []
        _DDG_CONSECUTIVE_FAILS = 0

        soup = BeautifulSoup(html, "html.parser")
        results = soup.find_all("div", class_="result")

        products = []
        for r in results[:12]:
            a_url = r.find("a", class_="result__url")
            a_snippet = r.find("a", class_="result__snippet")
            if not a_url:
                continue

            ddg_link = a_url.get("href", "")
            parsed_url = urllib.parse.urlparse(ddg_link)
            query_params = urllib.parse.parse_qs(parsed_url.query)

            direct_url = ""
            if "uddg" in query_params:
                direct_url = query_params["uddg"][0]
            else:
                direct_url = a_url.get_text(strip=True)
                if not direct_url.startswith("http"):
                    direct_url = "https://" + direct_url

            raw_title = a_url.get_text(strip=True)
            title_el = r.find("a", class_="result__a")
            if title_el:
                raw_title = title_el.get_text(strip=True)
            snippet = a_snippet.get_text(strip=True) if a_snippet else ""

            price_val = 0
            price_match = re.search(r"(?:Rs\.?|₹|INR)\s*(\d[\d,]*)", f"{raw_title} {snippet}", re.IGNORECASE)
            if price_match:
                price_val = int(price_match.group(1).replace(",", ""))

            title = raw_title
            brand = ""
            if "Buy" in raw_title and "Online" in raw_title:
                brand_match = re.search(r"by\s+(.+?)\s+Online", raw_title, re.IGNORECASE)
                if brand_match:
                    brand = brand_match.group(1).strip()
                title_match = re.search(r"Buy\s+(.+?)\s+(?:for\s+\w+\s+)?Online", raw_title, re.IGNORECASE)
                if title_match:
                    title = title_match.group(1).strip()
            elif " - " in raw_title:
                parts = raw_title.split(" - ")
                brand = parts[0].strip()
                title = parts[1].strip()

            if title and direct_url.startswith("http"):
                products.append(Product(
                    title=title,
                    brand=brand or "Generic",
                    price=float(price_val),
                    url=direct_url,
                    image_url="",
                    marketplace=marketplace,
                    availability=True
                ))
        return products

    # Selling price / MRP keys seen in the JSON blobs these SPAs embed in their
    # product pages. Ordered: the first hit wins, so the DISCOUNTED price comes
    # before the list price. (Savana's naming is counter-intuitive —
    # "salesPrice" is the MRP and "promotePrice" is what you actually pay.)
    _PRICE_KEYS = ("promotePrice", "finalPrice", "sellingPrice", "discountedPrice",
                   "offerPrice", "salesPrice", "price", "mrp")

    @staticmethod
    def _extract_image(html: str) -> Optional[str]:
        """Product image from a page's metadata, via a real HTML parser.

        This was four regexes, every one of which required DOUBLE-quoted
        attributes:
            r'<meta[^>]+property="og:image"[^>]+content="([^"]+)"'
        Savana emits `<meta property='og:image' content='...' />` with SINGLE
        quotes, so none of them ever matched and image enrichment silently
        failed for every DuckDuckGo-sourced marketplace. The visible symptom was
        Savana and Meesho results rendering as a blank placeholder — and, because
        an imageless product's visual score is capped, never winning a search at
        all. Parsing instead of pattern-matching removes the whole class of bug
        (quote style, attribute order, whitespace)."""
        soup = BeautifulSoup(html, "html.parser")

        # 1. Open Graph / Twitter card image (most SPAs provide one).
        for attrs in ({"property": "og:image"}, {"name": "og:image"},
                      {"property": "og:image:secure_url"},
                      {"name": "twitter:image"}, {"property": "twitter:image"}):
            tag = soup.find("meta", attrs=attrs)
            if tag and (tag.get("content") or "").startswith("http"):
                return tag["content"]

        # 2. Amazon PDP specifics.
        landing = soup.find(id="landingImage")
        if landing:
            for attr in ("data-old-hires", "src"):
                if (landing.get(attr) or "").startswith("http"):
                    return landing[attr]
            # Amazon's dynamic-image dictionary: {url: [w, h], ...}
            try:
                img_dict = json.loads(landing.get("data-a-dynamic-image") or "{}")
                if img_dict:
                    # Largest by declared width.
                    return max(img_dict.items(), key=lambda kv: (kv[1] or [0])[0])[0]
            except Exception:
                pass

        # 3. Last resort: the first plausible <img> that isn't a sprite/icon.
        for img in soup.find_all("img", limit=40):
            src = img.get("src") or img.get("data-src") or ""
            if src.startswith("http") and not re.search(r"(sprite|icon|logo|placeholder)", src, re.I):
                return src
        return None

    @classmethod
    def _extract_price(cls, html: str) -> float:
        """Selling price from a product page, or 0.0 if genuinely unavailable.

        DDG-sourced products previously got a price ONLY if the search-result
        snippet happened to contain one, which it almost never does — so every
        Savana/Meesho result carried price 0 and rendered as "—". These SPAs do
        embed their pricing in a JSON blob on the page; pull it from there."""
        for key in cls._PRICE_KEYS:
            # "promotePrice":495  /  "promotePrice":"495"  /  "promotePrice": 495.00
            m = re.search(rf'"{key}"\s*:\s*"?(\d[\d.]*)"?', html)
            if m:
                try:
                    val = float(m.group(1))
                    if val > 0:
                        return val
                except ValueError:
                    continue
        # Fall back to the first rupee amount rendered on the page.
        m = re.search(r"₹\s*([\d,]{2,9})", html)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                pass
        return 0.0

    async def enrich_og_images(self, products: List[Product], limit: int = 5):
        """Fetch each product page and fill in the real image AND price.

        Named for images only, but it now recovers both — they were missing for
        the same reason (nothing ever parsed the product page properly) and
        cost one fetch to fix together."""
        async def enrich(p: Product):
            try:
                html = await self.get_html(p.url)
            except Exception as e:
                log.debug(f"{p.marketplace}: enrichment fetch failed for {p.url}: {e}")
                return
            if not html:
                return
            img = self._extract_image(html)
            if img:
                p.image_url = img
            if not p.price or p.price <= 0:
                p.price = self._extract_price(html)
            if not img:
                log.debug(f"{p.marketplace}: no image found on {p.url}")

        await asyncio.gather(*(enrich(p) for p in products[:limit]),
                             return_exceptions=True)


class SavanaScraper(DuckDuckGoScraper):
    """Savana is a JS-rendered SPA; we route through DuckDuckGo and enrich
    the top results with their real og:image product photos."""

    async def search(self, query: str, category: str, color: str) -> List[Product]:
        products = await self.search_domain("savana.com", query, "Savana")
        products = [p for p in products if "/details/" in p.url or "/product" in p.url]
        await self.enrich_og_images(products, limit=6)
        return products


class MeeshoScraper(DuckDuckGoScraper):
    """Meesho is an aggressively bot-protected SPA, so we route through
    DuckDuckGo (site:meesho.com) and enrich the real product pages with their
    og:image photos. Meesho product detail URLs contain '/p/'."""

    async def search(self, query: str, category: str, color: str) -> List[Product]:
        products = await self.search_domain("meesho.com", query, "Meesho")
        products = [p for p in products if "/p/" in p.url]
        await self.enrich_og_images(products, limit=6)
        return products
