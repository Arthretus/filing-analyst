"""
Stage 1: EDGAR -> clean text.

ticker -> CIK -> filing metadata -> raw HTML -> plain text

Everything from EDGAR is cached on disk. Filings are immutable once filed,
so the cache never needs invalidating and re-fetching is pure downside
(rate limits, IP blocks).
"""

import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Comment, XMLParsedAsHTMLWarning
from dotenv import load_dotenv

load_dotenv()

# Filings are XHTML; the lxml HTML parser handles them fine.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Windows consoles default to cp1252 and choke on filing glyphs like the
# cover-page checkbox U+2612. Nothing to do with the pipeline -- just printing.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CACHE = Path("cache")
CACHE.mkdir(exist_ok=True)

# EDGAR returns 403 without a User-Agent identifying a real person.
USER_AGENT = os.getenv("SEC_USER_AGENT")
if not USER_AGENT or "@" not in USER_AGENT:
    raise RuntimeError("Set SEC_USER_AGENT='Your Name your@email.com' in .env")

HEADERS = {"User-Agent": USER_AGENT}

# SEC allows 10 req/sec. We stay well under. A 429 means back off --
# retrying immediately extends the block.
REQUEST_DELAY = 0.15
_last_request = 0.0


def _get(url: str) -> bytes:
    """Rate-limited GET. Raises on any non-200."""
    global _last_request
    elapsed = time.time() - _last_request
    if elapsed < REQUEST_DELAY:
        time.sleep(REQUEST_DELAY - elapsed)

    resp = requests.get(url, headers=HEADERS, timeout=30)
    _last_request = time.time()

    if resp.status_code == 429:
        raise RuntimeError(f"Rate limited by EDGAR on {url}. Stop and wait.")
    resp.raise_for_status()
    return resp.content


def _cached(name: str, fetch) -> bytes:
    """Read from cache/, or fetch and store."""
    path = CACHE / name
    if path.exists():
        return path.read_bytes()
    data = fetch()
    path.write_bytes(data)
    return data


# ---------------------------------------------------------------- ticker -> CIK

def get_cik(ticker: str) -> str:
    """Return the unpadded CIK for a ticker, e.g. 'AAPL' -> '320193'."""
    raw = _cached(
        "company_tickers.json",
        lambda: _get("https://www.sec.gov/files/company_tickers.json"),
    )
    table = json.loads(raw)

    ticker = ticker.upper()
    for row in table.values():
        if row["ticker"].upper() == ticker:
            return str(row["cik_str"])
    raise ValueError(f"Ticker {ticker!r} not found in EDGAR's ticker table")


# ------------------------------------------------------------ filing metadata

def list_filings(cik: str, form: str = "10-K", limit: int = 5) -> list[dict]:
    """
    Recent filings of one form type, newest first.

    Note the two CIK formats: this endpoint wants it zero-padded to 10
    digits; the Archives URL below wants it unpadded. Same number.
    """
    padded = cik.zfill(10)
    raw = _cached(
        f"submissions_{padded}.json",
        lambda: _get(f"https://data.sec.gov/submissions/CIK{padded}.json"),
    )
    data = json.loads(raw)

    recent = data["filings"]["recent"]
    company = data["name"]

    # The JSON is COLUMN-oriented: parallel arrays, not a list of records.
    # Filing i is index i of every array.
    rows = zip(
        recent["form"],
        recent["accessionNumber"],
        recent["filingDate"],
        recent["reportDate"],
        recent["primaryDocument"],
    )

    out = []
    for form_type, accession, filed, period, doc in rows:
        if form_type != form:
            continue
        out.append(
            {
                "company": company,
                "cik": cik,
                "form": form_type,
                "accession": accession,
                "filed_date": filed,
                "period": period,
                # Never guess this filename -- EDGAR's naming is inconsistent.
                "primary_document": doc,
            }
        )
        if len(out) >= limit:
            break
    return out


def filing_url(f: dict) -> str:
    """Archives URL uses the UNPADDED cik and the accession with dashes stripped."""
    acc = f["accession"].replace("-", "")
    return (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{f['cik']}/{acc}/{f['primary_document']}"
    )


def fetch_filing_html(f: dict) -> bytes:
    name = f"{f['accession']}_{f['primary_document']}"
    return _cached(name, lambda: _get(filing_url(f)))


# -------------------------------------------------------------- HTML -> text

def html_to_text(html: bytes) -> str:
    """
    Strip a modern Inline XBRL filing down to readable prose.

    Two opposite BeautifulSoup verbs, and getting them backwards destroys
    data without raising anything:
      decompose() -- removes the tag AND its children  (hidden XBRL, scripts)
      unwrap()    -- removes the tag, KEEPS its children (ix: tags wrap figures)
    """
    soup = BeautifulSoup(html, "lxml")

    # 1. The hidden machine-readable block, present in every modern filing.
    #    Leaving it in yields "P1Y P1Y fasb.org/us-gaap..." instead of text.
    for hidden in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        hidden.decompose()
    for tag in soup.find_all(re.compile(r"^ix:(header|hidden)$", re.I)):
        tag.decompose()

    # 2. Non-content tags.
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()

    # 3. Remaining inline-XBRL wrappers sit AROUND real numbers. Unwrap, do not
    #    decompose -- decomposing here silently deletes the financial figures.
    for tag in soup.find_all(re.compile(r"^ix:", re.I)):
        tag.unwrap()

    # separator=" " matters: get_text("\n") welds words across tag boundaries
    # into "newcontractual", "intendedto".
    text = soup.get_text(separator=" ")

    text = text.replace("\xa0", " ")  # non-breaking spaces

    # Filings use typographic punctuation: Management’s, not Management's.
    # Normalising to ASCII here means every downstream string comparison
    # (section titles, keyword checks, citations) works without each one
    # having to know about curly quotes.
    for fancy, plain in (
        ("‘", "'"), ("’", "'"),
        ("“", '"'), ("”", '"'),
        ("–", "-"), ("—", "-"),
        ("…", "..."),
    ):
        text = text.replace(fancy, plain)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------- validation

def validate(text: str, meta: dict) -> list[str]:
    """
    Return a list of problems. Empty list == looks sane.

    Every check here exists because something once passed silently.
    """
    problems = []

    if len(text) < 20_000:
        problems.append(f"suspiciously short: {len(text):,} chars (expected 100k+)")

    # XBRL leakage signatures.
    for marker in ("fasb.org/us-gaap", "xbrl.org", "http://www.sec.gov/CIK"):
        if marker in text:
            problems.append(f"XBRL leaked into text: found {marker!r}")

    # Prose sanity: real filing text is mostly ordinary words. Markup is not.
    words = text.split()
    if words:
        alpha_ratio = sum(w.isalpha() for w in words) / len(words)
        if alpha_ratio < 0.55:
            problems.append(f"only {alpha_ratio:.0%} of tokens are plain words")

    if text.count(".") < 500:
        problems.append(f"only {text.count('.')} periods -- may not be prose")

    # The form type should appear somewhere in its own filing.
    flat = text.replace("-", "").upper()
    if meta["form"].replace("-", "") not in flat:
        problems.append(f"form type {meta['form']!r} never appears in the text")

    return problems


def load_filing(ticker: str, form: str = "10-K", index: int = 0) -> dict:
    """Full pipeline for one filing: ticker -> {metadata, text}."""
    cik = get_cik(ticker)
    filings = list_filings(cik, form=form)
    if not filings:
        raise ValueError(f"No {form} filings found for {ticker}")

    meta = filings[index]
    html = fetch_filing_html(meta)
    text = html_to_text(html)
    return {**meta, "text": text, "url": filing_url(meta)}


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    form = sys.argv[2] if len(sys.argv) > 2 else "10-K"

    f = load_filing(ticker, form)

    print(f"company  : {f['company']}")
    print(f"form     : {f['form']}   period {f['period']}   filed {f['filed_date']}")
    print(f"accession: {f['accession']}")
    print(f"url      : {f['url']}")
    print(f"chars    : {len(f['text']):,}")

    problems = validate(f["text"], f)
    print(f"\nvalidate : {'OK' if not problems else 'PROBLEMS'}")
    for p in problems:
        print(f"  - {p}")

    print("\n--- first 600 chars ---")
    print(f["text"][:600])
    print("\n--- 600 chars from the middle ---")
    mid = len(f["text"]) // 2
    print(f["text"][mid : mid + 600])
