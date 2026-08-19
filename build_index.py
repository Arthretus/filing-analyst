"""
Stage 3: sections -> index.pkl

    section text -> chunks -> heading prefix -> embeddings -> one pickle

An "embedding" is a list of 384 numbers standing in for the meaning of a
chunk. Chunks about similar things get similar lists, which is what lets us
search by meaning instead of by exact keyword.

Three things that matter here:

  1. The embedding model reads at most ~512 tokens (~2,000 characters) and
     SILENTLY DISCARDS the rest. Hand it a 68,000-char section and you get a
     vector describing its first two pages, with no warning. Hence chunking.

  2. Every chunk is prefixed with
        "Apple Inc. | 10-K | 2025-09-27 | Part I Item 1A: Risk Factors"
     before embedding. A bare paragraph does not say who or when it is about.
     Adding the heading measurably dominates model choice.

  3. Cosine scores DO NOT TRANSFER between embedding models. The model name
     is stored inside the index so search.py can refuse to run against an
     index built by a different model.
"""

import pickle
import re
import sys
from pathlib import Path

import numpy as np

import ingest
import sections as sections_mod

INDEX_PATH = Path("index.pkl")

# 384-dimensional, runs locally on CPU, free. Max input ~512 tokens.
MODEL_NAME = "BAAI/bge-small-en-v1.5"

# ~1,200 chars is comfortably inside the model's limit even after the prefix.
CHUNK_CHARS = 1_200
OVERLAP_CHARS = 200
MIN_CHUNK_CHARS = 200

# Sections whose content is tables, not prose. HTML-to-text flattens tables
# and detaches column headers from values, so "78,678" ends up with no period
# and no label attached. Indexing that only creates ways to answer wrongly.
# The correct fix is the XBRL companyfacts API as a separate structured path.
EXCLUDED_TITLES = {
    "Financial Statements and Supplementary Data",
    "Financial Statements",
    "Exhibits and Financial Statement Schedules",
    "Exhibits",
}

_model = None


def get_model():
    """Load the embedding model once. First call downloads ~130MB."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        print(f"loading {MODEL_NAME} ...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


# -------------------------------------------------------------------- chunking

# Filing text has almost no paragraph breaks after HTML flattening, so we
# split on sentence ends instead. Lookbehind keeps the punctuation attached.
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str) -> list[str]:
    """
    Pack sentences into ~CHUNK_CHARS pieces with OVERLAP_CHARS carried over.

    The overlap exists so an idea sitting on a cut line is complete in at
    least one chunk instead of half-present in two.
    """
    sentences = [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]

    chunks: list[str] = []
    current: list[str] = []
    size = 0

    for sent in sentences:
        # A single monster sentence (usually a flattened table) still has to
        # be cut, or it would blow past the model's input limit.
        if len(sent) > CHUNK_CHARS:
            if current:
                chunks.append(" ".join(current))
                current, size = [], 0
            for i in range(0, len(sent), CHUNK_CHARS):
                chunks.append(sent[i : i + CHUNK_CHARS])
            continue

        if size + len(sent) > CHUNK_CHARS and current:
            chunks.append(" ".join(current))
            # Carry the tail of this chunk into the next one.
            tail, tail_len = [], 0
            for s in reversed(current):
                if tail_len + len(s) > OVERLAP_CHARS:
                    break
                tail.insert(0, s)
                tail_len += len(s)
            current, size = tail, tail_len

        current.append(sent)
        size += len(sent) + 1

    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def is_mostly_numbers(text: str) -> bool:
    """
    True for table debris: "September 2020 September 2021 ... $ 100 $ 132".

    These chunks embed badly and cannot be answered from, because the
    flattening already separated each figure from its column header.
    """
    tokens = text.split()
    if not tokens:
        return True
    wordish = sum(1 for t in tokens if t.isalpha() and len(t) > 2)
    return wordish / len(tokens) < 0.45


# -------------------------------------------------------------------- records

def chunk_prefix(filing: dict, sec: dict) -> str:
    """The context line glued to the front of every chunk before embedding."""
    return (
        f"{filing['company']} | {filing['form']} | {filing['period']} | "
        f"Part {sec['part']} Item {sec['item']}: {sec['title']}"
    )


def records_for_filing(filing: dict) -> list[dict]:
    """Turn one filing into a list of chunk records (no vectors yet)."""
    secs = sections_mod.split_sections(filing["text"], filing["form"])

    out = []
    for key, sec in sorted(secs.items(), key=lambda kv: kv[1]["start"]):
        if sec["boilerplate"]:
            continue
        if sec["title"] in EXCLUDED_TITLES:
            continue

        prefix = chunk_prefix(filing, sec)

        for i, chunk in enumerate(chunk_text(sec["text"])):
            if is_mostly_numbers(chunk):
                continue
            out.append(
                {
                    "company": filing["company"],
                    "cik": filing["cik"],
                    "form": filing["form"],
                    "period": filing["period"],
                    "filed_date": filing["filed_date"],
                    "accession": filing["accession"],
                    "url": filing["url"],
                    "part": sec["part"],
                    "item": sec["item"],
                    "title": sec["title"],
                    "label": sec["label"],
                    "chunk_index": i,
                    "text": chunk,
                    # What actually gets embedded. Kept so the index is
                    # reproducible and inspectable after the fact.
                    "embed_text": f"{prefix}\n{chunk}",
                }
            )
    return out


# -------------------------------------------------------------------- building

def build(targets: list[tuple[str, str, int]]) -> dict:
    """
    targets: list of (ticker, form, index_of_filing).
    index_of_filing 0 == most recent.
    """
    records: list[dict] = []

    for ticker, form, idx in targets:
        filing = ingest.load_filing(ticker, form, idx)

        problems = ingest.validate(filing["text"], filing)
        if problems:
            print(f"  ingest problems for {ticker} {form}: {problems}")

        recs = records_for_filing(filing)
        print(
            f"  {filing['company']:<12} {form:<5} {filing['period']}  "
            f"-> {len(recs):>4} chunks"
        )
        records.extend(recs)

    if not records:
        raise RuntimeError("no chunks produced")

    model = get_model()
    print(f"embedding {len(records)} chunks ...")

    # normalize_embeddings=True scales every vector to length 1, which makes
    # cosine similarity a plain dot product -- so the whole search becomes a
    # single matrix multiply later.
    #
    # NOTE: no query prefix here. BGE wants
    # "Represent this sentence for searching relevant passages: " on the
    # QUERY only. Adding it to documents too would cancel out the benefit.
    vectors = model.encode(
        [r["embed_text"] for r in records],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True,
    ).astype(np.float32)

    return {"records": records, "vectors": vectors, "model": MODEL_NAME}


def save(index: dict, path: Path = INDEX_PATH) -> None:
    with open(path, "wb") as fh:
        pickle.dump(index, fh)


def load(path: Path = INDEX_PATH) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ------------------------------------------------------------------ validation

def validate(index: dict) -> list[str]:
    """Return a list of problems. Empty list == looks sane."""
    problems = []

    records = index.get("records", [])
    vectors = index.get("vectors")

    if not records:
        return ["index has no records"]
    if vectors is None:
        return ["index has no vectors"]

    # One vector per record, or every lookup after this is off by some amount.
    if len(records) != len(vectors):
        problems.append(f"{len(records)} records but {len(vectors)} vectors")

    if index.get("model") != MODEL_NAME:
        problems.append(
            f"index built by {index.get('model')!r}, this file expects {MODEL_NAME!r}"
        )

    if vectors.ndim != 2 or vectors.shape[1] != 384:
        problems.append(f"unexpected vector shape {vectors.shape}, expected (n, 384)")

    # Unnormalised vectors would make every later dot product wrong but still
    # numeric -- the classic silent failure.
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        problems.append(
            f"vectors not unit-normalised: norms range {norms.min():.3f}-{norms.max():.3f}"
        )

    # Chunk content sanity.
    too_long = [r for r in records if len(r["embed_text"]) > 2_200]
    if too_long:
        problems.append(
            f"{len(too_long)} chunks exceed 2,200 chars and will be truncated by the model"
        )

    missing_prefix = [r for r in records if r["label"] not in r["embed_text"]]
    if missing_prefix:
        problems.append(f"{len(missing_prefix)} chunks are missing their heading prefix")

    excluded_leaked = [r for r in records if r["title"] in EXCLUDED_TITLES]
    if excluded_leaked:
        problems.append(
            f"{len(excluded_leaked)} chunks came from excluded table sections"
        )

    junk = [r for r in records if is_mostly_numbers(r["text"])]
    if junk:
        problems.append(f"{len(junk)} chunks are mostly numbers (table debris)")

    # Duplicates only indicate a bug when they are inside ONE section -- that
    # would mean the overlap logic is emitting the same window twice.
    #
    # Across sections and across periods, duplicates are real: Apple repeats
    # its competition paragraph verbatim in Item 1 and Item 1A of the same
    # 10-K, and copies text forward between quarters. Those are the filing's
    # doing, not ours, and search.py suppresses them at query time.
    seen = set()
    dupes = 0
    for r in records:
        key = (r["accession"], r["part"], r["item"], r["text"])
        if key in seen:
            dupes += 1
        seen.add(key)
    if dupes:
        problems.append(f"{dupes} duplicate chunks within a single section")

    return problems


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"

    # One annual report plus the two most recent quarters. Indexing several
    # periods is deliberate: filings copy text forward, so this is what makes
    # near-duplicate suppression in search.py necessary and testable.
    targets = [(ticker, "10-K", 0), (ticker, "10-Q", 0), (ticker, "10-Q", 1)]

    print(f"building index for {ticker}")
    index = build(targets)
    save(index)

    records, vectors = index["records"], index["vectors"]
    print(f"\nsaved {INDEX_PATH}  ({INDEX_PATH.stat().st_size / 1e6:.1f} MB)")
    print(f"records : {len(records)}")
    print(f"vectors : {vectors.shape}")
    print(f"model   : {index['model']}")

    print("\nchunks per section:")
    counts: dict[str, int] = {}
    for r in records:
        key = f"{r['form']} {r['period']}  Part {r['part']} Item {r['item']}: {r['title']}"
        counts[key] = counts.get(key, 0) + 1
    for key in sorted(counts):
        print(f"  {counts[key]:>4}  {key[:70]}")

    problems = validate(index)
    print(f"\nvalidate: {'OK' if not problems else str(len(problems)) + ' PROBLEMS'}")
    for p in problems:
        print(f"  - {p}")

    print("\n--- one chunk, exactly as embedded ---")
    print(records[len(records) // 2]["embed_text"][:700])
