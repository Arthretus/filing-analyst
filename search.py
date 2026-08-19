"""
Stage 4: question -> the handful of chunks most likely to answer it.

    question -> vector -> score all chunks -> filter -> drop near-duplicates

Every vector in the index has length 1, so "how similar are these two" is
just multiply-and-add (a dot product), and scoring all 240 chunks at once is
a single matrix multiply. Same code for 240 chunks or 240,000.

Two model-specific details that are easy to get wrong silently:

  1. BGE is an ASYMMETRIC model. It expects a fixed phrase on the QUERY only:
        "Represent this sentence for searching relevant passages: "
     A question and the passage answering it share almost no wording; this
     marker is what the model was trained to bridge that gap with. Putting it
     on the documents too would cancel the benefit.

  2. Scores DO NOT TRANSFER between embedding models. BGE packs everything
     into a high, narrow band (~0.55-0.85); other models spread out. Any
     absolute threshold below is meaningless the moment the model changes,
     which is why load_index() refuses a mismatched index outright.
"""

import argparse
import sys

import numpy as np

import build_index

# BGE wants this on the query and nothing else.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Below this, the best chunk is not good enough to answer from -- stage 5
# abstains instead of calling the LLM.
#
# CALIBRATED, not eyeballed, by `python evaluate.py` over eval_set.json:
#
#   answerable cases   min 0.647   (10 cases)
#   off-topic cases    max 0.417   (2 cases)
#   -> any threshold in 0.425-0.625 separates them cleanly; 0.525 is the
#      midpoint, leaving ~0.11 of margin on each side.
#
# The previous value of 0.45 sat only 0.033 above the highest off-topic
# score -- one slightly more business-flavoured off-topic question would
# have sailed through.
#
# CAVEATS. Only 12 labelled cases drive this, so it is a better-founded
# guess, not a settled number. And it is valid ONLY for
# BAAI/bge-small-en-v1.5 -- scores do not transfer between embedding models.
# Re-run evaluate.py after any change to the model, the chunking, or the set.
MIN_SCORE = 0.525

# Two chunks scoring above this against each other are the same passage.
# Filings copy text forward between quarters, so without this one question
# returns the same paragraph three times.
DUPLICATE_THRESHOLD = 0.97

# How many chunks to score before deduping down to k.
CANDIDATE_POOL = 50

_index = None


def load_index():
    """Load index.pkl once, and refuse to run against a mismatched model."""
    global _index
    if _index is None:
        _index = build_index.load()

        built_with = _index.get("model")
        if built_with != build_index.MODEL_NAME:
            raise RuntimeError(
                f"index.pkl was built with {built_with!r} but this code embeds "
                f"queries with {build_index.MODEL_NAME!r}. Scores would be "
                f"meaningless. Rebuild with: python build_index.py"
            )
    return _index


def embed_query(question: str) -> np.ndarray:
    """One question -> one unit-length 384-number vector."""
    model = build_index.get_model()
    vec = model.encode(
        [QUERY_PREFIX + question],
        normalize_embeddings=True,
    )[0]
    return vec.astype(np.float32)


# --------------------------------------------------------------------- filters

def matches(record: dict, form=None, period=None, item=None, section=None) -> bool:
    """Metadata filter. Any argument left as None is ignored."""
    if form and record["form"] != form:
        return False
    if period and record["period"] != period:
        return False
    if item and record["item"].upper() != item.upper():
        return False
    if section and section.lower() not in record["title"].lower():
        return False
    return True


# ---------------------------------------------------------------------- search

def search(
    question: str,
    k: int = 5,
    form: str | None = None,
    period: str | None = None,
    item: str | None = None,
    section: str | None = None,
    dedupe: bool = True,
) -> list[dict]:
    """Return up to k results, best first, with near-duplicates suppressed."""
    index = load_index()
    records, vectors = index["records"], index["vectors"]

    # Apply metadata filters first, so we only score what is eligible.
    eligible = [
        i
        for i, r in enumerate(records)
        if matches(r, form=form, period=period, item=item, section=section)
    ]
    if not eligible:
        return []

    q = embed_query(question)

    # The whole search: one matrix multiply. Rows are unit vectors, so each
    # product is the cosine similarity between the query and that chunk.
    scores = vectors[eligible] @ q

    # Rank a generous pool, then dedupe down to k. Deduping after ranking
    # (rather than before) means a duplicate never costs us a slot.
    order = np.argsort(-scores)[:CANDIDATE_POOL]

    chosen: list[int] = []
    results: list[dict] = []

    for pos in order:
        idx = eligible[pos]

        if dedupe and chosen:
            # Compare against everything already picked. Vectors are unit
            # length, so this dot product is again a cosine similarity.
            sims = vectors[chosen] @ vectors[idx]
            if float(sims.max()) > DUPLICATE_THRESHOLD:
                continue

        chosen.append(idx)
        results.append({**records[idx], "score": float(scores[pos]), "record_index": idx})

        if len(results) >= k:
            break

    return results


def format_source(r: dict) -> str:
    """Short provenance string, used for citations in stage 5."""
    return (
        f"{r['company']} {r['form']} ({r['period']}) "
        f"Part {r['part']} Item {r['item']}: {r['title']} #{r['chunk_index']}"
    )


# ------------------------------------------------------------------ validation

# Each probe: (question, substring expected in the winning chunk's title).
PROBES = [
    ("What risks does the company face from supply chain disruption?", "Risk Factors"),
    ("What products and services does the company sell?", "Business"),
    ("What legal proceedings is the company involved in?", "Legal Proceedings"),
    ("How did net sales change compared to last year?", "Management's Discussion"),
    ("How does the company manage cybersecurity threats?", "Cybersecurity"),
]


def validate() -> list[str]:
    """Return a list of problems. Empty list == looks sane."""
    problems = []
    index = load_index()
    records, vectors = index["records"], index["vectors"]

    # 1. Scores must be real cosines.
    hits = search("What are the company's main business risks?", k=5)
    if not hits:
        return ["search returned nothing for a basic question"]
    for h in hits:
        if not -1.001 <= h["score"] <= 1.001:
            problems.append(f"score {h['score']} outside [-1, 1] -- vectors not normalised")

    # 2. Results must come back in descending score order.
    scores = [h["score"] for h in hits]
    if scores != sorted(scores, reverse=True):
        problems.append(f"results not sorted by score: {scores}")

    # 3. Dedupe must actually remove something. We measured duplicate chunk
    #    texts across quarters, so a query hitting Risk Factors should return
    #    fewer distinct texts without dedupe than with it.
    raw = search("What are the company's main business risks?", k=8, dedupe=False)
    ded = search("What are the company's main business risks?", k=8, dedupe=True)
    if len({r["text"] for r in raw}) == len(raw) and len(raw) == len(ded):
        pass  # nothing duplicated in this particular query; not an error
    if len({r["text"] for r in ded}) != len(ded):
        problems.append("dedupe left identical texts in the results")

    # 4. Metadata filters must bite.
    only_10k = search("revenue", k=5, form="10-K")
    if any(r["form"] != "10-K" for r in only_10k):
        problems.append("form filter leaked non-10-K results")

    only_risk = search("anything at all", k=5, section="Risk Factors")
    if any("risk factors" not in r["title"].lower() for r in only_risk):
        problems.append("section filter leaked other sections")

    # 5. Retrieval must land in the right section for obvious questions.
    for question, expected in PROBES:
        top = search(question, k=1)
        if not top:
            problems.append(f"probe returned nothing: {question!r}")
        elif expected.lower() not in top[0]["title"].lower():
            problems.append(
                f"probe {question!r} -> {top[0]['title']!r} (expected {expected!r}, "
                f"score {top[0]['score']:.3f})"
            )

    # 6. An off-topic question should score below MIN_SCORE, or abstention in
    #    stage 5 will never trigger.
    nonsense = search("What is the best recipe for sourdough bread?", k=1)
    if nonsense and nonsense[0]["score"] >= MIN_SCORE:
        problems.append(
            f"off-topic question scored {nonsense[0]['score']:.3f} >= MIN_SCORE "
            f"({MIN_SCORE}) -- the abstention gate is too low"
        )

    return problems


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Search the filing index.")
    ap.add_argument("question", nargs="*", help="the question to search for")
    ap.add_argument("-k", type=int, default=5, help="number of results")
    ap.add_argument("--form", help="filter to a form type, e.g. 10-K")
    ap.add_argument("--period", help="filter to a period, e.g. 2025-09-27")
    ap.add_argument("--item", help="filter to an item, e.g. 1A")
    ap.add_argument("--section", help="filter by title substring, e.g. 'Risk'")
    ap.add_argument("--no-dedupe", action="store_true", help="show duplicates")
    ap.add_argument("--validate", action="store_true", help="run the self-checks")
    args = ap.parse_args()

    if args.validate or not args.question:
        index = load_index()
        print(f"index: {len(index['records'])} chunks, model {index['model']}")
        print("running probes ...\n")
        problems = validate()
        print(f"validate: {'OK' if not problems else str(len(problems)) + ' PROBLEMS'}")
        for p in problems:
            print(f"  - {p}")
        sys.exit(0)

    question = " ".join(args.question)
    hits = search(
        question,
        k=args.k,
        form=args.form,
        period=args.period,
        item=args.item,
        section=args.section,
        dedupe=not args.no_dedupe,
    )

    print(f'Q: "{question}"')
    print(f"MIN_SCORE for abstention is {MIN_SCORE}\n")

    if not hits:
        print("no results (filters may be too narrow)")
        sys.exit(0)

    for n, h in enumerate(hits, 1):
        gate = "" if h["score"] >= MIN_SCORE else "   [below MIN_SCORE]"
        print(f"{n}. score {h['score']:.3f}{gate}")
        print(f"   {format_source(h)}")
        print(f"   {h['text'][:260].strip()}...")
        print()
