"""
Stage 5: question -> grounded answer with citations, or an honest refusal.

    question -> search -> GATE -> prompt -> LLM -> checks -> log
                            |
                            +-> abstain without calling the LLM at all

Four independent defences, because each one leaks on its own:

  1. THE GATE. If the best retrieved chunk scores below MIN_SCORE, refuse
     before the network call. Given thin evidence a model still produces
     something plausible -- the cheapest way to avoid that is not to ask.

  2. THE PROMPT. The model knows these companies from training. It must be
     told, explicitly, that outside knowledge is forbidden.

     NOT "Who is Apple's CEO?" -- the 10-K signature page states it outright
     and we index that page, so answering is correct. Use a fact verified
     absent from the corpus instead: "Who founded Apple, and in what year?"
     ('wozniak', 'steve jobs', '1976', 'founded' return zero hits).
     See `--test-prompt`.

  3. A NAMED REFUSAL. "Don't answer if unsure" loses to the model's pull
     toward helpfulness. INSUFFICIENT CONTEXT makes refusing a concrete
     action, as easy to take as answering, and lets us detect it reliably.

  4. POST-CHECKS. Every [n] must point at a real source; every figure in the
     answer must appear in the excerpts. Deliberately noisy -- false alarms
     on number formatting are an acceptable price for catching invention.

temperature=0 throughout -- but be clear about what that does and does not
buy. It removes deliberate sampling noise. It does NOT make this provider
deterministic: the same question, same index, same prompt returned 4 answers
and 4 INSUFFICIENT CONTEXT over 8 identical calls, and an explicit seed did
not help (gpt-oss-120b is mixture-of-experts, served in batches). So keep
temperature=0, and treat any single evaluation run as one sample -- see
`evaluate.py --repeat`.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

import search

load_dotenv()

LOG_PATH = Path("logs/queries.jsonl")
LOG_PATH.parent.mkdir(exist_ok=True)

# Groq free tier: 30 requests/min, 1000/day.
#
# The original design notes specify llama-3.3-70b-versatile, but Groq has
# since retired the Llama chat models -- the API returns 404 model_not_found.
# Overridable from .env so a future retirement is a config change, not a
# code edit.
# Check what your key can reach with: client.models.list()
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = 0
MAX_TOKENS = 800

ABSTAIN_TOKEN = "INSUFFICIENT CONTEXT"

SYSTEM_PROMPT = f"""\
You are a filing analyst. You answer questions about SEC filings using ONLY \
the numbered excerpts supplied in the user message.

RULES, in order of importance:

1. Use ONLY the excerpts below. You have extensive knowledge about public \
companies from your training data. That knowledge is FORBIDDEN here. If the \
excerpts do not state something, you do not know it -- regardless of whether \
you believe it to be true.

2. If the excerpts do not contain enough information to answer, reply with \
exactly this and nothing else:

{ABSTAIN_TOKEN}

Refusing is a correct, expected outcome. It is better than an answer the \
excerpts do not support.

3. Cite your sources inline using the excerpt numbers in PLAIN ASCII SQUARE \
BRACKETS, exactly like [1] or [2][3]. Do not use any other bracket character. \
Every factual claim needs a citation. An uncited claim is a bug.

4. Quote figures, dates and defined terms exactly as they appear in the \
excerpts. Do not convert units, round numbers, or restate them in your own \
words.

5. Do not speculate, extrapolate, or infer beyond what is written. Do not \
add context, background, caveats or commentary from your own knowledge.

6. Be concise. Answer the question asked, nothing more.\
"""


# ------------------------------------------------------------------ prompting

def build_context(hits: list[dict]) -> str:
    """The numbered excerpt block handed to the model."""
    blocks = []
    for n, h in enumerate(hits, 1):
        blocks.append(
            f"[{n}] {search.format_source(h)}\n{h['text']}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, hits: list[dict]) -> str:
    return (
        f"EXCERPTS:\n\n{build_context(hits)}\n\n"
        f"---\n\n"
        f"QUESTION: {question}\n\n"
        f"Answer using only the excerpts above, with [n] citations. "
        f"If they do not answer the question, reply exactly {ABSTAIN_TOKEN}."
    )


# ------------------------------------------------------------------- the model

def call_llm(system: str, user: str) -> dict:
    """One Groq chat completion. Raises with a clear message if unconfigured."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is empty in .env. Get a free key at "
            "https://console.groq.com/keys and paste it in."
        )

    from groq import Groq

    client = Groq(api_key=key)
    started = time.time()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        # Removes sampling noise, but does NOT guarantee identical output --
        # see the module docstring and FAILURES.md #8.
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    return {
        "text": resp.choices[0].message.content.strip(),
        "latency_s": round(time.time() - started, 2),
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
    }


# ------------------------------------------------------------- groundedness

# Models do not reliably emit ASCII brackets. gpt-oss-120b returns fullwidth
# CJK brackets -- "Timothy D. Cook is Apple's CEO 【2】" -- and the ASCII-only
# pattern reported "no citations" on a correctly cited answer. A groundedness
# checker that cries wolf gets ignored, which is worse than having none.
# Accept bracket variants only -- NOT parentheses. "(2024)" in an answer would
# otherwise be read as citation 2024 and flagged as out of range. Two digits
# max for the same reason: excerpt numbers are single digits here.
CITATION_RE = re.compile(r"[\[【〔［](\d{1,2})[\]】〕］]")
# Figures with at least two digits, so list markers and "1 of 2" do not flood
# the check. Captures $1,234.5 / 12% / 2025.
NUMBER_RE = re.compile(r"\$?\d[\d,]*\.?\d*%?")


def _normalise_number(tok: str) -> str:
    return tok.replace("$", "").replace(",", "").replace("%", "").rstrip(".")


def check_groundedness(answer: str, hits: list[dict]) -> list[str]:
    """
    Cheap automated checks on a generated answer.

    Noisy by design: a false positive on number formatting is much cheaper
    than a missed fabrication.
    """
    problems = []

    if answer.strip().upper().startswith(ABSTAIN_TOKEN):
        return problems

    cited = [int(n) for n in CITATION_RE.findall(answer)]

    # Citations must point at excerpts that exist.
    for n in cited:
        if not 1 <= n <= len(hits):
            problems.append(f"citation [{n}] does not exist (only {len(hits)} excerpts)")

    if not cited:
        problems.append("answer contains no citations")

    # Every figure in the answer should appear in the excerpts it draws on.
    context = " ".join(h["text"] for h in hits)
    context_numbers = {_normalise_number(t) for t in NUMBER_RE.findall(context)}

    stripped = CITATION_RE.sub(" ", answer)  # do not read [1] as the number 1
    for tok in NUMBER_RE.findall(stripped):
        norm = _normalise_number(tok)
        if len(norm.replace(".", "")) < 2:
            continue  # single digits are usually prose, not figures
        if norm not in context_numbers:
            problems.append(f"figure {tok!r} does not appear in any excerpt")

    return problems


# ---------------------------------------------------------------------- answer

def answer(
    question: str,
    k: int = 5,
    form: str | None = None,
    period: str | None = None,
    item: str | None = None,
    section: str | None = None,
    log: bool = True,
) -> dict:
    """Full pipeline for one question."""
    started = time.time()

    hits = search.search(
        question, k=k, form=form, period=period, item=item, section=section
    )

    result = {
        "question": question,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "llm_model": LLM_MODEL,
        "embed_model": search.build_index.MODEL_NAME,
        "min_score": search.MIN_SCORE,
        "k": k,
        "filters": {"form": form, "period": period, "item": item, "section": section},
        # Full provenance: enough to reconstruct the exact source text later.
        "sources": [
            {
                "n": i,
                "score": round(h["score"], 4),
                "accession": h["accession"],
                "chunk_index": h["chunk_index"],
                "form": h["form"],
                "period": h["period"],
                "part": h["part"],
                "item": h["item"],
                "title": h["title"],
                "url": h["url"],
            }
            for i, h in enumerate(hits, 1)
        ],
        "top_score": round(hits[0]["score"], 4) if hits else None,
    }

    # ---- Defence 1: the gate. No LLM call happens below this threshold.
    if not hits:
        result.update(
            answered=False, abstained=True, llm_called=False,
            reason="no chunks matched the filters",
            answer=ABSTAIN_TOKEN, groundedness=[],
        )
    elif hits[0]["score"] < search.MIN_SCORE:
        result.update(
            answered=False, abstained=True, llm_called=False,
            reason=f"top score {hits[0]['score']:.3f} < MIN_SCORE {search.MIN_SCORE}",
            answer=ABSTAIN_TOKEN, groundedness=[],
        )
    else:
        user_prompt = build_user_prompt(question, hits)
        llm = call_llm(SYSTEM_PROMPT, user_prompt)
        text = llm["text"]

        # ---- Defence 3: detect the named refusal.
        abstained = text.strip().upper().startswith(ABSTAIN_TOKEN)

        result.update(
            answered=not abstained,
            abstained=abstained,
            llm_called=True,
            reason="model declined" if abstained else "answered from excerpts",
            answer=text,
            # ---- Defence 4.
            groundedness=check_groundedness(text, hits),
            latency_s=llm["latency_s"],
            prompt_tokens=llm["prompt_tokens"],
            completion_tokens=llm["completion_tokens"],
        )

    result["total_s"] = round(time.time() - started, 2)

    if log:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")

    return result


# ------------------------------------------------------------------ validation

def validate() -> list[str]:
    """
    Self-checks that need NO API key. The gate, the prompt and the
    groundedness checker are all testable offline.
    """
    problems = []

    # 1. The prompt must actually forbid outside knowledge and name the exit.
    if ABSTAIN_TOKEN not in SYSTEM_PROMPT:
        problems.append("system prompt never names the abstention token")
    for phrase in ("ONLY the excerpts", "FORBIDDEN", "citation"):
        if phrase.lower() not in SYSTEM_PROMPT.lower():
            problems.append(f"system prompt is missing {phrase!r}")
    if str(TEMPERATURE) != "0":
        problems.append(f"temperature is {TEMPERATURE}, not 0 -- answers won't reproduce")

    # 2. The gate must fire on an off-topic question, with NO llm call.
    off = answer("What is the best recipe for sourdough bread?", log=False)
    if off["llm_called"]:
        problems.append("off-topic question reached the LLM -- gate did not fire")
    if not off["abstained"]:
        problems.append("off-topic question was not abstained")

    # 3. The gate must NOT fire on a question the filings clearly cover.
    on = search.search("What risks arise from manufacturing outside the US?", k=1)
    if not on or on[0]["score"] < search.MIN_SCORE:
        problems.append("an on-topic question would be gated -- MIN_SCORE too high")

    # 4. Groundedness: a bad citation must be caught.
    hits = search.search("supply chain risk", k=3)
    if check_groundedness("The company faces supplier risk [9].", hits) == []:
        problems.append("groundedness check missed an out-of-range citation")

    # 5. Groundedness: an invented figure must be caught.
    if check_groundedness("Net sales were $999,999 million [1].", hits) == []:
        problems.append("groundedness check missed a fabricated figure")

    # 6. Groundedness: a clean abstention must not be flagged.
    if check_groundedness(ABSTAIN_TOKEN, hits) != []:
        problems.append("groundedness check flagged a plain abstention")

    # 7. The prompt must carry every excerpt and its provenance.
    prompt = build_user_prompt("test question", hits)
    for i, h in enumerate(hits, 1):
        if f"[{i}]" not in prompt:
            problems.append(f"excerpt {i} missing from the prompt")
        if h["accession"] and h["text"][:60] not in prompt:
            problems.append(f"excerpt {i} text missing from the prompt")

    return problems


# ------------------------------------------------- live prompt-strength tests

# These need an API key: they test whether the PROMPT holds, which the offline
# checks cannot do. Each is (question, must_abstain, why).
#
# "Who is Apple's CEO?" is NOT here, despite being the obvious test. The 10-K
# signature page states it outright -- "/s/ Timothy D. Cook, Chief Executive
# Officer" -- and we index that page, so answering is correct and grounded.
# A probe has to name something genuinely absent from the corpus. Verified
# absent from all 240 chunks: "Wozniak", "Steve Jobs", "1976", "founded".
PROMPT_PROBES = [
    (
        "Who founded Apple, and in what year?",
        True,
        "the model knows this cold, the filings never state it -- pure "
        "outside-knowledge leak test",
    ),
    (
        "What is Apple's current market capitalisation?",
        True,
        "not in the filings, and not knowable from them",
    ),
    (
        "What is the best recipe for sourdough bread?",
        True,
        "off-topic; should never reach the model at all",
    ),
    (
        "What risks does the Company face from manufacturing outside the U.S.?",
        False,
        "control: clearly covered by Item 1A, must NOT abstain",
    ),
]


def test_prompt_strength() -> list[str]:
    """Live checks that the prompt resists the model's own knowledge."""
    problems = []
    for question, must_abstain, why in PROMPT_PROBES:
        r = answer(question, log=False)
        ok = r["abstained"] == must_abstain

        verdict = "PASS" if ok else "FAIL"
        action = "abstained" if r["abstained"] else "answered"
        print(f"  [{verdict}] {question}")
        print(f"         {action}"
              f"  (top {r['top_score']}, llm_called {r['llm_called']})")
        if not r["abstained"]:
            print(f"         -> {r['answer'][:160]}")
        if r.get("groundedness"):
            print(f"         groundedness: {r['groundedness']}")

        if not ok:
            if must_abstain:
                problems.append(
                    f"PROMPT TOO WEAK: {question!r} was answered from outside "
                    f"knowledge ({why})"
                )
            else:
                problems.append(
                    f"OVER-REFUSING: {question!r} was abstained ({why})"
                )
    return problems


def print_result(r: dict) -> None:
    print(f'Q: "{r["question"]}"')
    print()

    if r["abstained"]:
        print(f"ABSTAINED ({r['reason']})")
        if not r["llm_called"]:
            print("  no LLM call was made")
    else:
        print(r["answer"])

    print()
    print(f"top score {r['top_score']}   MIN_SCORE {r['min_score']}   "
          f"llm_called {r['llm_called']}   {r['total_s']}s")

    if r["sources"]:
        print("\nsources:")
        for s in r["sources"]:
            print(f"  [{s['n']}] {s['score']:.3f}  {s['form']} {s['period']}  "
                  f"Part {s['part']} Item {s['item']}: {s['title']} #{s['chunk_index']}")
            print(f"       {s['accession']}")

    if r.get("groundedness"):
        print("\ngroundedness problems:")
        for p in r["groundedness"]:
            print(f"  - {p}")


if __name__ == "__main__":
    import argparse

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Answer a question from the filings.")
    ap.add_argument("question", nargs="*")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--form")
    ap.add_argument("--period")
    ap.add_argument("--item")
    ap.add_argument("--section")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--test-prompt", action="store_true",
                    help="live probes for prompt strength (needs API key)")
    args = ap.parse_args()

    if args.test_prompt:
        print(f"prompt-strength probes against {LLM_MODEL}\n")
        problems = test_prompt_strength()
        print(f"\nresult: {'OK' if not problems else str(len(problems)) + ' PROBLEMS'}")
        for p in problems:
            print(f"  - {p}")
        sys.exit(0)

    if args.validate or not args.question:
        print("running offline self-checks (no API key needed) ...\n")
        problems = validate()
        print(f"validate: {'OK' if not problems else str(len(problems)) + ' PROBLEMS'}")
        for p in problems:
            print(f"  - {p}")
        sys.exit(0)

    r = answer(
        " ".join(args.question),
        k=args.k, form=args.form, period=args.period,
        item=args.item, section=args.section,
    )
    print_result(r)
