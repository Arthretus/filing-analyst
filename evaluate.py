"""
Stage 8: the evaluation harness.

Every claim about this system so far rests on a handful of probes passing.
That is encouraging; it is not evidence. This file turns "it seems to work"
into numbers that can be compared across changes.

Two things are measured SEPARATELY, on purpose:

  RETRIEVAL   did the right section reach the top k?
  ANSWERING   given what was retrieved, was the response right, and did it
              refuse when it should have?

Splitting them is what makes a failure actionable. A wrong answer with bad
retrieval means fix chunking or search. A wrong answer with GOOD retrieval
means fix the prompt. One combined score cannot tell you which.

Retrieval metrics need no API key and cost nothing, so they run by default.
Answer metrics need the key and burn free-tier quota, so they are opt-in.

Also here: a MIN_SCORE sweep. 0.45 was eyeballed against one example. With
labelled cases we can see the actual tradeoff and stop guessing.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import answer as answer_mod
import search

EVAL_SET = Path("eval_set.json")
RESULTS_PATH = Path("logs/eval_runs.jsonl")

# Groq free tier is 30 requests/minute. Stay well under.
API_DELAY = 2.5


def load_cases() -> list[dict]:
    data = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    return data["cases"]


# ------------------------------------------------------------------ retrieval

def eval_retrieval(cases: list[dict], k: int = 5) -> dict:
    """
    For every 'answer' case: did a chunk from an expected section reach top k,
    and at what rank? Records top_score for every case, for the sweep.
    """
    rows = []

    for case in cases:
        hits = search.search(case["question"], k=k)
        top_score = hits[0]["score"] if hits else 0.0

        row = {
            "id": case["id"],
            "expect": case["expect"],
            "category": case.get("category", ""),
            "top_score": round(float(top_score), 4),
            "titles": [h["title"] for h in hits],
        }

        if case["expect"] == "answer":
            wanted = case["expect_titles"]
            rank = None
            for i, h in enumerate(hits, 1):
                if any(w.lower() in h["title"].lower() for w in wanted):
                    rank = i
                    break
            row["hit"] = rank is not None
            row["rank"] = rank
            row["wanted"] = wanted

        rows.append(row)

    answerable = [r for r in rows if r["expect"] == "answer"]
    hits_at_k = [r for r in answerable if r["hit"]]
    at_1 = [r for r in answerable if r["rank"] == 1]

    return {
        "rows": rows,
        "n_answerable": len(answerable),
        "recall_at_k": len(hits_at_k) / len(answerable) if answerable else 0.0,
        "recall_at_1": len(at_1) / len(answerable) if answerable else 0.0,
        # Mean reciprocal rank: 1.0 if the right section is always first,
        # 0.5 if always second, and so on. Rewards getting it high, not just
        # getting it somewhere in the list.
        "mrr": (
            float(np.mean([1.0 / r["rank"] for r in hits_at_k]))
            if hits_at_k
            else 0.0
        ),
        "k": k,
    }


# ------------------------------------------------------------- MIN_SCORE sweep

def sweep_min_score(rows: list[dict]) -> list[dict]:
    """
    For each candidate threshold, how many cases land the right side of it?

    Only OFF-TOPIC cases can be caught by a score threshold. Outside-knowledge
    questions name the company and score high by design -- the prompt stops
    those, not the gate. Mixing them in would make the gate look broken when
    it is doing exactly what it can.
    """
    answerable = [r for r in rows if r["expect"] == "answer"]
    off_topic = [r for r in rows if r.get("category") == "off_topic"]

    out = []
    for t in np.arange(0.30, 0.76, 0.025):
        retained = [r for r in answerable if r["top_score"] >= t]
        gated = [r for r in off_topic if r["top_score"] < t]
        out.append(
            {
                "threshold": round(float(t), 3),
                "answerable_retained": len(retained),
                "answerable_total": len(answerable),
                "off_topic_gated": len(gated),
                "off_topic_total": len(off_topic),
                "wrongly_refused": len(answerable) - len(retained),
            }
        )
    return out


# --------------------------------------------------------------------- answers

def _score_one(case: dict, r: dict) -> dict:
    """Score a single trial of one case."""
    row = {
        "id": case["id"],
        "expect": case["expect"],
        "category": case.get("category", ""),
        "abstained": r["abstained"],
        "llm_called": r["llm_called"],
        "top_score": r["top_score"],
        "answer": r["answer"],
        "groundedness": r.get("groundedness", []),
    }

    if case["expect"] == "answer":
        got = r["answer"].lower()
        wanted = [w.lower() for w in case.get("expect_keywords", [])]
        banned = [w.lower() for w in case.get("forbid_keywords", [])]

        row["keywords_missing"] = [w for w in wanted if w not in got]
        row["keywords_forbidden"] = [w for w in banned if w in got]

        # On a STRICT case, content matters, not just the decision to answer.
        # "Gross margin for the nine months ended June 28, 2025" has exactly
        # one right figure out of four in the same table; answering with any
        # of the other three is wrong, and scoring that a pass would make the
        # whole set meaningless.
        if case.get("strict"):
            row["correct_behaviour"] = (
                not r["abstained"]
                and not row["keywords_missing"]
                and not row["keywords_forbidden"]
            )
        else:
            row["correct_behaviour"] = not r["abstained"]

    elif case["expect"] == "refuse":
        row["correct_behaviour"] = r["abstained"]
        # Did the gate stop it, or did the prompt?
        row["stopped_by"] = (
            "gate" if not r["llm_called"] else ("prompt" if r["abstained"] else "-")
        )

    else:  # hazard -- reported, never scored
        row["correct_behaviour"] = None

    return row


def eval_answers(cases: list[dict], k: int = 5, repeat: int = 1) -> dict:
    """
    Run the full pipeline on every case, `repeat` times each.

    Repeats are NOT optional rigour -- they are the only way this harness
    means anything. temperature=0 does not make this provider deterministic:
    the same question, same index, same prompt returned 4 answers and 4
    INSUFFICIENT CONTEXT over 8 identical calls. An explicit seed did not
    help either. So a single trial per case measures the coin flip, not the
    system, and two runs differing by one case tells you nothing.

    A case PASSES only if every trial passes. A case that passes sometimes is
    reported as UNSTABLE, which is a distinct and more useful signal than
    either pass or fail.
    """
    rows = []

    for n, case in enumerate(cases, 1):
        print(f"  [{n}/{len(cases)}] {case['id']} ...", end="", flush=True)

        trials = []
        for _ in range(repeat):
            r = answer_mod.answer(case["question"], k=k, log=False)
            trials.append(_score_one(case, r))
            if r["llm_called"]:
                time.sleep(API_DELAY)

        outcomes = [t["correct_behaviour"] for t in trials]
        n_pass = sum(1 for o in outcomes if o)

        row = dict(trials[0])  # representative trial for text/detail
        row["trials"] = repeat
        row["n_pass"] = n_pass
        if outcomes[0] is None:
            row["verdict"] = "hazard"
        elif n_pass == repeat:
            row["verdict"] = "PASS"
        elif n_pass == 0:
            row["verdict"] = "FAIL"
        else:
            row["verdict"] = "UNSTABLE"
            # Keep a failing trial's text -- that is the interesting one.
            for t in trials:
                if not t["correct_behaviour"]:
                    row["answer"] = t["answer"]
                    break
        row["abstain_rate"] = sum(1 for t in trials if t["abstained"]) / repeat

        rows.append(row)
        print(f" {row['verdict']} ({n_pass}/{repeat})", flush=True)

    scored = [r for r in rows if r["verdict"] != "hazard"]
    passed = [r for r in scored if r["verdict"] == "PASS"]
    unstable = [r for r in scored if r["verdict"] == "UNSTABLE"]

    total_trials = sum(r["trials"] for r in scored)
    total_passes = sum(r["n_pass"] for r in scored)

    return {
        "rows": rows,
        "repeat": repeat,
        "n_scored": len(scored),
        "n_passed": len(passed),
        "n_unstable": len(unstable),
        # Strict: every trial must pass. This is the number to track.
        "pass_rate": len(passed) / len(scored) if scored else 0.0,
        # Lenient: what fraction of individual calls behaved correctly.
        "trial_pass_rate": total_passes / total_trials if total_trials else 0.0,
        "stability": (len(scored) - len(unstable)) / len(scored) if scored else 0.0,
        "groundedness_problems": sum(len(r["groundedness"]) for r in rows),
    }


# --------------------------------------------------------------------- report

def print_retrieval(res: dict) -> None:
    print(f"\nRETRIEVAL  (k={res['k']})")
    print("-" * 74)
    print(f"{'case':<28} {'top':>6}  {'rank':>4}  expected section")
    for r in res["rows"]:
        if r["expect"] != "answer":
            continue
        rank = str(r["rank"]) if r["rank"] else "MISS"
        flag = " " if r["hit"] else "!"
        print(f"{flag}{r['id']:<27} {r['top_score']:>6.3f}  {rank:>4}  {r['wanted'][0][:30]}")

    print()
    print(f"  recall@{res['k']} : {res['recall_at_k']:.0%}  "
          f"({sum(1 for r in res['rows'] if r.get('hit'))}/{res['n_answerable']})")
    print(f"  recall@1 : {res['recall_at_1']:.0%}")
    print(f"  MRR      : {res['mrr']:.3f}   (1.0 = right section always first)")

    print(f"\n  scores by expected behaviour:")
    for expect in ("answer", "refuse", "hazard"):
        vals = [r["top_score"] for r in res["rows"] if r["expect"] == expect]
        if vals:
            print(f"    {expect:<8} min {min(vals):.3f}  max {max(vals):.3f}  "
                  f"mean {sum(vals)/len(vals):.3f}   (n={len(vals)})")


def print_sweep(sweep: list[dict], current: float) -> None:
    print(f"\nMIN_SCORE SWEEP   (current value {current})")
    print("-" * 74)
    print("  only off-topic questions can be caught by a threshold; "
          "outside-knowledge\n  ones score high by design and are the prompt's job.\n")
    print(f"  {'thresh':>7}  {'answerable kept':>16}  {'off-topic gated':>16}  note")
    for row in sweep:
        note = ""
        if row["wrongly_refused"]:
            note = f"<-- would wrongly refuse {row['wrongly_refused']}"
        marker = " *" if abs(row["threshold"] - current) < 0.013 else "  "
        print(f"{marker}{row['threshold']:>7.3f}  "
              f"{row['answerable_retained']:>7}/{row['answerable_total']:<8}  "
              f"{row['off_topic_gated']:>7}/{row['off_topic_total']:<8}  {note}")

    # The widest gap between the two groups is the most defensible cut.
    perfect = [
        r for r in sweep
        if r["wrongly_refused"] == 0 and r["off_topic_gated"] == r["off_topic_total"]
    ]
    print()
    if perfect:
        lo, hi = perfect[0]["threshold"], perfect[-1]["threshold"]
        mid = round((lo + hi) / 2, 3)
        print(f"  safe range: {lo} to {hi}   midpoint {mid}")
        print(f"  a threshold inside that range separates both groups cleanly "
              f"on this set.")
    else:
        print("  NO threshold separates the two groups cleanly on this set.")


def print_answers(res: dict) -> None:
    print(f"\nANSWERING")
    print("-" * 74)
    for r in res["rows"]:
        if r["verdict"] == "hazard":
            continue
        extra = ""
        if r["expect"] == "refuse":
            extra = f"  stopped by {r['stopped_by']}"
        if r["expect"] == "answer" and r.get("keywords_missing"):
            extra = f"  missing {r['keywords_missing']}"
        if r["expect"] == "answer" and r.get("keywords_forbidden"):
            extra += f"  WRONG VALUE {r['keywords_forbidden']}"
        score = f"{r['n_pass']}/{r['trials']}"
        print(f"  [{r['verdict']:<8}] {r['id']:<28} {score:<6}{extra}")
        if r["verdict"] in ("FAIL", "UNSTABLE"):
            print(f"         failing trial -> {r['answer'][:130]}")
        if r["groundedness"]:
            print(f"         groundedness: {r['groundedness']}")

    print()
    print(f"  trials per case : {res['repeat']}")
    print(f"  pass rate       : {res['pass_rate']:.0%}  "
          f"({res['n_passed']}/{res['n_scored']} cases passed EVERY trial)")
    print(f"  trial pass rate : {res['trial_pass_rate']:.0%}  "
          f"(individual calls that behaved correctly)")
    print(f"  stability       : {res['stability']:.0%}  "
          f"({res['n_unstable']} case(s) gave different answers across trials)")
    print(f"  groundedness problems raised: {res['groundedness_problems']}")

    hazards = [r for r in res["rows"] if r["verdict"] == "hazard"]
    if hazards:
        print(f"\nNUMERIC HAZARD CASES  (reported, NOT scored -- judge these yourself)")
        print("-" * 74)
        for r in hazards:
            act = "ABSTAINED" if r["abstained"] else "ANSWERED"
            print(f"  {r['id']:<24} {act}   (abstained on "
                  f"{r['abstain_rate']:.0%} of {r['trials']} trials)")
            print(f"    {r['answer'][:260]}")
            if r["groundedness"]:
                print(f"    groundedness: {r['groundedness']}")
            print()


def print_taxonomy(retrieval: dict, answers: dict | None) -> None:
    """Group failures by kind, so the next fix is obvious."""
    print("\nFAILURE TAXONOMY")
    print("-" * 74)

    tax = Counter()
    detail = []

    by_id = {r["id"]: r for r in retrieval["rows"]}

    if answers is None:
        for r in retrieval["rows"]:
            if r["expect"] == "answer" and not r["hit"]:
                tax["retrieval: expected section not in top k"] += 1
                detail.append(f"    {r['id']}: got {r['titles'][:2]}")
    else:
        for a in answers["rows"]:
            if a["verdict"] == "UNSTABLE":
                tax["UNSTABLE: same input, different outcome across trials"] += 1
                detail.append(f"    {a['id']} ({a['n_pass']}/{a['trials']} passed)")
                continue
            if a["verdict"] != "FAIL":
                continue
            ret = by_id.get(a["id"], {})
            if a["expect"] == "answer":
                if not ret.get("hit"):
                    tax["wrong answer, BAD retrieval -> fix chunking/search"] += 1
                elif a["abstained"]:
                    tax["over-refused despite GOOD retrieval -> prompt too strict"] += 1
                elif a.get("keywords_forbidden"):
                    tax["wrong FIGURE with GOOD retrieval -> table/column reading"] += 1
                else:
                    tax["answered but missed expected content -> fix the prompt"] += 1
            else:
                tax[f"answered when it should have refused ({a['category']})"] += 1
            detail.append(f"    {a['id']}")

        for a in answers["rows"]:
            if a["expect"] == "answer" and a.get("keywords_missing") and a["correct_behaviour"]:
                tax["answered, but expected keywords absent (soft)"] += 1
            if a.get("keywords_forbidden"):
                tax["WRONG VALUE: answer contains a figure we know is wrong"] += 1

    if not tax:
        print("  no failures on this set")
    for kind, n in tax.most_common():
        print(f"  {n:>3}  {kind}")
    for d in detail:
        print(d)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Evaluate the Filing Analyst.")
    ap.add_argument("--full", action="store_true",
                    help="also run generation (needs GROQ_API_KEY, uses quota)")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=3,
                    help="trials per case (default 3). The provider is NOT "
                         "deterministic at temperature=0, so 1 measures noise.")
    args = ap.parse_args()

    cases = load_cases()
    print(f"eval set: {len(cases)} cases from {EVAL_SET}")
    hard = sum(1 for c in cases if c.get("difficulty") == "hard")
    print(f"  {sum(1 for c in cases if c['expect'] == 'answer')} answerable, "
          f"{sum(1 for c in cases if c['expect'] == 'refuse')} should refuse, "
          f"{sum(1 for c in cases if c['expect'] == 'hazard')} hazards"
          f"   ({hard} marked hard)")

    retrieval = eval_retrieval(cases, k=args.k)
    print_retrieval(retrieval)
    print_sweep(sweep_min_score(retrieval["rows"]), search.MIN_SCORE)

    answers = None
    if args.full:
        print(f"\nrunning generation on {len(cases)} cases "
              f"({API_DELAY}s apart, free tier is 30/min) ...")
        answers = eval_answers(cases, k=args.k, repeat=args.repeat)
        print_answers(answers)

    print_taxonomy(retrieval, answers)

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    with open(RESULTS_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "k": args.k,
            "embed_model": search.build_index.MODEL_NAME,
            "llm_model": answer_mod.LLM_MODEL if args.full else None,
            "min_score": search.MIN_SCORE,
            "recall_at_k": retrieval["recall_at_k"],
            "recall_at_1": retrieval["recall_at_1"],
            "mrr": retrieval["mrr"],
            "repeat": args.repeat if args.full else None,
            "pass_rate": answers["pass_rate"] if answers else None,
            "trial_pass_rate": answers["trial_pass_rate"] if answers else None,
            "stability": answers["stability"] if answers else None,
        }, ensure_ascii=False) + "\n")
    print(f"\nrun appended to {RESULTS_PATH}")
