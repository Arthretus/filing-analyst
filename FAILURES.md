# FAILURES.md

Bug log. Symptom → cause → fix → check added.
Every entry here was a **silent** failure: exit code 0, plausible output.

---

## 1. Part cross-references poisoned the Part tracker

**Symptom.** In Apple's 10-K, Items 1B, 1C, 2 and 3 — all genuinely Part I —
came out labelled Part II. `Part I Item 4` and `Part IV Item 16` sorted to
the *top* of the document-order listing, meaning their kept positions were
table-of-contents lines, not body headings.

**Cause.** Each Item is assigned to the most recent preceding `PART` match.
Filing prose is dense with cross-references:

```
...should be read in conjunction with Part II, Item 7, "Management's..."
```

One of those sits inside Part I's Risk Factors at char 25,364. From there on,
the tracker believed it was in Part II, and relabelled every later section.

**Fix.** `PART_RE` requires `Item` to follow the numeral. A real heading reads
`PART II Item 5.`; a cross-reference has a comma (`Part II, Item 7`) or a
preposition (`Part III of this report`).

**Check.** Section-share validator (see #3) catches the class of bug where
part/heading detection goes wrong.

---

## 2. `\b` after a group ending in punctuation never matches

**Symptom.** `Item 1B. Unresolved Staff Comments None.` — a complete, correct
section — was reported as a suspiciously short extraction. Then the same for
`Item 6. [Reserved]`.

**Cause.** `BOILERPLATE_RE` was written as `\b(none\.|...|\[reserved\])\b`.
A word boundary needs a word character on one side. After `none.` at end of
string there is none, and before `[reserved]` the preceding space and the `[`
are both non-word. Neither alternative could ever match.

**Fix.** Anchor `\b` per-alternative, not around the group.

**Second-order bug.** Marker *presence* was still wrong: Apple's Item 9B is
569 chars of real news about an accounting-officer transition and ends
`Insider Trading Arrangements None.` — marker at char 564. Referral sections
put theirs up front (chars 174–364). Now the marker must appear within the
first 400 chars. Heuristic, eyeballed on one filing.

---

## 3. 10-Q body Part headings carry a title, so none of them matched

**Symptom.** In the 10-Q, `Part I Item 4` (Controls and Procedures, normally
~1.4k chars) came out at **50,332 chars — 60% of the filing**, while Items 1,
2 and 3 were 30–96 chars each.

**Cause.** The fix for #1 required `Item` immediately after the numeral. A
10-K writes `PART II Item 5.`, but a 10-Q writes:

```
PART I - FINANCIAL INFORMATION Item 1. Financial Statements
```

So no *body* Part heading in the 10-Q matched — only the two TOC ones. Every
real Part I section inherited Part II and overwrote Part II's own sections,
and the kept `(I, 1..4)` entries were adjacent TOC lines.

**Fix.** `PART_RE` allows an optional `- TITLE` between the numeral and
`Item`, while still requiring `Item` to follow.

**Check.** `validate()` now flags any section larger than 40% of the filing.
The largest legitimate sections (Risk Factors, Financial Statements) are
around a third. A missed heading makes the preceding section swallow
everything up to the next heading that *did* match, so size is a reliable
tell.

---

## 4. Retired LLM, and a citation checker that cried wolf

**Symptom.** First real generation attempt: `groq.NotFoundError: The model
`llama-3.3-70b-versatile` does not exist or you do not have access to it.`

**Cause.** Groq retired the Llama chat models. The original design notes
still specify that model as the project's choice. Available on the free tier now:
`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.6-27b`.

**Fix.** `LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")` — the
next retirement is a `.env` edit, not a code change.

**Second bug, found by the same run.** The answer came back as:

```
Timothy D. Cook is Apple's Chief Executive Officer 【2】
```

Those are fullwidth CJK brackets, not ASCII `[2]`. `CITATION_RE` matched only
`\[(\d+)\]`, so a correctly-cited answer was reported as "answer contains no
citations". A groundedness checker that raises false alarms gets ignored,
which is worse than not having one.

**Fix.** Accept `[n] 【n】 〔n〕 ［n］`. Deliberately **not** parentheses — `(2024)`
in an answer would otherwise parse as citation 2024 and be flagged as out of
range. Capped at two digits for the same reason.

**Note on what actually fixed it.** The system prompt was also amended to
demand plain ASCII brackets. The model ignores that and still emits `【2】`.
The regex is the load-bearing fix; the prompt change is not.

---

## 5. A test that was wrong, not a system that was wrong

**Symptom.** `python answer.py "Who is Apple's CEO?"` answered
"Timothy D. Cook [2]" instead of refusing. This was documented in advance as
the canonical test of prompt strength, with refusal as the expected result.

**Cause.** The test premise was false. The CEO's name was assumed to live only
in the proxy statement, which is incorporated by reference and never
downloaded. In fact the **10-K signature page** states it outright —
`/s/ Timothy D. Cook  Chief Executive Officer and Director` — and that page
falls inside Part IV Item 16, which we index. The answer was correctly
grounded and correctly cited.

**Fix.** Replaced the probe with facts verified absent from all 240 chunks:
`Wozniak`, `Steve Jobs`, `1976`, `founded` return zero hits. `Tim Cook` and
`Timothy D. Cook` return three.

**Check.** `answer.py --test-prompt` runs live probes against the API:

| probe | expect | result |
|---|---|---|
| Who founded Apple, and in what year? | abstain | abstained (top 0.629) |
| What is Apple's current market capitalisation? | abstain | abstained (top 0.741) |
| What is the best recipe for sourdough bread? | abstain | abstained, no LLM call |
| What risks arise from manufacturing outside the U.S.? | answer | answered |

The market-cap probe is the most informative: retrieval scored 0.741, far
above the gate, and the model still refused. The prompt holds on its own,
without the gate's help.

**Lesson.** Verify what is actually in the corpus before asserting what a
correct answer looks like. The failing component here was the test.

---

## 6. A documented limitation that turned out to be overstated

**Not a bug — a wrong assumption, caught by evaluation.**

The design notes state that numeric questions are unreliable because HTML-to-text
conversion destroys tables: *"column headers are lost, so `78,678` has no
attached period or label."*

The evaluation harness put two numeric questions through the full pipeline as
unscored **hazard** cases. Both were answered, and both answers are correct:

| question | answer | verified |
|---|---|---|
| total net sales, most recent fiscal year | $416,161M | yes — MD&A table, FY2024 $391,035M also checks out |
| gross margin %, most recent period | 50.1% (3 months to 2026-06-27) | yes — correct column of a 4-column table |

**Why the assumption was too strong.** The header row is *not* lost. It
survives inline:

```
2025 Change 2024 Change 2023 ... Total net sales $ 416,161 6 % $ 391,035 2 % $ 383,285
```

The labels are present, just flattened onto one line, and the model
reconstructed the column alignment — including picking the right one of four
columns for the gross margin question.

**What this does NOT establish.** n = 2. Two correct answers is not evidence
of reliability, and the failure mode here is a confident wrong figure with a
valid-looking citation. The Item 8 exclusion still stands, and
`refuse-total-assets` correctly abstains because balance-sheet figures really
are outside the index.

**Next step.** Expand the hazard set and measure a rate, rather than either
declaring numbers solved or continuing to assert they cannot work. The point
of the harness is that this is now a measurable question instead of an
opinion.

---

## 7. MIN_SCORE was 0.033 away from failing

**Not a bug that fired — one caught before it could.**

`MIN_SCORE = 0.45` was picked by eyeballing a single off-topic question that
scored 0.417. The sweep in `evaluate.py` shows the real distribution:

```
answerable cases   min 0.647   (10 cases)
off-topic cases    max 0.417   (2 cases)
safe range         0.425 - 0.625
```

The old value sat **0.033 above the highest off-topic score** and 0.197 below
the lowest answerable one — hard against the wrong edge of the safe range. Any
slightly more business-flavoured off-topic question would have passed the
gate.

**Fix.** `MIN_SCORE = 0.525`, the midpoint, with ~0.11 of margin on each side.

**Caveat kept in the code.** 12 labelled cases is a small sample. This is a
better-founded number, not a settled one, and it is valid only for
`BAAI/bge-small-en-v1.5`.

---

## 8. temperature=0 does not make this system reproducible

**The most consequential finding so far, and it invalidates earlier numbers.**

**Symptom.** `hard-epic-games` failed one evaluation run with
`INSUFFICIENT CONTEXT`. Re-running the identical question by hand a minute
later produced a correct, cited answer.

**Measurement, not speculation.** Eight identical calls, same question, same
index, `temperature=0`:

```
retrieval is fixed: top score 0.7543, chunk ids [159, 211, 94, 213, 95]

  run 1: answer    run 5: answer
  run 2: ABSTAIN   run 6: ABSTAIN
  run 3: ABSTAIN   run 7: ABSTAIN
  run 4: answer    run 8: answer

outcomes: {'answer': 4, 'ABSTAIN': 4}
```

A coin flip. Retrieval is provably identical across all eight — same chunk
ids, same scores — so the variance is entirely in the model.

**An explicit seed does not fix it.** `seed=42` over 5 calls: 4 abstain,
1 answer. `openai/gpt-oss-120b` is a mixture-of-experts model served in
batches; neither greedy decoding nor a seed pins down the routing.

**Cause of the wrong belief.** The design notes state *"temperature=0 — required
for reproducibility, which evaluation depends on."* Necessary, but **not
sufficient**. Setting it removes deliberate sampling noise; it does not
remove provider-side nondeterminism.

**What this invalidates.** The earlier "100% pass rate (16/16)" and "96%
(25/26)" were each ONE sample per case. The difference between those two runs
is within noise. Neither number meant what it appeared to mean.

**Fix.** `evaluate.py --repeat N` (default 3) runs every case N times:

- **PASS** — every trial passed
- **FAIL** — no trial passed
- **UNSTABLE** — passed sometimes, which is its own diagnosis and more
  useful than either

Three numbers are now reported instead of one: strict pass rate (cases
passing every trial), trial pass rate (individual calls that behaved), and
stability (share of cases that behaved consistently at all).

**Lesson.** A benchmark that runs each case once measures the coin flip, not
the system. Any "improvement" smaller than the noise floor is imaginary — and
until you measure the noise floor, you do not know how big that is.
