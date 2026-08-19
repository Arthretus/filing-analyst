# NOTES.md — where we are, in plain English

A running note for this project. Written assuming you know nothing about any
of this. Every term is explained the first time it appears.

---

## What we are actually building

A program where you type a question like *"What are Apple's main business
risks?"* and it answers **using only the text of Apple's official filings**,
tells you exactly which page it got the answer from, and says **"I don't
know"** when the filings don't cover it.

That last part is the hard part and the whole point.

### Why not just ask a chatbot directly?

Three reasons:

1. **It won't fit.** Apple's annual report is about 200,000 characters. You
   can't paste that into a chat box, and even where you technically can, the
   model gets worse at finding things in the middle of very long text.
2. **It can't prove anything.** If a model answers from memory, it cannot
   tell you *which paragraph* said it. In finance, an answer you can't trace
   is worthless.
3. **It makes things up.** When a model doesn't know, it produces something
   plausible rather than admitting ignorance. A confidently wrong number is
   worse than no number.

So instead of handing the model the whole document, we **find the three or
four relevant paragraphs ourselves** and hand it only those, with strict
instructions to use nothing else.

That technique has a name: **RAG — Retrieval-Augmented Generation.**
"Retrieval" = we go find the right text. "Generation" = the model writes the
answer. "Augmented" = the model's answer is powered by what we found, not by
what it remembers.

---

## Vocabulary you need (and nothing more)

| Term | What it means here |
|---|---|
| **SEC EDGAR** | The US government's free public website where every listed company files its official reports. No account needed. |
| **10-K** | A company's annual report. Long, ~200k characters. Legally required, rigidly structured. |
| **10-Q** | The quarterly version. Shorter, ~80k characters. |
| **Filing** | One submitted document — one 10-K, one 10-Q. |
| **CIK** | EDGAR's internal ID number for a company. Apple is 320193. |
| **Chunk** | A small piece of a document, a few paragraphs long. We search over chunks, not whole documents. |
| **Embedding / vector** | A list of 384 numbers that represents the *meaning* of a chunk. Two chunks about similar things get similar lists. This is what lets a computer find text by meaning instead of by exact keyword. |
| **LLM** | The language model that writes the final answer. We're using Llama 3.3 via Groq, which is free. |
| **Abstain** | Refuse to answer. Our system does this on purpose when the evidence is weak. |

---

## The five stages

Think of it as an assembly line. Each stage is one file. Each takes the
previous stage's output.

```
you type "AAPL"
   │
   1. ingest.py      download the filing from EDGAR, turn the web page into plain text
   2. sections.py    cut the text into its official parts ("Item 1A: Risk Factors")
   3. build_index.py cut those parts into chunks, turn each chunk into numbers
   4. search.py      turn your question into numbers, find the closest chunks
   5. answer.py      hand those chunks to the LLM: "answer using ONLY this"
```

**All five stages are built and running end to end, with a real language
model generating real answers - plus an evaluation harness that measures how
well the whole thing actually works.**

---

## What each finished stage does

### Stage 1 — `ingest.py`  ✅ working

Takes a ticker symbol like `AAPL` and ends up with clean readable text.

1. Looks up `AAPL` → CIK `320193` in a table EDGAR publishes.
2. Asks EDGAR for a list of Apple's filings.
3. Downloads the actual document.
4. Strips out all the web-page markup, leaving plain readable English.
5. Saves everything to `cache/` so we never download the same thing twice.

**The tricky bit.** Modern filings are not simple web pages. They contain a
*hidden* machine-readable layer stuffed with things like
`P1Y P1Y fasb.org/us-gaap...`. If you don't remove it, you end up with pages
of that gibberish instead of the actual report — and nothing crashes, so you
wouldn't notice.

**Result:** 206,727 characters of clean Apple 10-K text.

### Stage 2 — `sections.py`  ✅ working

Filings have a legally fixed structure — Item 1 is always Business, Item 1A
is always Risk Factors, Item 7 is always management's commentary. Knowing
which section a piece of text came from is what lets us later say *"this
answer came from Part I, Item 1A: Risk Factors."*

This stage finds those headings and cuts the document at them.

**Result:** 23 sections for the 10-K, 11 for the 10-Q, all correctly
labelled.

### Stage 3 - `build_index.py`  [DONE]

Turns sections into something searchable. Three jobs:

1. **Chunk.** Cut each section into pieces of about 1,200 characters. The
   embedding model physically cannot read more than roughly 2,000 characters
   at a time - and if you give it more, it silently reads the first part and
   throws the rest away without complaining. Chunks overlap by ~200
   characters so an idea sitting on a cut line stays whole in at least one
   piece.

2. **Add a heading line.** Every chunk gets this glued to the front before
   being turned into numbers:

   ```
   Apple Inc. | 10-K | 2025-09-27 | Part I Item 1A: Risk Factors
   ```

   A bare paragraph does not say who or when it is about. In this project's
   earlier notes, adding that line improved how well the right chunk gets
   found by **4.7 times**. It matters more than which model you pick.

3. **Embed and save.** Each chunk becomes 384 numbers. All 240 of them go
   into one file, `index.pkl`.

**We deliberately leave things out.** Empty sections (the ones that just say
`None.`) have nothing to find. And the whole Financial Statements section is
excluded, because it is tables - and as noted below, flattened tables produce
numbers with no year attached. Indexing those would only create ways to
answer wrongly.

**The index records which model built it.** Different embedding models
produce numbers on completely different scales, so a "how similar is this"
score of 0.45 means one thing for one model and something else entirely for
another. Storing the name inside the file lets the next stage refuse to run
against a mismatched index.

**Result:** 240 chunks from 3 filings (one annual report, two quarterlies).

### Stage 4 - `search.py`  [DONE]

Given a question, find the handful of chunks most likely to answer it.

1. **Turn the question into 384 numbers**, the same way chunks were turned
   into numbers - with one difference. This model expects a fixed phrase
   glued to the front of a *question* and never to a *passage*:

   ```
   Represent this sentence for searching relevant passages: <your question>
   ```

   A question and the paragraph that answers it share almost no wording.
   That marker is what the model was trained to bridge the gap with. Adding
   it to the chunks too would cancel the benefit.

2. **Score all 240 chunks at once.** Because every vector was scaled to
   length 1, comparing two of them is just multiply-and-add. All 240
   comparisons happen in a single operation. The same line of code would
   work for 240,000 chunks.

3. **Filter**, if you want - by form (`--form 10-K`), by period, or by
   section (`--section Risk`).

4. **Drop near-duplicates.** Take the best chunk, then only accept the next
   one if it isn't nearly identical to something already chosen.

**Why step 4 exists, measured on a real question.** Asking about the Google
search licensing arrangement, without dedupe:

```
1. 0.756  10-Q 2026-06-27  Item 1A
2. 0.755  10-Q 2026-03-28  Item 1A   <- same passage
3. 0.724  10-K 2025-09-27  Item 1A   <- same passage again
4. 0.629  10-K 2025-09-27  Item 1A
```

Three of four slots spent on one paragraph. With dedupe on, all four slots
hold different text.

**The refusal threshold.** `MIN_SCORE = 0.45`. If the best chunk scores below
that, stage 5 will refuse to answer rather than guess. Asking *"What is the
best recipe for sourdough bread?"* tops out at **0.417** - safely below.

But be honest about that: 0.417 against 0.45 is a margin of 0.033. Thin. A
slightly more business-sounding off-topic question could sneak over. That
number was eyeballed, not measured against a set of known-correct examples,
and fixing that properly is a later step on the roadmap.

**Also note:** this threshold belongs to *this* embedding model only.
Different models produce scores on completely different scales, so `search.py`
refuses to run if `index.pkl` was built by a different one.

### Stage 5 - `answer.py`  [DONE, needs an API key to generate]

The last stage. Take the chunks stage 4 found, hand them to the language
model, and get back a written answer with citations - or an honest refusal.

There are **four separate defences** here, because each one leaks on its own.

**Defence 1: the gate.** If the best chunk scores below 0.45, refuse
immediately - *without contacting the model at all*. Given thin evidence a
model will still produce something plausible. The cheapest way to avoid that
is not to ask.

**Defence 2: the prompt.** The model already knows a great deal about Apple
from its training. The instructions state that this knowledge is FORBIDDEN,
that only the supplied excerpts may be used, and that figures must be quoted
exactly rather than reworded.

**Defence 3: a named refusal.** The model is given one exact phrase to output
when the excerpts fall short: `INSUFFICIENT CONTEXT`. Writing "don't answer
if unsure" does not work - models are pulled hard toward being helpful.
Giving refusal its own concrete label makes declining as easy an action as
answering, and lets our code detect it reliably instead of guessing from the
wording.

**Defence 4: checking the answer afterwards.** Two automatic checks:

- Every `[1]`, `[2]` citation must point at an excerpt that exists.
- Every figure in the answer must actually appear in the excerpts.

This one is *deliberately noisy*. It will sometimes complain about a number
that was merely reformatted. That is a price worth paying to catch an
invented one.

**One more setting: `temperature = 0`.** Temperature controls randomness. At
0, the same question gives the same answer every time. Without that you
cannot evaluate anything, because you can never tell a real improvement from
random variation.

**Everything gets logged.** Every question - including refused ones - is
written to `logs/queries.jsonl` with the accession number and chunk index of
every source consulted. Months later you can reconstruct exactly what text
produced any given answer. Refusals are logged too, so you can audit *why*
something was declined.

**Confirmed working right now**, with no API key:

```
Q: "What is the best recipe for sourdough bread?"
ABSTAINED (top score 0.417 < MIN_SCORE 0.45)
  no LLM call was made
```

### Stage 8 - `evaluate.py`  [DONE]

Everything above was justified by a handful of examples working. That is
encouraging, but it is not evidence. This stage turns "it seems to work" into
numbers you can compare before and after a change.

**The golden set** (`eval_set.json`) is 18 questions with known-correct
behaviour:

- **10 answerable** - the filings cover these; refusing would be a failure.
- **6 that must be refused** - verified absent from all 240 chunks before
  being added to the list. Two are simply off-topic; four are things the
  model *knows* but the filings never state.
- **2 numeric "hazards"** - reported but deliberately **not** scored, because
  the true figures had not been independently checked.

Including questions that *must* be refused is the important part. If you only
measure answerable questions, the winning strategy is to never refuse - which
is precisely the behaviour this whole project exists to prevent.

**Two things are measured separately**, and this is the design decision that
makes failures fixable:

| Measured | Question it answers |
|---|---|
| **Retrieval** | Did the right section reach the top of the results? |
| **Answering** | Given what was found, was the response right? |

If an answer is wrong you need to know *which* half broke. Bad retrieval means
fix the chunking or the search. Good retrieval with a bad answer means fix the
prompt. A single combined score cannot tell you which, so you would be
guessing.

**The results:**

```
RETRIEVAL   recall@1  100%   (right section ranked first, all 10)
            MRR       1.000
ANSWERING   pass rate 100%   (16/16 scored cases)
            groundedness problems raised: 0
```

Of the six refusals, the gate caught 2 and the prompt caught 4 - which
confirms the two defences cover different ground rather than overlapping.

**The concrete payoff: a properly chosen refusal threshold.** `MIN_SCORE` was
0.45, picked by eyeballing one example. The harness sweeps every candidate
value and shows the real spread:

```
answerable questions   lowest score  0.647
off-topic questions    highest score 0.417
any threshold from 0.425 to 0.625 separates them cleanly
```

The old 0.45 sat just **0.033** above the highest off-topic score - hard
against the wrong edge. It is now **0.525**, the midpoint, with about 0.11 of
room on either side. That is the difference between a guess and a measurement.

**An honest correction to our own assumptions.** The project notes claim
numeric questions cannot work, because flattening a table detaches the numbers
from their column headers. The two hazard cases came back *correct* - total
net sales $416,161 million, and gross margin 50.1% for the right one of four
columns. Checking the source shows why: the header row is not actually lost,
it just ends up on the same line:

```
2025 Change 2024 Change 2023 ... Total net sales $ 416,161 6 % $ 391,035 ...
```

The model read the alignment correctly. **This does not mean numbers are
solved** - two right answers is not a reliability measurement, and when this
does break it will produce a confident wrong figure with a real-looking
citation. What changed is that it is now a *measurable* question instead of an
assumption.

### The hard test questions, and what they found

A test set that nothing fails cannot catch a regression - so the set was
expanded from 18 to 29 cases, aimed squarely at the known weak spots:

- **exact names and defined terms** ("Epic Games", "Article 5(4)") - meaning-
  based search has no notion of matching a literal string
- **precise figures with verified ground truth** (166,000 employees, $8.0
  billion of commercial paper)
- **one specific column of a four-column table** - the right answer is 46.8%,
  and the other three numbers in that same table are recorded as *forbidden*,
  so picking the wrong column now counts as a failure rather than a pass
- **a false premise** ("the company's acquisition of Netflix")
- **a question needing arithmetic** the filing never performs
- **a gap we created ourselves** - the filing does say defaults upon senior
  securities are "None", but we skip boilerplate sections, so the system
  cannot answer it

The set caught a failure. And chasing that failure turned up something much
more important.

### The most important finding in the project

One hard case failed the run. Re-running the identical question by hand a
minute later worked perfectly. So it was run eight times:

```
same question, same index, same prompt, temperature = 0

  run 1: answered      run 5: answered
  run 2: REFUSED       run 6: REFUSED
  run 3: REFUSED       run 7: REFUSED
  run 4: answered      run 8: answered

result: 4 answers, 4 refusals
```

A coin flip. The retrieval half is provably identical every time - same
chunks, same scores - so all the variation comes from the language model.

**Temperature was set to 0 precisely to prevent this.** Setting it to 0 means
"always pick the most likely next word, never roll dice". That removes the
*deliberate* randomness. It does not remove randomness inside the provider's
own machinery - this model is served in batches across many machines, and
that alone changes the result. Supplying an explicit random seed did not fix
it either.

**Why this matters more than the failing test.** Every score reported before
this was a single sample per question. "100% pass rate" and "96% pass rate"
were two draws from the same noisy process. The difference between them meant
nothing, and neither number meant what it looked like it meant.

**The fix** is to stop pretending and start measuring. `evaluate.py` now runs
every question several times and reports three things:

| Reported | Meaning |
|---|---|
| **pass rate** | questions that behaved correctly on *every* attempt |
| **trial pass rate** | individual attempts that behaved correctly |
| **stability** | how often the same question gave the same outcome |

A question that sometimes passes is now labelled **UNSTABLE** - which is a
more useful diagnosis than either "pass" or "fail", because it points at
something a single run would have hidden.

**The general lesson.** A benchmark that runs each case once measures the coin
flip, not the system. Any improvement smaller than the noise is imaginary -
and until you have measured the noise, you have no idea how big that is.

---

## The bugs we hit, and why they matter

None of these crashed. All of them produced confident, wrong-looking-fine
output. That's the recurring lesson of this project: **the dangerous failures
are the quiet ones.** Full details are in `FAILURES.md`.

1. **Cross-references broke section labelling.** Filings constantly say
   things like *"as discussed in Part II, Item 7 of this Form 10-K."* Our
   code mistook those mentions for real headings, so from that point on it
   thought it was in Part II — and mislabelled every section after it.

2. **A regex rule that could never match.** We tried to detect empty
   sections (ones that just say `None.`). The pattern was written in a way
   that made it literally impossible to match. It never fired, and it never
   complained.

3. **A citation checker that cried wolf.** The model writes its citations
   using unusual bracket characters - `【2】` rather than `[2]`. Our checker
   only recognised the ordinary kind, so it reported "no citations" on an
   answer that was properly cited. A checker that raises false alarms is
   worse than no checker, because you learn to ignore it.

4. **A duplicate that turned out not to be a bug.** Our check complained
   that one chunk appeared twice in the same filing. Looking at the actual
   document showed Apple genuinely repeats its competition paragraph
   word-for-word in Item 1 and Item 1A. The check was aimed wrong, not the
   code. It now only complains about duplicates inside a *single* section,
   which really would be our fault.

5. **A 10-Q writes its headings differently from a 10-K.** `PART I -
   FINANCIAL INFORMATION Item 1.` versus `PART II Item 5.` Our pattern only
   handled the second, so in the 10-Q one section swallowed 60% of the
   entire document.

Each fix came with a new automatic check, so none of them can come back
unnoticed.

---

## The one thing we already know won't work

Filings contain tables. Turning a web page into plain text flattens them:

```
September 2020  September 2021  September 2022 ... $100  $132  $136
```

The column headers get detached from the numbers. `$136` no longer belongs
to any year. **So this system will not be reliable for numeric questions**,
and we are not going to pretend otherwise. Number questions need a separate
path using a different data source, which is a later step on the roadmap.

---

## How to run what exists

Open PowerShell in `D:\rag` and turn on the project's private Python
environment first — you should see `(.venv)` appear at the start of your
prompt:

```bash
.\.venv\Scripts\Activate.ps1
```

Then:

```bash
python ingest.py AAPL 10-K
```

```bash
python sections.py AAPL 10-K
```

```bash
python sections.py AAPL 10-Q
```

```bash
python build_index.py AAPL
```

The first time you run that last one it downloads the embedding model
(about 130 MB). After that it works offline.

Then you can actually search:

```bash
python search.py "What risks does Apple face from manufacturing in China?"
```

```bash
python search.py --validate
```

That second command runs six self-checks, including asking a deliberately
off-topic question and confirming it scores low enough to be refused.

And finally, ask a real question:

```bash
python answer.py "What risks does Apple face from manufacturing outside the US?"
```

```bash
python answer.py --validate
```

The `--validate` here runs seven checks and **needs no API key** - the gate,
the prompt and the answer-checking are all testable offline.

```bash
python answer.py --test-prompt
```

That one *does* need the key. It checks the thing offline tests cannot: that
the model refuses to answer from its own knowledge.

And to measure the whole system:

```bash
python evaluate.py
```

Free and instant - retrieval scores plus the refusal-threshold sweep, no API
calls at all.

```bash
python evaluate.py --full
```

Also runs every question through the language model - three times each,
because a single run measures noise rather than quality. That is about 80 of
your 1000 daily free requests. Use `--repeat 1` for a quick, unreliable look.

Each prints what it found and then a line saying `validate: OK` or a list of
problems. **`validate: OK` is the thing to look for.**

---

## Files in this folder

| File | What it is |
|---|---|
| `ingest.py` | Stage 1. Download and clean. ✅ |
| `sections.py` | Stage 2. Split into official sections. ✅ |
| `build_index.py` | Stage 3. Chunk, embed, save. [DONE] |
| `index.pkl` | The 240 chunks and their numbers. Rebuilt by running stage 3. |
| `search.py` | Stage 4. Find the relevant chunks. [DONE] |
| `answer.py` | Stage 5. Generate a grounded answer, or refuse. [DONE] |
| `evaluate.py` | Stage 8. Measure how well the whole thing works. [DONE] |
| `eval_set.json` | The 18 test questions with known-correct behaviour. |
| `cache/` | Downloaded filings. Filings never change once filed, so these are kept forever. |
| `logs/queries.jsonl` | One line per question asked, with full provenance. |
| `.env` | Secret settings — your name/email for EDGAR, and the free Groq key. Never shared. |
| `FAILURES.md` | The bug log. |
| `NOTES.md` | This file. |

---

## Next up

**Stage 3, `build_index.py`.** Three jobs:

- **Chunk** — cut each section into pieces of a few paragraphs. Too big and
  the meaning gets blurry; too small and sentences lose their context.
- **Embed** — turn each chunk into those 384 numbers. This runs on your own
  computer, free, no internet needed after the first download.
- **Save** — write it all to one file, `index.pkl`, so we don't redo this
  every time.
