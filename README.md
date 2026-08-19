# Filing Analyst

A retrieval-augmented generation (RAG) system that answers questions about SEC
filings with citations — and **abstains when the filings don't support an
answer**.

Built from scratch without RAG frameworks. Every layer is hand-written:
EDGAR ingestion, HTML extraction, section splitting, chunking, embedding,
vector search, prompt assembly, groundedness checking, and an evaluation
harness.

Modelled on financial-services requirements, where a confidently wrong figure
is worse than no answer. Reliability, evaluation and provenance are treated as
first-class concerns rather than afterthoughts.

---

## What it does

```
$ python answer.py "What risks arise from manufacturing outside the U.S.?"

The Company's reliance on manufacturing and logistics partners located outside
the United States creates several risks: [1][3] ...

top score 0.7648   MIN_SCORE 0.525   llm_called True

sources:
  [1] 0.765  10-K 2025-09-27  Part I Item 1A: Risk Factors #4
       0000320193-25-000079
  [2] 0.744  10-Q 2026-06-27  Part II Item 1A: Risk Factors #7
       0000320193-26-000020
```

And when the filings don't cover it:

```
$ python answer.py "Who founded Apple, and in what year?"

ABSTAINED (model declined)
```

```
$ python answer.py "What is the best recipe for sourdough bread?"

ABSTAINED (top score 0.417 < MIN_SCORE 0.525)
  no LLM call was made
```

---

## Architecture

```
ticker
  -> ingest.py       EDGAR fetch, cache, HTML -> clean text, validate
  -> sections.py     split into Part/Item sections, validate
  -> build_index.py  chunk + heading prefix + embed -> index.pkl
  -> search.py       metadata filter -> vector search -> near-duplicate suppression
  -> answer.py       gated generation with citations + abstention + logging
  -> evaluate.py     golden set, retrieval + answer metrics, threshold calibration
```

| Layer | Choice | Notes |
|---|---|---|
| LLM | Groq, `openai/gpt-oss-120b` | free tier, 30 req/min |
| Embeddings | `BAAI/bge-small-en-v1.5` | local, CPU, 384-dim |
| Vector store | numpy array in a pickle | one matrix multiply per query |
| Source data | SEC EDGAR | free, no key, User-Agent required |

No paid APIs anywhere.

---

## Four defences against a confident wrong answer

Each one leaks on its own, so they stack:

1. **A score gate.** If the best retrieved chunk scores below `MIN_SCORE`,
   refuse *before* the network call. Given thin evidence a model still
   produces something plausible; the cheapest way to avoid that is not to ask.
2. **A prompt that forbids outside knowledge.** The model knows these
   companies from training. That knowledge is explicitly ruled out.
3. **A named refusal.** `INSUFFICIENT CONTEXT` — "don't answer if unsure"
   loses to a model's pull toward helpfulness, so refusing is given its own
   concrete, easy action.
4. **Post-hoc checks.** Every `[n]` must point at a real excerpt; every figure
   in the answer must appear in the retrieved text. Deliberately noisy.

Every query — including refusals — is logged to `logs/queries.jsonl` with the
accession number and chunk index of each source, so any answer can be
reconstructed from the original filing months later.

---

## Measured results

On a 29-case golden set (`eval_set.json`) over three Apple filings — one 10-K
and two 10-Qs, 240 chunks:

**Retrieval**

| Metric | Result |
|---|---|
| recall@1 | 100% (16/16 answerable cases) |
| MRR | 1.000 |

**Answering** — 25/26 scored cases behaved correctly on a single-trial run.

**Read those numbers with the caveat below.** They are not as solid as they
look, and the reason is the most interesting finding in the project.

### The system is not reproducible, and that was measured

`temperature=0` was set specifically to make evaluation meaningful. It isn't
sufficient. Eight identical calls — same question, same index, same prompt:

```
retrieval is fixed: top score 0.7543, chunk ids [159, 211, 94, 213, 95]

  run 1: answered      run 5: answered
  run 2: REFUSED       run 6: REFUSED
  run 3: REFUSED       run 7: REFUSED
  run 4: answered      run 8: answered

outcomes: 4 answers, 4 refusals
```

Retrieval is provably identical across all eight, so the variance is entirely
provider-side. An explicit `seed` didn't help — `gpt-oss-120b` is a
mixture-of-experts model served in batches.

**Consequence:** a benchmark that runs each case once measures the coin flip,
not the system. Any "improvement" smaller than the noise floor is imaginary.
`evaluate.py --repeat N` therefore runs every case N times and reports three
numbers — strict pass rate, per-trial pass rate, and **stability** — labelling
inconsistent cases `UNSTABLE`, which is a more actionable diagnosis than
either pass or fail.

### The refusal threshold is calibrated, not guessed

`MIN_SCORE` started as an eyeballed 0.45. The sweep in `evaluate.py` shows the
real distribution:

```
answerable questions   lowest score   0.604
off-topic questions    highest score  0.417
safe range             0.425 - 0.600
```

0.45 sat just 0.033 above the highest off-topic score — hard against the wrong
edge. It is now **0.525**, the midpoint. Still only ~12 labelled cases drive
that, so it is a better-founded number, not a settled one.

---

## Hard-won knowledge

Every item below cost real debugging time, and every one was a **silent
failure** — exit code 0, plausible-looking wrong output. `FAILURES.md` has the
full log with symptom, cause, fix and the check added.

**EDGAR.** CIK is zero-padded to 10 digits for `data.sec.gov/submissions/` but
unpadded for `sec.gov/Archives/`. The filing list JSON is column-oriented
(parallel arrays), not row-oriented. Never guess a document filename — use
`primaryDocument`.

**HTML extraction.** Modern filings are Inline XBRL: readable HTML plus a
hidden machine-readable layer. `decompose()` removes a tag *and its children*
(right for the hidden block); `unwrap()` removes the tag but *keeps* them
(right for `ix:` tags, which wrap real figures). Getting these backwards
destroys financial data without raising anything.

**Section splitting.** Filing prose is full of cross-references — *"as
discussed in Part II, Item 7 of this Form 10-K"* — and one of those inside
Part I silently relabels every later section. A 10-K writes `PART II Item 5.`
but a 10-Q writes `PART I - FINANCIAL INFORMATION Item 1.`; handling only the
first made one 10-Q section swallow 60% of the filing.

**Retrieval.** Cosine scores do not transfer between embedding models, so the
model name is stored inside the index and `search.py` refuses a mismatch.
Chunk quality dominates model quality: every chunk is prefixed with
`company | form | period | Part X Item Y: title` before embedding. Filings copy
text forward between quarters, so near-duplicates are suppressed above 0.97 —
without it one question returns the same paragraph three times.

**Generation.** Abstention needs to be an explicit named option or the model
fills gaps. And a groundedness checker that raises false alarms is worse than
none: the model emits citations as `【2】`, not `[2]`, and an ASCII-only regex
reported "no citations" on correctly cited answers.

---

## Getting started

```bash
python -m venv .venv
```

```bash
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in. EDGAR needs a real name and
email in the User-Agent or it returns 403; the Groq key is free from
`console.groq.com/keys`.

Then, in order:

```bash
python ingest.py AAPL 10-K
```

```bash
python sections.py AAPL 10-K
```

```bash
python build_index.py AAPL
```

```bash
python search.py "What risks arise from manufacturing outside the U.S.?"
```

```bash
python answer.py "What legal proceedings involve the European Commission?"
```

Every stage prints `validate: OK` or a list of problems. **The validators are
the specification** — when a bug is found by eye, it becomes a check so it can
never pass silently again.

### Evaluation

```bash
python evaluate.py
```

Retrieval metrics plus the threshold sweep. No API calls, instant, free.

```bash
python evaluate.py --full --repeat 3
```

Adds generation, three trials per case (~80 requests of the 1000/day free
tier).

```bash
python answer.py --test-prompt
```

Live probes that the prompt resists the model's own knowledge.

---

## Known limitations

1. **Numeric questions are not verified at scale.** Item 8 (financial
   statements) is excluded because HTML-to-text flattens tables. Two numeric
   questions were nonetheless answered *correctly* — MD&A table headers
   survive inline, and the model reconstructed the column alignment. Two right
   answers is not a reliability rate. The correct fix remains the XBRL
   `companyfacts` API as a separate structured path.
2. **Retrieval is scored at section level**, not chunk level. Small sections
   make that an easy bar; a chunk-level metric would be more honest.
3. **Incorporation by reference** creates dead ends — Part III items point at
   the proxy statement, which isn't downloaded. Skipping them as boilerplate
   also means the system cannot report a section that genuinely says "None."
4. **No hybrid search.** Pure semantic retrieval has no notion of exact-string
   matching; BM25 alongside embeddings would fix it.
5. **No reranking.** A cross-encoder over the top ~20 candidates would improve
   precision.
6. **Chunking is size-driven**, ignoring sub-headings within Risk Factors.
7. **No table handling anywhere.**
8. **One company, three filings.** Nothing here has been tested across issuers
   with different filing styles.
