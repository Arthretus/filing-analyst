"""
Stage 2: one long string -> {(part, item): section}

A filing has a legally-mandated structure. Recovering it gives us
(a) metadata to filter searches by and (b) something to cite.

Three rules, each one a bug that once passed silently:

  1. The table of contents names every Item, so every heading matches at
     least twice. Keep the LAST occurrence.
  2. A 10-Q has Part I Item 1 (Financial Statements) AND Part II Item 1
     (Legal Proceedings). Key on (part, item) or one silently overwrites
     the other.
  3. Headings sit mid-line after page footers:
       "Apple Inc. | Q3 2026 Form 10-Q | 12 Item 2. Management's..."
     A ^-anchored regex never sees them. Drop the anchor, and require a
     "." or ":" after the number to keep precision.
"""

import re

# Canonical titles. Note Risk Factors: Part I Item 1A in a 10-K, but
# Part II Item 1A in a 10-Q. Item numbering is form-specific.
ITEM_TITLES = {
    "10-K": {
        ("I", "1"): "Business",
        ("I", "1A"): "Risk Factors",
        ("I", "1B"): "Unresolved Staff Comments",
        ("I", "1C"): "Cybersecurity",
        ("I", "2"): "Properties",
        ("I", "3"): "Legal Proceedings",
        ("I", "4"): "Mine Safety Disclosures",
        ("II", "5"): "Market for Registrant's Common Equity",
        ("II", "6"): "Reserved",
        ("II", "7"): "Management's Discussion and Analysis",
        ("II", "7A"): "Quantitative and Qualitative Disclosures About Market Risk",
        ("II", "8"): "Financial Statements and Supplementary Data",
        ("II", "9"): "Changes in and Disagreements with Accountants",
        ("II", "9A"): "Controls and Procedures",
        ("II", "9B"): "Other Information",
        ("II", "9C"): "Disclosure Regarding Foreign Jurisdictions",
        ("III", "10"): "Directors, Executive Officers and Corporate Governance",
        ("III", "11"): "Executive Compensation",
        ("III", "12"): "Security Ownership of Certain Beneficial Owners",
        ("III", "13"): "Certain Relationships and Related Transactions",
        ("III", "14"): "Principal Accountant Fees and Services",
        ("IV", "15"): "Exhibits and Financial Statement Schedules",
        ("IV", "16"): "Form 10-K Summary",
    },
    "10-Q": {
        ("I", "1"): "Financial Statements",
        ("I", "2"): "Management's Discussion and Analysis",
        ("I", "3"): "Quantitative and Qualitative Disclosures About Market Risk",
        ("I", "4"): "Controls and Procedures",
        ("II", "1"): "Legal Proceedings",
        ("II", "1A"): "Risk Factors",
        ("II", "2"): "Unregistered Sales of Equity Securities",
        ("II", "3"): "Defaults Upon Senior Securities",
        ("II", "4"): "Mine Safety Disclosures",
        ("II", "5"): "Other Information",
        ("II", "6"): "Exhibits",
    },
}

# Sections we expect to exist and to carry real prose. Used by validate().
CORE_SECTIONS = {
    "10-K": [("I", "1"), ("I", "1A"), ("II", "7")],
    "10-Q": [("I", "2"), ("II", "1A")],
}

# Longest alternative first, or "IV" matches as "I" then leaves a stray "V".
#
# The (?=ITEM\b) lookahead is load-bearing. Filing prose is full of
# cross-references -- "as discussed in Part II, Item 7 of this Form 10-K" --
# and one of those sitting inside Part I's Risk Factors flips the part tracker
# to II for the rest of the document, silently relabelling every later
# section. A real heading reads "PART II Item 5."; a cross-reference has a
# comma ("Part II, Item 7") or a preposition ("Part III of this report").
# Requiring "Item" to follow immediately keeps only the real headings.
#
# The optional "- TITLE" group is also load-bearing. A 10-K writes
# "PART II Item 5.", but a 10-Q writes "PART I - FINANCIAL INFORMATION
# Item 1." Without allowing that title, no body heading in a 10-Q matches,
# only the table-of-contents ones -- and every real Part I section then
# inherits Part II and overwrites it.
PART_RE = re.compile(
    r"\bPART\s+(IV|III|II|I)\b\s*"
    r"(?:[-:]\s*[A-Z][A-Za-z ]{0,40}\s*)?"   # optional "- FINANCIAL INFORMATION"
    r"(?=ITEM\b)",                            # but "Item" must still follow
    re.I,
)

# No ^ anchor (headings are mid-line). The [.:] is what buys precision --
# it rejects prose cross-references like "as described in Item 1A of this
# report". Trailing (?=\s) stops "Item 1." matching inside "Item 1.2".
ITEM_RE = re.compile(r"\bITEM\s+(\d{1,2}[A-C]?)\s*[.:]", re.I)


# Many sections are legitimately empty. "Item 1B. Unresolved Staff Comments
# None." IS the whole section. These are not extraction failures, but they
# are worthless to index, so we mark them rather than warn about them.
# No trailing \b: a word boundary needs a word character beside it, and these
# alternatives end in "." or "]". "Comments None." at end of string never
# matched until that \b came off.
# \b is anchored per-alternative, not around the group. A word boundary needs
# a word character beside it, so a trailing \b after "none." never matches
# (the "." ends the string) and a leading \b before "[reserved]" never matches
# (space and "[" are both non-word). Both failed silently.
BOILERPLATE_RE = re.compile(
    r"(?:\bnone\.|\bnot applicable\.|\[reserved\]|"
    r"\bincorporated (?:herein )?by reference|\bomitted)",
    re.I,
)


# A marker anywhere is not enough. Apple's Item 9B is 569 chars of real news
# about an accounting-officer transition and ends "Insider Trading
# Arrangements None." -- marker at char 564. Referral sections put theirs up
# front (chars 174-364 for the Part III items). So require the marker EARLY.
# Heuristic, eyeballed on one filing; revisit when it misfires.
BOILERPLATE_HEAD = 400


def _is_boilerplate(body: str) -> bool:
    """
    True if the section's own substance is "there is nothing here".

    The marker must appear near the top -- a section that says something
    real and happens to end with "None." is not boilerplate.
    """
    if len(body) >= 1_200:
        return False
    m = BOILERPLATE_RE.search(body)
    return m is not None and m.start() < BOILERPLATE_HEAD


def _title_matches(title: str, head: str) -> bool:
    """
    Loose title check. Exact matching is too brittle: Apple writes
    "Exhibit and Financial Statement Schedules" where the canonical title
    is "Exhibits ...". Require most of the title's words to be present.
    """
    words = [w for w in re.findall(r"[a-z]+", title.lower()) if len(w) > 3]
    if not words:
        return True
    head = head.lower()
    hits = sum(1 for w in words if w[:6] in head)
    return hits / len(words) >= 0.6


def _find_headings(text: str) -> list[tuple[int, str, str]]:
    """
    Every (position, part, item) candidate in document order.

    An Item belongs to the most recent PART heading before it.
    """
    parts = [(m.start(), m.group(1).upper()) for m in PART_RE.finditer(text)]

    out = []
    for m in ITEM_RE.finditer(text):
        pos = m.start()
        # Most recent preceding Part heading.
        part = "I"
        for p_pos, p_name in parts:
            if p_pos < pos:
                part = p_name
            else:
                break
        out.append((pos, part, m.group(1).upper()))
    return out


def split_sections(text: str, form: str) -> dict:
    """
    Return {(part, item): {part, item, title, text, start, end}}.

    Body text for a section runs from its heading to the next kept heading.
    """
    titles = ITEM_TITLES.get(form, {})
    candidates = _find_headings(text)

    # Rule 1 + 2: keep the LAST position seen for each (part, item) key.
    # Later writes win, so table-of-contents entries are naturally discarded.
    last_pos: dict[tuple[str, str], int] = {}
    for pos, part, item in candidates:
        last_pos[(part, item)] = pos

    if not last_pos:
        return {}

    # Section boundaries are the kept headings, in document order.
    ordered = sorted(last_pos.items(), key=lambda kv: kv[1])
    boundaries = [pos for _, pos in ordered] + [len(text)]

    sections = {}
    for i, (key, start) in enumerate(ordered):
        end = boundaries[i + 1]
        part, item = key
        body = text[start:end].strip()
        sections[key] = {
            "part": part,
            "item": item,
            "title": titles.get(key, "Unknown"),
            "label": f"Part {part} Item {item}: {titles.get(key, 'Unknown')}",
            "text": body,
            "start": start,
            "end": end,
            # Nothing to retrieve from these; build_index skips them.
            "boilerplate": _is_boilerplate(body),
        }
    return sections


def validate(sections: dict, form: str) -> list[str]:
    """Return a list of problems. Empty list == looks sane."""
    problems = []

    if not sections:
        return ["no sections found at all"]

    # Sections we cannot do without.
    for key in CORE_SECTIONS.get(form, []):
        if key not in sections:
            problems.append(f"missing core section Part {key[0]} Item {key[1]}")

    for key, sec in sorted(sections.items(), key=lambda kv: kv[1]["start"]):
        label = f"Part {key[0]} Item {key[1]}"

        # A short section is only a problem if it is short for no stated
        # reason. "None." / "Not applicable." / "incorporated by reference"
        # are real, complete sections.
        if len(sec["text"]) < 200 and not sec["boilerplate"]:
            problems.append(f"{label} is only {len(sec['text'])} chars, no boilerplate marker")

        # The canonical title should appear near the heading. If it does not,
        # we probably latched onto a cross-reference, not the real heading.
        if sec["title"] != "Unknown" and not _title_matches(sec["title"], sec["text"][:300]):
            problems.append(f"{label}: title {sec['title']!r} not near heading")

        if key not in ITEM_TITLES.get(form, {}):
            problems.append(f"{label} is not a known {form} section")

    # Sections should tile the document without huge gaps.
    covered = sum(len(s["text"]) for s in sections.values())
    if covered < 50_000:
        problems.append(f"sections cover only {covered:,} chars total")

    # No single section should dominate. When a heading is missed, the section
    # before it swallows everything up to the next heading that DID match --
    # which is how a 10-Q's Item 4 (Controls and Procedures, normally ~1.5k)
    # once came out at 50k chars, 60% of the filing. The largest legitimate
    # sections are Risk Factors and Financial Statements, both around a third.
    for key, sec in sections.items():
        share = len(sec["text"]) / covered
        if share > 0.40:
            problems.append(
                f"Part {key[0]} Item {key[1]} is {share:.0%} of the filing "
                f"-- a heading after it was probably missed"
            )

    return problems


if __name__ == "__main__":
    import sys

    import ingest

    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    form = sys.argv[2] if len(sys.argv) > 2 else "10-K"

    filing = ingest.load_filing(ticker, form)
    secs = split_sections(filing["text"], form)

    print(f"{filing['company']}  {form}  period {filing['period']}")
    print(f"document: {len(filing['text']):,} chars")
    print(f"sections: {len(secs)}\n")

    print(f"{'section':<16} {'chars':>8}  {'':<4} title")
    print("-" * 78)
    for key, s in sorted(secs.items(), key=lambda kv: kv[1]["start"]):
        flag = "SKIP" if s["boilerplate"] else ""
        name = f"Part {key[0]} Item {key[1]}"
        print(f"{name:<16} {len(s['text']):>8,}  {flag:<4} {s['title'][:40]}")

    problems = validate(secs, form)
    print(f"\nvalidate: {'OK' if not problems else str(len(problems)) + ' PROBLEMS'}")
    for p in problems:
        print(f"  - {p}")
