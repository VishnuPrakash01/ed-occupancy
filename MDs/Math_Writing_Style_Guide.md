# Mathematical Writing Style Guide (Thesis Reference)

Consolidated from six classic references: Bertsekas ("Ten Simple Rules for Mathematical Writing"), Halmos ("How to Write Mathematics"), Knuth et al. ("Mathematical Writing" / Stanford CS209 notes), Lee ("A Guide to Writing Mathematics"), Shorser ("Style Guide for Writing Mathematical Proofs"), and the Wikipedia Manual of Style for Mathematics.

Purpose: apply these rules whenever mathematical notation, definitions, equations, or proofs are added to the thesis — especially the pending math retrofit of Chapter 3 (backfill/decay formulas in 3.2, the sweep-line recurrence in 3.3, and the error-metric/objective formulas in 3.4).

---

## 1. Organize before writing

- Decide the segment structure before drafting. A segment is a self-contained unit (half a page to a few pages) that can be read start-to-end without forward references (Bertsekas, Rule 1).
- Write segments in the order the reader will meet them — definitions and their first use should stay close together; don't define something in 3.2 and use it for the first time three pages later (Bertsekas, Rule 2; Knuth, tip from Jeff Ullman: "keep definitions and uses close together").
- Every segment should open with a one-line roadmap ("tell them what you'll tell them") and close with a short recap tying it back to the chapter's purpose (Bertsekas, Rule 7).
- For a full chapter: state the problem/motivation first, give the formal definition second, give the theorem/method third, and put worked examples fourth (Lee).
- It is normal to rewrite earlier sections after later ones are drafted ("spiral writing") — expect Chapter 3.2 to need a revision pass after 3.3 and 3.4 are written (Halmos, §7–8).

## 2. Notation

- Fix all notation before writing the section: make a small table of every symbol, what it denotes, and its type (scalar, vector, set, function) (Halmos, §6).
- Never reuse a symbol for two different things in the same chapter; never use two different symbols for the same thing without a stated reason (Knuth, Rule 14).
- Prefer mnemonic, suggestive symbols over arbitrary ones (e.g. `T` for a threshold, `t` for time) and keep index letters consistent (`i` for staff records, `j` for hours, etc.) throughout the chapter (Bertsekas, Rule 4; Knuth, Rule 14).
- Don't over-subscript. If a set doesn't need indexing, refer to "an element x of X" rather than naming every element (Knuth, Rule 15).
- State the *type* of every variable when it's introduced — "the set S", not just "S" (Knuth, tactical remark).
- Use words for logical connectives instead of symbols in running prose: write "for all", "there exists", "implies" rather than ∀, ∃, ⇒, except inside a displayed formula (Halmos §16; Knuth Rule 3; Wikipedia).
- Avoid "iff"/"wrt"/"wlog" and similar shorthand in the written thesis; spell them out (Wikipedia).

## 3. Sentences that contain formulas

- Never start a sentence with a symbol. Add a noun in apposition instead: not "*ρ* is defined as...", but "The decay factor *ρ* is defined as..." (Halmos §16; Knuth Rule 2; Wikipedia; Lee).
- An equation is a phrase, not a full sentence, unless it has a subject and a verb (e.g. `=`, `≤`). Treat isolated formulas as nouns and embed them in a proper sentence (Lee; Shorser).
- Punctuate formulas exactly as you would punctuate the equivalent words: a period at the end of a sentence-ending display, a comma if the sentence continues, and no colon unless what precedes is a full clause (Knuth Rule 23; Wikipedia "Punctuation after formulae"; Lee).
- Separate two symbols from different formulas with words, not just punctuation: "Consider `S_q`, where `q < p`" — not "Consider `S_q`, `q < p`" (Knuth Rule 1).
- Avoid the "which"/"that" confusion: use "that" for restrictive clauses (Knuth Rule 22).
- Avoid dangling "this"/"it" with no clear referent — the reader shouldn't have to guess what "this" refers to (Knuth, Ullman's tip).

## 4. Explaining formulas ("where" lists)

- After every displayed equation that introduces new symbols, add a "where" clause identifying each symbol, in prose, not as a bulleted list (unless the definitions are unusually long) (Wikipedia; Halmos; already the convention used in Pratik's thesis and in Chapter 3 draft — keep this consistent).
- State the type and unit of every real-world quantity precisely: not "let `D(t)` be the distance", but "let `D(t)` be the distance in kilometres travelled by time `t` hours" (Lee).
- Motivate a formula before presenting it — say what the formula is for and why it takes this form, rather than dropping it unexplained (Knuth Rule 12; Lee).

## 5. Definitions and theorem-like statements

- A definition or theorem statement should usually be self-contained: a reader should be able to understand it without re-reading the preceding paragraph (Knuth Rule 5; Halmos §11).
- Precede a theorem/definition with a complete sentence or a colon, never a fragment (Knuth Rule 4).
- State a theorem in one sentence if possible; move all "without loss of generality"-type chat out of the statement and into the proof (Halmos §11).
- Use "Let..." to introduce a variable formally: "Let `avg_concurrent` denote the average number of staff on duty concurrently, defined as..." (Lee).
- Explicitly flag modelling assumptions as assumptions, not measurements — consistent with how the current Chapter 3 draft already flags the backfill formula and split rationale as assumptions to revisit (Halmos §10, "honesty is the best policy").

## 6. Displayed formulas and numbering

- Put important formulas on their own line, not buried in a paragraph (Bertsekas Rule 10; Knuth Rule 16).
- Number equations selectively — only the ones you will refer back to — not every display (Halmos §16). Over-numbering distracts; under-numbering makes later cross-reference awkward.
- When referring to an earlier equation, prefer naming it ("the decay-factor formula") over a bare number where possible, and briefly restate the relevant part rather than forcing the reader to flip back (Bertsekas Rule 8).

## 7. Audience and level of explanation

- Pick one target reader (e.g., a second examiner familiar with ML but not ED operations) and hold that level consistently; don't over-explain basic statistics one paragraph and under-explain a domain-specific formula the next (Bertsekas Rule 6; Halmos §4).
- Avoid "clearly", "obviously", "it is easy to see" — if it needs saying, explain why; if it's truly obvious, the phrase adds nothing (Halmos §10; Wikipedia).
- Prefer active, direct prose. Use "we" only in the sense of "the author and the reader together" (e.g., "we can now compute the occupancy at arrival"), never as a formal "I" (Halmos §13; Knuth Rule 6).

## 8. Repetition and consistency

- Do repeat: when a later section (e.g. 3.4 model formulas) parallels an earlier one (e.g. 3.2 backfill formulas), reuse the same wording/structure for the shared parts and flag explicitly what's different ("As in 3.2, ... except that here ...") (Halmos §12).
- Don't repeat a proof or derivation — if two formulas need "the same technique as before", factor out the shared idea instead of restating it (Halmos §12).
- Keep terminology consistent: if the thesis calls something "occupancy at arrival" in 3.3, don't rename it "arrival occupancy" in 3.4 (Halmos §15).

## 9. Examples and visualization

- Use concrete examples liberally; a simple worked example (e.g., one sample hour of the sweep-line computation) conveys more than the abstract formula alone (Bertsekas Rule 9; Knuth "miscellany of tips").
- Figures should have captions that add information, not just repeat the caption of what's already stated in text (Bertsekas Rule 10).
- Label axes, units, and scale on every graph; use consistent notation between the figure and the surrounding prose (Lee; Wikipedia).

## 10. Revision discipline

- After drafting a section with new math, re-read it aloud — sentence fragments and awkward formula-embeddings are easier to catch by ear (Lee; Shorser).
- Apply the "blah test": skim the section replacing every formula with "blah" — if the sentences no longer flow, the prose is too formula-dependent (Knuth Rule 13).
- Expect at least one rewrite pass per chapter once later chapters are drafted (spiral plan) — don't treat Chapter 3 math sections as final until Chapter 4/5 are underway (Halmos §7–8).

---

## Quick checklist (apply to every new math section before it's considered done)

1. Does every new symbol appear in a "where" sentence or a stated notation table?
2. Does any sentence start with a symbol? (Fix by adding a noun in apposition.)
3. Is every displayed formula punctuated as if it were prose?
4. Is the formula's origin/motivation stated before or immediately after it appears?
5. Are units and the precise real-world meaning of each variable stated?
6. Is any "clearly"/"obviously"/vague "this" present? Remove or replace with a reason.
7. Is notation consistent with earlier chapters (same symbol, same meaning, throughout)?
8. Would the section still read sensibly if every formula were replaced with "blah"?
9. Is the assumption vs. measured-fact status of each formula stated explicitly?
10. Are only the formulas that will be referenced later given equation numbers?
