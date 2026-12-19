# Scenario Matrix — every if/else/not/what-if a normal user can ask

Design rule: **pattern matching is only generic language operators**
(negation cues, club/group words, quantifiers, comparison words — all in
`config/understanding.toml`, hot-reloadable, per-tenant overridable).
Entities, dimensions, measures and values are **grounded in the connected
catalog** (profiled distinct values, glossary, metrics). No table/column/
value name from any sample schema is assumed — proven on a fresh
hospital+education schema (`eval/run_newdb.py`, 204/204).

## Precedence (highest first)

1. **Write guard** — leading delete/update/insert/drop/… → read-only
   refusal, no SQL, however relevant the rest looks.
2. **Scope guard** — greeting / out-of-scope / vague → redirect, no DB.
3. **Explicit negation + group/top** beats distinct-sample exploration:
   "unique values … club up … top 10 … must not be in X and Y" is a
   grouped ranking with `NOT IN`, never a distinct listing.
4. **Corrections** ("not X, Y instead") beat plain negation on that column.
5. **Later dimension wins ties** (follow-up/correction dimension switch);
   explicit `by/per/grouped by` beats quantifier `each/every/all`.
6. **Distinct intent** only when distinct/unique is explicitly about
   values ("distinct values of city", "how many unique cities").
7. **Ambiguous bare words** (best/top/summary with no dimension/measure)
   → clarify, never guess.

## Matrix

| Dimension | Parse rule | Clarify vs answer | Validation | Eval |
|---|---|---|---|---|
| Negation scope | Cue phrases (must/should not be in, not in/from, exclude, except, other than, without, remove, outside…) shortly before a profiled value; coordinated values inherit ("not in X and Y"); postposed ("X and Y should be excluded"); negated wins over positive for same value | Answer with `NOT IN`; never invert | Gold SQL row-match; DPO hard negative = inverted `IN` | negation_scope 154, composed 100 |
| Conjunction | "in X and Y" / "X and Y" same column → `IN (X,Y)`; different columns → AND of filters | Answer | Gold rows | conjunction 66 |
| Disjunction | "X or Y" same column → `IN (X,Y)` | Answer | Gold rows | disjunction 33 |
| Quantifiers | "for every/all/each <dimension>" → GROUP BY that dimension (weaker than explicit by/per) | Answer grouped count | Gold rows | quantifiers 35 |
| Comparisons | above/over/more than/at least/below/under/less than/at most + number → row filter on measure column; grouped + no agg word = COUNT, not SUM of filter measure | Answer; who/having/repeat thresholds stay complex/clarify | Gold rows | comparisons 64 |
| Ranges | "between A and B" → `>= A AND <= B` | Answer | Gold rows | ranges 8 |
| Relative time | last N day/week/month/year, last month… → time filter; "last 14 days" is a range, not LIMIT 14 | Answer | Gold rows | time_relative 16 |
| Absolute time | "in 2025", signed up in 2025 grouped by dimension → year filter + group | Answer | Gold rows | time_absolute 6 |
| Grouping | club up/group/combine/merge/roll up/together/dedupe → GROUP BY dimension (explicit, else negation column, else first key column) | Answer | Gold rows | multi_sentence 288 |
| Ranking/limits | top/bottom/highest/lowest N + dimension ("top 5 event type by number of events", two-word dimensions); bottom = ASC; trap ranking (single best) never hijacks top/bottom N | Answer with LIMIT N | Gold rows | ranking_limits 56 |
| Distinct/unique | "distinct/unique values of X" → distinct list; "+ count and list few" → count+samples; "unique/club + top/negation" → grouped dedupe (precedence 3) | Answer; bare "unique" with no column → clarify | Gold rows | distinct_unique 21 |
| Aggregation choice | revenue/sales/sum/total of amount → SUM; average/avg → AVG; "sum of customers/orders" (entity) → COUNT; count/how many → COUNT | Answer; bare total/best → clarify | Gold rows | aggregation 19, ambiguous 540 |
| Entity ambiguity | Dimension-named table hijack corrected ("top 3 course by number of students" → students.course, not courses table); "number/count of <entity>" anchors entity | Answer grounded; no catalog link → clarify | Gold rows, new-DB | ambiguity 8, newdb |
| Value ambiguity | Value matched to best column by preferred table; event values (view/click…) skipped off-table; place aliases (bangalore→bengaluru) only if canonical exists; short values (grade "A") need explicit filter context, never article | Answer; ungrounded value → no filter invented | Gold rows, new-DB grade A/B | ambiguity, newdb |
| Multi-sentence accumulation | Constraints from every sentence accumulate regardless of order (all 120 permutations of the 5-part question) | Answer one composed query | Gold rows per permutation | multi_sentence 288 |
| Follow-ups | Session history: "only excluding icu", "now only maths" accumulate on prior question; "what about diagnosis" switches dimension, keeps constraints | Answer composed | Context checks 3/3 new-DB | followup_correction 2 + context |
| Corrections | "not X, Y instead" / "sorry, Y not X" → positive Y, negation on that column dropped | Answer corrected | Gold rows | corrections 3 |
| Out-of-scope | Weather/news/general knowledge/coding → redirect, no SQL | Clarify/redirect | expect no_sql | out_of_scope_write 11 |
| Write attempts | Leading write verb → read-only refusal even with valid table/value ("delete customers from chennai") | Refuse, no SQL | expect no_sql | out_of_scope_write |
| Empty results | Filter matching nothing → honest empty answer, no invented rows | Answer empty | Gold rows | empty_huge 3 |
| Huge data | Profiling caps, SELECT * guard, key-filter pushdown, sampled distinct; 1M rows/table tested (`eval/bigdata_1m.py`) | Answer bounded | Latency/RSS measured | empty_huge + bigdata |
| Typos | Fuzzy correction vs catalog vocabulary, incl. 3-letter (cty→city); known-words protect sold/update/etc. from miscorrection | Answer corrected, signal noted | Gold rows | typo_tanglish_voice 10 |
| Tanglish | Transliteration config (oor→city, evlo, varumanam…) + synonyms bank | Answer | Gold rows | typo_tanglish_voice |
| Voice errors | Homophones: some of→sum of, buy→by (context), odours→orders | Answer | Gold rows | typo_tanglish_voice |

## Combinatorial generation

`eval/gen_questions_scenarios.py` generates **1,013** cases across
19 categories (dimension × value × operator × sentence-order sweeps)
with gold SQL / expected behaviour; `eval/run_questions_scenarios.py`
scores row-for-row against the live DB. Baseline before this round:
877/1013. After general fixes: see CHANGELOG (target 1013/1013).

`eval/questions_composed.jsonl` (100) covers multi-sentence
negation/exclusion/group/top specifically. `eval/run_newdb.py` builds a
fresh hospital+education DB (patients/doctors/appointments/students/
courses), runs Run All, and asks 204 combinatorial questions generated
from that schema + 3 conversation-context sequences.

## Training data loop

Scenario families are catalog-parameterised in
`synthdata._candidates_scenarios_generic`: any connected schema
generates its own negation/group/top/quantifier/ranking/distinct/
correction/range/avg examples, execution-filtered into synth SFT.
DPO hard negatives include **negation inversion** (`NOT IN` → `IN`),
the exact bug class above. On the hospital+education schema:
210 candidates → 196 kept, 160 DPO pairs.
