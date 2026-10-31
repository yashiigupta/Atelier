# Spec: FARS sub-scores expose assessability; inapplicable displays are neutral

## Problem

`calculate_fars_score` correctly *excludes* unassessable components from the
total (renormalization), but `FARSSubScores` exposes only numbers, so
consumers cannot distinguish "assessed at 0.0" (real mismatch) from
"not assessable" (no evidence). Display values are also inconsistent:
fabric/pattern show a neutral 0.5 when unassessable, but color shows 0.0
(reads as a mismatch) and fit/price show 1.0 (reads as a perfect match).

Downstream effects today:
- `worker._color_honesty` treats a silent-title product (`color == 0.0`) as a
  colour mismatch when explaining results.
- `worker._select_color_aware` can demote a top result because its colour is
  "off" (`< 0.70`) when it was actually never assessable.

## Behavior

1. `FARSSubScores` gains boolean flags: `color_assessable`,
   `fabric_assessable`, `pattern_assessable`, `fit_assessable`,
   `price_assessable`. Visual and availability are always assessable and get
   no flag. All flags default to `True` so existing constructors
   (e.g. the gender-gate zero return) remain valid.
2. `calculate_fars_score` sets each flag from the same applicability decision
   that already drives renormalization — flag False ⇔ component excluded
   from the total. (The total itself is unchanged by this spec.)
3. Every unassessable component displays `INAPPLICABLE_DISPLAY` (0.5):
   - color: silent title, no pixel evidence, no fired RGB valve → 0.5 (was 0.0)
   - fit: query states no fit/sleeve/neckline/length → 0.5 (was 1.0)
   - price: no target price given → 0.5 (was 1.0)
   - fabric, pattern: unchanged (already 0.5)
   - Known exception (review finding): if the title literally contains the
     query colour but `text_names_a_color` doesn't recognise it (e.g.
     "Silver"), colour keeps its real match score (1.0) while
     `color_assessable=False`. Showing 0.5 there would make
     `_color_honesty` claim a mismatch. Making such literal matches count as
     evidence changes totals, so it belongs in a follow-up spec.
4. An assessed component keeps its real score, including a real 0.0 mismatch;
   a fired RGB colour valve is evidence, so it yields an *assessable* 0.0
   (or 0.3 cap) exactly as today.
5. The gender-gate early return is a real all-zero verdict: all flags True.

## Interface

```python
class FARSSubScores(BaseModel):
    ...existing float fields...
    color_assessable: bool = True
    fabric_assessable: bool = True
    pattern_assessable: bool = True
    fit_assessable: bool = True
    price_assessable: bool = True
```

## Edge cases

- Multi-colour query where only the product *photo* provides evidence:
  `color_assessable=True` (pixels are evidence), matching current
  renormalization behavior.
- Query with no colour at all: colour path still runs against an empty
  string; assessability follows the same text_names_a_color rule as today.
- Serialization: the SSE payload built in `worker.py` (line ~247) picks
  fields explicitly, so the new flags are additive and non-breaking there.

## Non-goals

- No change to the *total* score for any input (renormalization math is
  untouched).
- No change yet to `_color_honesty` / `_select_color_aware` — consuming the
  flags there is slice 2, a separate spec.
- No frontend changes.

## Known test impact (conscious spec changes)

- `test_no_target_price` asserts `price == 1.0` with no target. Under this
  spec that becomes `0.5` + `price_assessable is False`. This is a deliberate
  behavior change, updated as part of this spec — not a test "fixed to pass".
