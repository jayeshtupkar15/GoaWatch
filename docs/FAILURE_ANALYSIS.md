# Failure analysis (Phase 5)

How GoaWatch goes wrong, with examples, causes and what was done about it. Numbers come from
`python eval/run_eval.py` (2026-11-28) and a visual check of the before/after chips of every
detected spot. Images are Sentinel-2 true-colour chips (10 m pixels): 2023 on the left, 2026 on
the right, with the detected spot outlined in red.

## Summary

| # | Mistake | Layer | How common | Status |
|---|---|---|---|---|
| 1 | Drafts called every spot "new construction" | LLM drafting | 15 of 20 unsupported claims (judge, run 1) | **Fixed**: prompt + guardrail; 98.9% of claims supported after |
| 2 | Tiny spots with nothing visible | Change model | 35 of 105 spots are ≤ 3 pixels; 5 of 19 zone hits show no visible change | Open: documented; size/score filter is the next step |
| 3 | Changes on existing roofs read as new | Change model | about 6 of 19 zone hits are on already built-up ground; 5 of 105 spots got *darker* | Open: drafts no longer claim construction |
| 4 | Sand, rock and surf at the shoreline | Change model + data | 4 of 19 zone hits are next to the beach | Open: needs a monsoon/radar comparison |
| 5 | Plain-language legal questions miss the rule | RAG | 3 of 15 held-out questions | Mitigated: agents search with zone vocabulary (rule category 15/15) |

Visual check of the 19 spots that touch a protected zone (developer's reading of 10 m chips, not
ground truth): **5 look like real new structures**, 7 are ambiguous (mostly changes on already
built-up ground, one on beach sand), 2 got darker, 5 show nothing visible. That is in line with the test-strip spot precision of 0.37.

![Good detections](failures/good_detections.png)
*For contrast: four detections that look like real new structures.*

---

## 1. Drafts over-claimed what the satellite shows (fixed)

**What happened.** The LLM judge (gemini-3.5-flash) checked 188 claims in 15 drafts and marked 20
as unsupported. 15 of the 20 were the same thing: the draft called the spot "potential **new
construction**". The model only detects that the ground looks different. It cannot tell a new
building from a new roof, cleared land or a demolition. Spot #61 actually got *darker* between 2023
and 2026, and its draft still said "new construction". Two more unsupported claims said the site
"is in CRZ-III", but the CRZ category is not confirmed.

![Over-claim example](failures/f1_overclaim_darkening.png)

**Cause.** My own prompt. `draft.md` told the model to start the WhatsApp text with "Potential new
construction for review", and the safe template used the same words. That contradicts the
project's own rule ("potential change for review").

**Fix.**
- The prompt now says "potential change", and the facts tell the drafter what the model can and
  cannot see.
- A code guardrail rejects "new construction / building / structure" and "is in CRZ-III" in model
  text. A reviewer who has looked at the images may still use those words.
- A second bug the deterministic checks caught: two letters had no coordinates. The model had put
  them in a duplicate "Subject:" line, which the clean-up then deleted. Checks now run on the final
  cleaned letter, and a draft without coordinates is sent back.

| | Run 1 (before) | Run 2 (after the wording fix) |
|---|---|---|
| Judge model | gemini-3.5-flash | gemini-3.5-flash |
| Claims supported | 168 / 188 = 89.4% | 87 / 88 = 98.9% (8 drafts; the daily quota ran out) |
| Drafts with no unsupported claim | 0 / 15 | 7 / 8 |
| Deterministic fact checks pass | 14 / 15 | 13 / 15, then 15 / 15 after the coordinates fix |

Run 2's one remaining flag was a general sentence describing GoaWatch. In run 3 the larger judge's
free-tier quota was used up, so flash-lite judged and scored 190 / 190. That is the same model
family as the drafter and is likely lenient, so **98.9% is the number to quote.**

## 2. Tiny spots at the 10 m limit

**What happened.** 35 of the 105 detected spots cover 300 m² or less, which is 3 Sentinel-2 pixels
or fewer. Among the 19 zone hits, 5 show no change you can see (#33, #46, #57, #75, #85); four of
them are 400 m² or smaller.

![Tiny spots](failures/f2_tiny_spots.png)

**Cause.** A 10 m pixel blends a whole house plot. Small differences in sun angle, haze or
co-registration flip 1–3 pixels. The spot "confidence" is the *maximum* pixel probability, which is
optimistic for small spots (see the calibration note in the README).

**Next step.** Use the mean probability over the spot and a 400 m² floor for drafting, keeping
smaller spots as "low evidence". The trade-off: true spots in the test strip average about 2
pixels, so recall would drop further. Better imagery (for example PlanetScope at 3 m) would help
more than tuning.

## 3. Changes on existing roofs read as new construction

**What happened.** In dense Calangute and Candolim, the model flags pixels where an existing roof
got brighter or darker: #6, #19, #23, #43. 5 of the 105 spots (#33, #43, #52, #61, #81) are
*darker* in 2026 inside the outline, so they cannot be a new bright roof.

![Existing roofs](failures/f3_existing_roofs.png)

**Cause.** The training labels (Google Open Buildings Temporal) mark *new buildings*. The network
learned "this surface changed" because in the training strip that usually meant a new building. It
has seen few examples of re-roofing or repainting, which are common in tourist villages.

**Mitigation.** Drafts now describe "a potential change". **Next step:** a cheap brightness/NDBI
direction check per spot, so darkening is reported as "surface got darker (possible roof change or
demolition)". Longer term: add roof-change negatives to the training labels.

## 4. Sand, rock and surf at the shoreline

**What happened.** Next to the beach the model reacts to bare sandy ground (#32), a rocky headland
with surf (#33), and bright pixels on the beach edge (#70, #90). These spots matter most, because
they fall inside the 200 m No Development Zone.

![Coastal surfaces](failures/f4_coastal_surfaces.png)

**Cause.** Sand and wet rock change brightness with the tide, waves and moisture. The composites
also come from January–April, which is beach-shack season: temporary seasonal structures can
appear in one year's composite and not in the other's.

**Next step.** Compare with a monsoon image, when shacks are removed (Sentinel-1 radar sees
through cloud), and add a "possibly seasonal" note for spots within 50 m of the HTL on sand.

## 5. Legal search misses plain-language questions

**What happened.** Held-out recall@5 is 0.80, compared with 1.00 on the dev questions. The three
misses use no legal words:
- 101 "A new concrete villa has come up about 100 metres from the high tide line…" (needs 5.3(ii)(a) / 2.3.x)
- 109 "A hotel near the coast was built without getting any coastal clearance." (needs 7(i))
- 111 "An owner is adding an extra floor to an old authorised house within 200 metres…" (needs 5.3(ii)(a))

**Cause.** The dev questions were written alongside the system and echo the Notification's
wording; citizens don't talk like that.

**Mitigation.** The agents never search with raw complaint text. They search with the zone type
from PostGIS ("No Development Zone of CRZ-III", "CRZ along tidal water bodies"). On the 15 drafted
cases the rule category was right 15/15, with no forbidden No Development Zone citations.
**Next step** for a citizen-facing chat: rewrite the query into legal terms before searching.

---

## Smaller issues

- **Edge of the pilot area:** 8 spots sit where the chip runs past the area boundary (blank band;
  #16, #63, #68, #71, #87, #94, #95, #99). 3 of them are among the 15 lowest-confidence spots.
  Inference should pad the area by one tile. ![AOI edge](failures/f6_aoi_edge.png)
- **Paddy layer = all OpenStreetMap farmland.** Paddy-only spots are honestly refused because Goa's
  land-use law is not in the knowledge base. That is right, but it means inland conversions are not
  covered yet.
- **Free-tier quota:** the larger judge model hit Gemini's free daily limit after about 23 calls.
  The judge now falls back to flash-lite and the report says which model judged.

## Limits of this evaluation

- **Agent outcome accuracy (30/30) is largely by design.** Triage and refusals are deterministic
  rules, so this mostly checks that the code does what it says. The LLM-dependent parts are the
  rule choice (15/15 right category, 100% citation precision) and the drafts.
- **The developer wrote the 30 case labels and did the visual chip review.** A second person should
  confirm them; `eval/hand_check_drafts.csv` is the sheet for the 15 drafts, and the README's "hand
  check" row stays "pending" until it is filled in.
- **The judge is an LLM** (the same vendor as the drafter). It is backed by deterministic checks on
  numbers, coordinates, place, years and caveats that don't depend on any model.
