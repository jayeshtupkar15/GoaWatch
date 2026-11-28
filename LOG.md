# Build log

## 2026-11-14
- Created GitHub repo and Supabase project.
- Scaffolded repo layout, schema.sql, README v0.
- Earth Engine registered (project `goawatch`, noncommercial, Community tier).
- Pilot AOI: 51.1 km² box over Calangute–Candolim–Arpora.
- Dry-season composites 2019–2026: 17–27 scenes/year, 100% clear coverage (Cloud Score+ ≥ 0.6).
- Mean NDBI swings −0.02 to −0.10 year to year with greenness (2021 greenest) — NDBI alone can't separate construction from dry fields/bare soil.
- Exported 8 GeoTIFFs to Drive: 595×867 px, 5 bands, EPSG:32643, ~4.7 MB each.
- Open Buildings Temporal: 2016–2023, 0.5 m native. New building area 2019→2023 ≈ 0.40 km².
- Exported ob_2019..2023 (10 m built %, snapped to S2 grid — verified identical).
- Built-pixel share is not monotonic (3.9 / 4.1 / 4.0 / 3.2 / 4.0 %) — 2022 dip is model noise.
  Use multi-year agreement for labels (low 2019+2020, high 2022+2023).
- Supabase (Sydney region): PostGIS 3.3.7, pgvector 0.8.2, schema applied.
- Zones written: HTL proxy = OSM coastline (median 8 m / p90 21 m from S2 waterline).
  NDZ_200m 1.97 km², CRZ_500m 4.83 km², HTL_50m 0.51 km², water, water_buffer_50m,
  paddy (= all OSM farmland, 7.2 km²), wetland. All is_approx = true.
- Zone check works: Calangute beach point -> NDZ_200m + CRZ_500m; inland Arpora -> paddy.
- Caveat: OSM coastline ≈ waterline; true HTL is likely landward -> buffers may sit slightly seaward.
- dataset v1 (pilot only, 64 px tiles): 965 change px (0.19%), train 132 / val 10 / test 34 tiles.
  Too small — val especially. Decision: train on wider North Goa coast (Sinquerim–Arambol),
  keep Baga/Arpora as test, pilot belt stays the app's area. -> script 08, dataset_v2.
- dataset_v2: training area 288 km², 1195×2442 px. Change px by threshold:
  30% -> 3055, 25% -> 4131, 20% -> 5901. Kept strict 30% for model v1 (precision first).
  Tiles: train 713 (7545 change px, overlapping), val 137 (422 px), test 26 (300 px).
- Model run v1 (CPU, 100 epochs, ~37 s/epoch):
  NDBI baseline test: P 0.025 R 0.197 F1 0.045 IoU 0.023
  Siamese U-Net test (thr 0.85): P 0.329 R 0.160 F1 0.215 IoU 0.121  (~5x baseline F1)
  BUT: (a) best-state bug — on CPU .cpu() doesn't copy, so "best" = last epoch weights;
  (b) overfitting: val F1 peaked 0.248 @ epoch 19, fell to ~0.13 by epoch 99.
  Fix -> v2: clone state, 40 epochs, wd 5e-4, early stopping (patience 12), run on T4.
- Model run v2 (T4, ~1 s/epoch, early stop @36, best epoch 24, thr 0.90 picked on val):
  val : P 0.247 R 0.258 F1 0.253 IoU 0.145
  test: P 0.208 R 0.410 F1 0.276 IoU 0.160   (NDBI baseline test F1 0.045 -> ~6x)
  Val ≈ test -> no sign of overfitting to val. Saved models/siamdiff_v2_best.pt.
- Calibration (Platt on val): p = sigmoid(0.893*logit - 3.933). ECE val 0.0140 -> 0.0002,
  test 0.0234 -> 0.0020. Raw 0.7–1.0 scores were right only 16%. Calibrated high end still
  optimistic (0.85 -> ~0.45 actual) — too few high-score pixels; state openly.
- Strict threshold 0.34 (val P >= 0.40). Test pixel P 0.31 R 0.27.
  Object level (>= 2 px): test 41 flagged, 15 correct (P 0.37), found 21/133 true spots (R 0.16).
  True spots avg ~2 px -> 10 m limit. Weak labels likely undercount real change -> P underestimated.
- Pilot inference 2023 -> 2026 (strict thr 0.34, >= 2 px, water masked):
  105 potential-change spots, 8.4 ha total, median 500 m², largest 4,700 m².
  Written to Supabase `changes` (status 'new'), 210 chips in chips/v2_2023_2026/,
  weights in models/siamdiff_v2_calibrated.pt.
  Zone hits: CRZ_500m 9 (incl. NDZ_200m 3), water_buffer_50m 7, paddy 5, wetland 1, water 1.
  ~80 spots hit no protected zone -> triage will drop them. Phase 2 done.
  Note: pilot max-score distribution is higher than on val (median spot conf 0.78) — possible
  2026 domain shift; spot "confidence" = max pixel prob, optimistic. Check chips by hand.

## 2026-11-15 — Phase 3: legal RAG (laptop / VS Code)
- Source: CRZ Notification 2019 consolidated with amendments to 24.11.2022 (Kerala CZMA copy,
  132 pp): notification (pp 3–28), Annexures I–V (pp 29–48), 8 MoEFCC OMs/orders (pp 49+).
- Local env: .venv, Python 3.11. PyTorch 2.15 and onnxruntime 1.32 crash here (Windows MSVC
  runtime dated 2022) -> embeddings via fastembed + onnxruntime 1.20.1 (pinned). bge-base-en-v1.5, 768-d.
- Chunker parses real clause paths: 1(i)(a), 2.3.1, 5.3(ii)(a), Annexure-III 2(vii), [10.4 ...
  Handles para 1 without a number, (a)->(i) and (i)->(a) nesting, numbering restart per annexure.
- 60 eval questions with hand-checked clause answers (eval/questions.jsonl); all keys verified to exist.
- First run (all sources, before fixes) recall@5: fixed/vector 0.850, fixed/hybrid 0.833,
  clause/vector 0.900, clause/hybrid 0.867. Clause > fixed; naive OR-keyword hybrid hurt.
- Misses traced to: long NGT order quoting the notification (national, kept but tiered),
  heading-only chunks out-ranking rules, over-merged sibling clauses.
  Fixes: primary-law-first search (OMs opt-in), drop heading-only parents, merge only < 150 ch,
  keyword weight 0.5 in RRF. Note: Goa CZMP noted in NGT order as the only one not approved under 2011.
- After fixes (dev 60 q, law only): clause/vector R@5 0.950 (R@1 0.800); clause/hybrid 0.950 (0.717);
  fixed/vector 0.850. Rerank: bge-reranker-base 1.000 (R@1 0.933) at 8.2 s/q;
  MiniLM-L6 1.000 (R@1 0.867) at 1.5 s/q; jina-turbo 0.983 at 1.6 s/q. -> default MiniLM-L6
  (chosen on dev BEFORE held-out).
- Held-out 15 citizen-phrased q (scored once, no tuning): clause/vector 0.733, +MiniLM rerank 0.800.
  Dev 1.000 vs held-out 0.800 -> dev questions echo the law's wording. Report 0.80.
  Misses (101 villa 100 m from HTL, 109 hotel w/o clearance, 111 extra floor < 200 m): no legal
  terms in the query. -> Phase 4 legal agent queries with zone-type vocabulary from PostGIS.
  Logged to eval_runs. Phase 3 done.

## 2026-11-16/17 — Phase 4: LangGraph agents
- Graph: triage (rules) -> evidence -> legal (retrieve + LLM picks only from retrieved) -> draft
  (WhatsApp <= 30 words + GCZMA letter, guardrails, 1 retry, safe template) -> PAUSE -> approve.
  Checkpoints in agents/checkpoints.sqlite (thread per change). Decisions written to drafts/cases/changes.
- LLM: Gemini via google-genai. gemini-3.5-flash-lite (1.2 s) primary, gemini-3.5-flash fallback.
  gemini-3.8-flash returned 503 (busy); gemini-2.5-flash rejected JSON schema on v1 API.
- Legal queries built from PostGIS zone types (fix for the Phase 3 held-out misses).
- Batch 1 (10 zone hits + 2 non-zone): 10 drafts, 2 correct drops, all paused, all guardrails passed.
  ~2,100 tokens in / ~600 out per drafted case; 9–22 s typical, 70–210 s when flash-lite was busy.
- Review of batch 1 found: (1) paddy-only cases cited CRZ 4(iv) — CRZ does not govern inland paddy;
  (2) 200–500 m cases cited NDZ clause 5.3(ii)(a); (3) letters repeated the Subject line.
  Fixes: paddy/wetland-only -> honest refusal (Goa land-use rules not in KB); "NOT in NDZ" fact
  + code filter for NDZ clauses; strip repeated subject. 10 offline tests (guardrails, chunker) pass.

## 2026-11-28 — Phase 4 finished
- Supabase free project had paused after ~11 days idle (DNS + pooler "tenant not found"). Restored;
  pooler came back ~3 min after the API. Added .github/workflows/keepalive.yml (query every 3 days).
- Re-run crashed on first refusal: drafts.kind check only allowed whatsapp/letter -> added 'refusal'.
- Batch 2 (same 12 spots): 7 drafted, 3 refusals (#11, #19, #24 paddy/wetland only), 2 dropped.
  All three batch-1 issues fixed: no CRZ citations on paddy; 200–500 m cases (#5, #23, #46) cite
  5.3(iii)(b) / 5.2(ii) / 7(i), no NDZ clauses; creek cases (#3, #6) keep 2.3.3 (creek NDZ, correct);
  one Subject line, blank lines collapsed. ~8 s/case, ~2,300 in / 620 out tokens.
- Human step tested on #46: edited WhatsApp saved, original kept in original_body, case 'edited',
  change 'approved', second decision blocked. Gap found: reviewer edits skipped guardrails -> now
  checked (an edit with "illegal" + an unretrieved clause was refused). #46 reset to pending.
- 14 offline tests pass. Phase 4 done.

## 2026-11-28 — Phase 5: evaluation
- eval/run_eval.py: model (Colab numbers, eval/model_metrics.json), RAG (dev + held-out, page-citation
  check against the PDF), agents (30 labelled spots: 19 zone hits + 11 no-zone controls,
  eval/agent_cases.jsonl), drafts (deterministic fact checks + LLM judge + hand sheet), system (s, tokens,
  Rs). Agents run with tools.DRY_RUN + MemorySaver -> review queue untouched (verified).
  Scoring in eval/scoring.py, written independently of graph.py; main-Notification clauses only
  (1(ii), 7(i) repeat in annexures).
- Run 1: agents 30/30 outcome, rule category 15/15, citation precision 1.0, 0 forbidden NDZ cites.
  RAG page citations 99.5% exact (375 hits). Judge (gemini-3.5-flash): 168/188 claims supported (89.4%),
  0/15 drafts clean. 15 of 20 unsupported = "new construction" — my draft.md told it to say that.
  Fix: "potential change" wording + facts line on what the model can't see + OVERCLAIM guardrail
  (model text only; reviewer edits exempt).
- Run 2: judge 87/88 (98.9%), 8 drafts — flash free-tier daily quota (429) after ~23 calls.
  Letters #3/#33 lost coordinates: model put them in a duplicate "Subject:" line that the clean-up
  removed. Fix: check the cleaned letter; missing coordinates -> retry. Verified 15/15 fact checks.
- Run 3 (logged): judge fell back to flash-lite (same family as drafter): 190/190 — reported as lenient.
  System: 5.1 s median per drafted case, ~2,500 in / 670 out tokens, Rs 0.21/case and Rs 6.3/100 km²
  at paid list price ($0.30/$2.50 per M, USD/INR 88); free tier = Rs 0.
- Visual review of all 105 chips: of 19 zone hits, 5 look like real new structures, 7 ambiguous,
  2 darker, 5 nothing visible. 35/105 spots <= 3 px; 5 spots got darker; 8 at the AOI edge.
  Write-up with images: docs/FAILURE_ANALYSIS.md, docs/failures/*.png.
- CI: .github/workflows/ci.yml (pytest on every push, no secrets), eval.yml (full eval on agent/RAG/eval
  changes + manual; needs SUPABASE_URL, SUPABASE_KEY, LLM_API_KEY secrets). 21 tests pass. Phase 5 done.

## 2026-11-28 — Phase 6: app + API (no Docker)
- No Docker on the laptop -> plain venv locally, Streamlit Community Cloud for hosting (deploys from
  GitHub, reads app/requirements.txt), FastAPI run with uvicorn.
- Checkpoints moved from agents/checkpoints.sqlite to Supabase Postgres (langgraph-checkpoint-postgres,
  psycopg 3 pool): the cloud app's disk is wiped on restart, and now a case paused on the laptop can be
  approved from a phone. RLS enabled on the 4 checkpoint tables. CHECKPOINTER=sqlite still works offline.
- agents/service.py = one service layer for CLI, API and app (list / zones / case detail / run / decide /
  stats). tools: reconnect once on a dropped idle connection.
- api/main.py: GET /changes /zones /cases/{id} /stats; POST /cases/{id}/run and /decision behind
  X-Reviewer-Key (REVIEWER_PASSWORD; off if unset). Tested: 401 wrong key, guardrail blocks "illegal"
  edit, reject written to drafts/cases/changes, second decision blocked, re-run resets.
- app/main.py: Esri satellite basemap, approximate zone layers, spots coloured by status, click ->
  before/after chips, zones, cited rules, drafts; approve / edit / reject + re-run in reviewer mode.
  AppTest: no exceptions.
- Re-ran all 105 spots with the fixed wording into Postgres checkpoints: 15 drafted, 4 refused, 86 dropped.
  #3 fell back to the safe template (WhatsApp 33 words twice) — guardrail working as designed.
- Deployed: https://goawatch.streamlit.app (Streamlit Community Cloud, Python 3.11, app/requirements.txt,
  secrets in TOML). Git history scanned first: no keys ever committed. Gotcha: secrets box rejects
  curly quotes - type plain quotes. Phase 6 done.
