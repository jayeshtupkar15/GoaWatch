# GoaWatch

[![tests](https://github.com/jayeshtupkar15/GoaWatch/actions/workflows/ci.yml/badge.svg)](https://github.com/jayeshtupkar15/GoaWatch/actions/workflows/ci.yml)
[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://goawatch.streamlit.app)

**Live app: https://goawatch.streamlit.app** (browse spots, images, rules and drafts; reviewing needs a password)

An agentic AI system that flags **potential** coastal and land-use changes in Goa from free satellite images, checks them against protected zones, and drafts complaints for a human to review.

> **Golden rule:** GoaWatch never says "illegal". It says "potential change for review". A human always decides.

## The problem

In March 2025 the Bombay High Court at Goa ordered satellite geo-mapping to curb illegal construction. Goa's coast is covered by Coastal Regulation Zone (CRZ) rules, including a No Development Zone (NDZ) inland of the High Tide Line (HTL). Construction in these zones, and on paddy fields, is hard to spot on the ground and slow to report.

## Who it helps

- Citizens and civic groups who report violations to the HC flying squads
- The Goa Coastal Zone Management Authority (GCZMA) and local bodies who review reports
- Researchers tracking coastal change over time

## What it does

1. **See:** downloads Sentinel-2 images of the same place from different years (2019–2026).
2. **Detect:** a Siamese U-Net marks spots where the ground changed (trained on new buildings; it can
   also fire on new roofs, cleared land or demolition, see the failure analysis).
3. **Check:** Supabase PostGIS tests whether each spot is inside an NDZ or near the HTL; an AI agent finds and cites the applicable rule.
4. **Draft:** the agent writes a 30-word WhatsApp complaint and a formal letter. Nothing goes out until a human approves.

**Pilot area:** Calangute–Candolim–Arpora coastal belt.

## Architecture

| Part | Tools |
|---|---|
| Satellite data + model | Google Earth Engine, Colab, PyTorch |
| Database + storage | Supabase: Postgres, PostGIS, pgvector, Storage |
| Legal RAG | `rag/` → `rule_chunks` + `match_rules()` |
| Agents | LangGraph: triage → evidence → legal → draft → human approval; checkpoints in Postgres |
| API + app | FastAPI (`api/`), Streamlit + folium (`app/`), hosted on Streamlit Community Cloud |
| CI | GitHub Actions: tests on every push, full evaluation on agent/RAG changes, Supabase keep-alive |

## Repository layout

```
colab/       numbered Colab scripts (Earth Engine, labels, dataset, training, calibration, inference)
supabase/    schema.sql, rag.sql, agents.sql
rag/         clause chunker, embeddings, ingest, retrieval
agents/      tools, graph (LangGraph), guardrails, prompts, service layer, CLI
api/         FastAPI app
app/         Streamlit map + review UI
eval/        run_eval.py, scoring, test sets, results
docs/        source law, failure analysis
tests/       offline tests (pytest)
```

## Setup

```bash
git clone https://github.com/jayeshtupkar15/GoaWatch.git
cd GoaWatch
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
cp .env.example .env          # then fill in your keys
```

Run `supabase/schema.sql` once in the Supabase SQL Editor, then the legal search setup:

```bash
python -m rag.setup_db          # adds RAG columns, indexes, match_rules / match_rules_hybrid
python -m rag.ingest            # CRZ Notification 2019 PDF -> clause chunks -> embeddings -> Supabase
python -m rag.retrieve "Is new construction allowed in the No Development Zone of CRZ-III?"
python eval/run_rag_eval.py     # retrieval evaluation
```

Agents (needs `LLM_API_KEY`, a Gemini key, in `.env`):

```bash
python -m rag.setup_db supabase/agents.sql   # case/draft bookkeeping columns
python -m agents.run list                    # detected changes and their zones
python -m agents.run case 46                 # triage -> evidence -> legal -> draft, then pauses
python -m agents.run pending                 # drafts waiting for a human
python -m agents.run decide 46 approved      # or: rejected | edited --whatsapp "..." --letter-file x.txt
python -m pytest tests -q                    # offline tests (guardrails, chunker, agent rules, eval scoring)
python eval/run_eval.py                      # full evaluation -> eval/RESULTS.md (dry run: writes nothing to the queue)
```

Nothing is ever sent. Approved drafts are only marked in Supabase; a person sends them.

### App and API

```bash
streamlit run app/main.py        # map + review app  -> http://localhost:8501
uvicorn api.main:app --reload    # REST API          -> http://127.0.0.1:8000/docs
```

Anyone can browse spots, images, rules and drafts. Running the agents or approving / editing /
rejecting needs `REVIEWER_PASSWORD` (app: sidebar; API: `X-Reviewer-Key` header). Paused cases are
checkpointed in Supabase Postgres, so a case started on a laptop can be approved from a phone.

| API endpoint | |
|---|---|
| `GET /changes`, `GET /zones` | spots and approximate zones as GeoJSON |
| `GET /cases/{id}` | evidence, zones, cited rules, drafts, signed image links |
| `POST /cases/{id}/run` | run the agents up to the review pause (reviewer key) |
| `POST /cases/{id}/decision` | `approved` / `edited` / `rejected`; edits pass the same guardrails (reviewer key) |

**Hosting (free, no Docker):** Streamlit Community Cloud → *Create app* → this repo, branch `main`,
file `app/main.py`, Python 3.11 → *Advanced settings → Secrets*: paste `SUPABASE_URL`, `SUPABASE_KEY`,
`SUPABASE_DB_URL`, `LLM_API_KEY`, `REVIEWER_PASSWORD` in TOML (`KEY = "value"`). It installs
`app/requirements.txt`.

## Results

### Change detection (Phase 2)

Siamese U-Net on Sentinel-2 (10 m), trained on the North Goa coast, tested on Baga/Arpora
(a separate strip, so neighbouring tiles cannot leak). Labels are weak (Google Open Buildings Temporal).

| Test (Baga/Arpora) | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| NDBI-difference baseline (pixel) | 0.025 | 0.197 | 0.045 | 0.023 |
| Siamese U-Net, best-F1 threshold (pixel) | 0.208 | 0.410 | 0.276 | 0.160 |
| Siamese U-Net, strict threshold (spot level, ≥ 200 m²) | 0.366 | 0.158 | — | — |

Pilot run 2023 → 2026: 105 potential-change spots (8.4 ha); 9 within 500 m of the HTL, 3 inside the
200 m No Development Zone, 5 on paddy/farmland.

### Legal rule search (Phase 3)

Source: CRZ Notification 2019 with amendments up to 24.11.2022. Retrieval is scored as
**recall@5**: does the correct clause appear in the top 5 results?

| Setup | Dev set (60 q) recall@5 | Held-out (15 q) recall@5 | Speed (laptop CPU) |
|---|---|---|---|
| Fixed 1,000-char chunks, vector | 0.850 | — | 0.5 s |
| Clause chunks, vector | 0.950 | 0.733 | 0.5 s |
| **Clause chunks, vector + MiniLM rerank (default)** | **1.000** | **0.800** | 1.5 s |

- **Clause-based chunking beats fixed-size chunking** (0.95 vs 0.85 on the same questions and scoring).
- The dev questions were written while building the system and echo the law's wording, so **0.80 on the
  held-out, citizen-phrased questions is the honest number.** Misses happen when a question has no legal
  terms ("a villa 100 m from the shore") — the agents therefore search using the zone type from PostGIS
  ("construction in the No Development Zone of CRZ-III"), not raw complaint text.
- Every result carries its document, clause number and PDF page, e.g. *CRZ Notification 2019, 5.3(ii)(a) (PDF p.15)*.

### Agents (Phase 4)

LangGraph pipeline: **triage** (rules on zone hits, area, confidence) → **evidence** (location, dates,
before/after chips) → **legal** (search with zone-type vocabulary; Gemini picks only from retrieved
clauses) → **draft** (WhatsApp ≤ 30 words + letter to the GCZMA) → **pause for a human** → approve /
edit / reject. Every state is checkpointed, so a case can be resumed days later.

Batch of 12 pilot spots (10 zone hits + 2 controls):

| Outcome | Count | Notes |
|---|---|---|
| Drafted, waiting for review | 7 | all passed guardrails first try; ~8–20 s, ~2,300 tokens in / 620 out |
| Honest refusal | 3 | paddy/wetland only — Goa land-use law is not in the knowledge base yet |
| Dropped by triage | 2 | outside all mapped zones, no LLM call |

Guardrails (code, not prompts): no "illegal / unauthorised / violation"-type words, no personal names,
WhatsApp ≤ 30 words, cite only clauses that were retrieved. One retry with feedback, then a safe
template. Reviewer edits go through the same checks. No-Development-Zone clauses are filtered out for
spots 200–500 m from the HTL.

### Full evaluation (Phase 5)

One script, `eval/run_eval.py`, scores every layer and logs to Supabase `eval_runs`. The agents run
in dry-run mode, so evaluation never touches the review queue.

| Layer | Measure | Result | Test set |
|---|---|---|---|
| Change model | pixel F1 / IoU | **0.276 / 0.160** (NDBI baseline 0.045 / 0.023) | Baga/Arpora test strip |
| Change model | spot precision / recall, strict threshold | 0.37 / 0.16 | same |
| RAG | recall@5 dev / held-out | 1.00 / **0.80** | 60 / 15 questions |
| RAG | cited PDF page holds the text | 99.5% exact, 100% ±1 page | 375 top-5 hits |
| Agents | correct outcome: draft / refuse / drop | 30 / 30 ¹ | 30 hand-labelled spots |
| Agents | right rule category; citation precision | 15 / 15; 100%, 0 forbidden NDZ cites | 15 drafted cases |
| Drafts | claims backed by evidence or a clause (LLM judge) | 89.4% → **98.9%** after fix ² | 188 / 88 claims |
| Drafts | deterministic checks (area, coordinates, place, years, caveats, no stray numbers) | 15 / 15 | 15 drafts |
| Drafts | hand check by a person | pending | `eval/hand_check_drafts.csv` |
| System | seconds per drafted case (median / p90) | 5.1 / 5.5 s | laptop CPU + Gemini API |
| System | cost per drafted case; per 100 km² | ₹0.21; ₹6.3 at paid list price (free tier: ₹0) | pilot belt, 51 km² |

¹ Triage and refusals are rules, so this mainly confirms the code does what it says; the
LLM-dependent parts are the rule choice and the drafts.
² Judge = gemini-3.5-flash. Its free daily quota ran out on the last run, where flash-lite (the
drafter's model family) scored 190 / 190 — likely lenient, so 98.9% is the number to quote.

**What goes wrong, and why:** [docs/FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md). The judge found
the drafts calling every spot "new construction" (fixed). The model also flags tiny 1–3 pixel spots,
roof changes in dense villages, and sand and surf at the shoreline. Plain-language legal questions
miss rules unless they are rewritten with zone vocabulary.

## Limitations and ethics

- Sentinel-2 pixels are 10 m, so small extensions and extra floors are missed.
- The HTL is **approximate** (OpenStreetMap coastline, checked against the Sentinel-2 waterline;
  median gap 8 m). It is not the official NCSCM line.
- Training labels come from Google Open Buildings, which misses some construction, so model precision
  is probably underestimated. Calibrated scores are still optimistic at the high end.
- Rule search covers the CRZ Notification 2019 and its annexures; office memoranda are searchable but
  not used by default. It finds and cites rules — it does not decide legality.
- No land-record or owner data is used. The tool flags places, not people. A human reviews every case.

## Status

- Phase 0–2 done: satellite data, zones in PostGIS, change model, pilot detections in Supabase.
- Phase 3 done: legal rule search with clause citations.
- Phase 4 done: LangGraph agents with human approval, guardrails and checkpoints.
- Phase 5 done: one-command evaluation of every layer, failure analysis, GitHub Actions (tests on
  every push; full evaluation when agent/RAG code changes; Supabase keep-alive).
- Phase 6 done: Streamlit review app + FastAPI; Postgres checkpoints; live at
  https://goawatch.streamlit.app.
- Next: Phase 7, pilot report, demo video, outreach.
