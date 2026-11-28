# GoaWatch evaluation — 2026-11-28 17:19 (git f8b90b2+dirty)

| Layer | Measure | Result | Test set |
|---|---|---|---|
| Change model | pixel F1 / IoU (best-F1 thr) | 0.276 / 0.16 (NDBI baseline 0.045 / 0.023) | Baga/Arpora strip |
| Change model | spot precision / recall at strict thr 0.34 | 0.366 / 0.158 (15/41 flagged correct) | Baga/Arpora strip |
| RAG | recall@5 (MRR) dev | 1.0 (0.921) | 60 dev questions |
| RAG | recall@5 (MRR) held-out | 0.8 (0.678) | 15 held-out questions |
| RAG | cited PDF page holds the text | 0.995 exact, 1.0 ±1 page | 375 top-5 hits |
| Agents | correct outcome (draft / refuse / drop) | 1.0 | 30 labelled cases |
| Agents | correct refusals (recall / precision) | 1.0 / 1.0 | same |
| Agents | right rule category | 1.0 | 15 drafted cases |
| Agents | citation precision / forbidden NDZ cites | 1.0 / 0 | same |
| Drafts | deterministic fact checks all pass | 0.933 | 15 drafts |
| Drafts | LLM judge: claims supported / drafts fully supported | 1.0 / 1.0 | 190 claims in 15 drafts (judge: gemini-3.5-flash-lite ×15) |
| Drafts | hand check: all claims supported | pending | 0 drafts checked by a person |
| System | seconds per drafted case (median / p90) | 5.1 / 5.5 | laptop CPU + Gemini API |
| System | Rs per drafted case / Rs per 100 km² | 0.214 / 6.27 | paid list price; free tier = Rs 0 |

Details: `eval/results_summary.json`, `eval/results_agents.csv`, `eval/results_judge.csv`.
