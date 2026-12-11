# Detector-hint pilot: 120-image result

Run `hint120-v1`, 20 November 2026. One A100-40GB worker, 163 s.

## Design

| Item | Choice |
| --- | --- |
| Positives (60) | ChestX-Det test split with official annotations: 30 single-finding, 30 multi-finding (2–6) |
| Normals (60) | 30 Montgomery + 30 Shenzhen; NLM filename suffix `_0` is the normal label |
| Arm A | Original X-ray only |
| Arm B | Same X-ray + a marked copy with VinDr YOLO boxes + a flat list of detector names |
| Output | `{"status": "normal"\|"abnormal", "finding": <13-label ontology or None>}` |
| Decoding | Greedy, one frozen prompt, JSON-schema constrained, batch 8 |
| Retries | None. Invalid or failed answers stay in the denominator |
| Retrieval | Off |

240/240 generations completed. Four arm-A answers were invalid under the contract
(`abnormal` with `finding: None`) and were retained as failures.

## Primary result (60 positives)

| Metric | Arm A | Arm B |
| --- | ---: | ---: |
| Exact recorded name | 26 (43.3%) | 28 (46.7%) |
| Abnormal call, named | 46 (76.7%) | 50 (83.3%) |
| Abnormal call, named or unnamed | 50 | 50 |
| Correct name among abnormal calls | 26/46 (56.5%) | 28/50 (56.0%) |
| Specificity (60 normals) | 57/60 (95.0%) | 57/60 (95.0%) |
| Invalid answers | 4 | 0 |

Exact-name gains and losses: 8 gained, 6 lost, McNemar p = 0.79.
Single-finding subset: 7/30 → 9/30. Multi-finding subset: 19/30 → 19/30.

## Where the change comes from

Hints were parsed to the ontology (`Pleural effusion`→Effusion,
`Pleural thickening`→Pleural Thickening, `Pulmonary fibrosis`→Fibrosis,
`Nodule/Mass`→Nodule or Mass). Out-of-ontology names were left unmapped.

| Positive subset | n | Arm A exact | Arm B exact |
| --- | ---: | ---: | ---: |
| Hint list contains a recorded finding | 23 | 14 | 22 |
| Hint list has no recorded finding | 22 | 8 | 3 |
| No detector box | 15 | 4 | 3 |

- Arm B named a hinted finding in 35 of its 50 abnormal answers (70%).
- 15 of those 35 were Cardiomegaly, the main wrong attractor.
- The one correct-hint case B still got wrong had Effusion repeated by four boxes and
  Pleural Thickening by one; B chose Effusion.
- Detection did not change: both arms flagged 50/60. The four arm-A failures were
  "abnormal but unnamed"; B named two of them (one correct, one wrong) and called
  the other two normal.

The conditional split is descriptive and post hoc: cases with more boxes are more
likely to contain a correct name, so it is not an unbiased estimate of hint value.

## The duplicate-copy confound

For the 15 positives with no boxes, Arm B still received a second copy of the same
image (the "marked" copy with nothing drawn). Four answers changed, all toward
normal, including one that had been named correctly. This reproduces the ±1
context instability seen in the Montgomery binary pilot. Arm B is therefore not a
pure hint arm; a three-arm version needs a duplicate-image control.

## Runtime

- Detector pass over 120 images: 36 s.
- Model load: ~8 s.
- 240 answers: ~117 s, about 0.49 s per answer.
- Worker total: 163 s. The earlier 5-minute estimate was pessimistic.

## What this does not show

One prompt, one model, one greedy run, no retrieval, no threshold tuning, no
multi-finding scoring, and no held-out test set. It does not test whether a better
hint (deduplicated, ranked by score, capped to the strongest few, restricted to the
ontology) would help.

## Reading

At the hint quality produced by published YOLO settings, the net naming effect is
zero. The model is not ignoring the hints; it follows them closely. Accuracy is
96% when the hint list happens to contain the recorded finding and 14% when it does
not. The limiting factor is which findings the detector proposes and how they are
ranked, not whether MedGemma will use a proposal.

Raw result: `temp/hint-pilot/reasoner.json`. Analysis scripts:
`temp/agent-scratch/analyze_hint120.py`, `temp/agent-scratch/analyze_hint_quality.py`.
