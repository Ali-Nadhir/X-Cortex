# Unlabeled-box pilot: 120-image result

Run `location120-v1`, 21 November 2026. One A100-40GB worker, 135.6 s.

## Design

The same 60 ChestX-Det positives and 60 NLM normals as `hint120-v1`.

- **Image only:** the original X-ray Q0.
- **Location only:** Q0 plus a copy with identical cyan rectangles around detector regions.
- No detector disease names, confidence scores, or box IDs were shown to MedGemma.
- MedGemma made every abnormal/normal and diagnosis-name decision.
- Fixed prompt per arm, greedy schema-constrained decoding, batch 8, no retrieval or retries.
- Per the user's decision, there was no plain duplicate-image control. The comparison therefore measures the complete boxed-second-look condition, not boxes independently of the second image.

All 240 generations completed. Invalid `abnormal` + `None` answers remained in the denominator.

## Result

| Metric | Image only | Unlabeled boxes |
| --- | ---: | ---: |
| Exact recorded diagnosis, 60 positives | 25 (41.7%) | 28 (46.7%) |
| Correct-name gains / losses | — | 3 / 0 |
| Abnormal call with a valid name | 48/60 | 45/60 |
| Abnormal intent including invalid unnamed answers | 49/60 | 48/60 |
| Correct normal, 60 normals | 58/60 | 58/60 |
| Invalid answers on positives | 1 | 3 |
| Invalid answers on normals | 0 | 1 |

Exact-name McNemar: 3 discordant pairs, all improvements, p = 0.25. This is not statistically reliable evidence of a general improvement.

Single-finding positives: 7/30 → 8/30 exact. Multi-finding positives: 18/30 → 20/30 exact.

Among the 45 positives with detector boxes, exact names went from 22 to 25. Among the 15 without boxes, they stayed at 3. No originally correct name was lost in either subgroup.

## Case-level interpretation

- The three naming gains were Consolidation, Pleural Thickening, and Consolidation. All had detector boxes.
- Two false alarms on normals without boxes became correct-normal answers.
- Two correct normals with boxes worsened: one false alarm and one invalid unnamed-abnormal answer.
- Three boxed positives changed from a valid but wrong name to invalid `abnormal` + `None`; one moved from missed to the same invalid output. Thus boxes did not improve detection.
- The previous named-hint run cannot be used as a direct third arm here because this run used a new fixed prompt and its own baseline.

## Reading

This pilot supports the concern about detector-name bias: with only locations shown, no originally correct diagnosis name was lost, and three wrong names became correct. However, the total gain is only three cases and detection did not increase. The boxed second look also produced more incomplete abnormal answers.

The next clean test is simply to repeat this unchanged two-arm comparison on a larger, new cohort before adding any other component.

Raw result: `temp/location-pilot/reasoner.json`.
