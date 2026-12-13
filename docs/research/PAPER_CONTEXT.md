# Study design and primary sources

## Research question

Can a second view with detector-proposed locations help a fixed reader identify more findings while preserving its ability to recognize normal images?

The reader always receives the original radiograph. The detector can suggest where to look. A detector miss never removes the image from the reader's workload.

## Outcomes

- **Detector stage.** Count abnormal images with at least one proposal and normal images with a false alarm. Evaluate location overlap separately when reference regions exist.
- **Reader stage.** Compare the original and assisted conditions on the same studies. Report exact finding agreement, correct normal answers, invalid outputs, and the paired gains and losses.
- **Controls.** Freeze detector settings, the reader, its answer vocabulary, and decoding before inspecting the evaluation split. An unmarked duplicate control is needed to isolate the effect of a marked second view.
- **Provenance.** Record cohort membership, input hashes, model revisions, prompts, selection thresholds, and excluded cases. Document any unresolved overlap with training or retrieval data.

## Experiment history

The [spatial pilots](SPATIAL_PILOTS.md) evaluated marked images and named suggestions. Subsequent [location experiments](LOCATION_PILOT_RESULTS.md) withheld names. The first two inspected holdouts became part of the [340-image development pool](POOLED_DETECTOR_RESULTS.md). The [frozen third holdout](LOCATION_V3_RESULTS.md) contains 110 additional images. Findings from the earlier cohorts should be interpreted as development evidence.

The [public demo](https://xcortex.vercel.app) uses a separate reader and on-demand tools. Its responses are outside these experiments.

## Sources and correspondence

| Purpose | Source / contact route |
| --- | --- |
| Project source | [Ali-Nadhir/X-Cortex](https://github.com/Ali-Nadhir/X-Cortex) |
| Interface source | [X-Cortex Vercel app](../../deployment/vercel/) |
| ChestAgentBench / MedRAX citation | [ICML 2025 / PMLR paper](https://proceedings.mlr.press/v267/fallahpour25a.html), [methods and evaluation](https://arxiv.org/html/2502.02673v2) |
| ChestAgentBench release | [Official Hub dataset](https://huggingface.co/datasets/wanglab/chest-agent-bench) |
| MedRAX questions / data discrepancies | [Official issues](https://github.com/bowang-lab/MedRAX/issues); paper correspondence: `adibvafa.fallahpour@mail.utoronto.ca` |
| CheXbench task definitions / citation | [Official revised paper](https://arxiv.org/html/2401.12208) |
| CheXbench access | [Official Hub page](https://huggingface.co/datasets/StanfordAIMI/chexbench), [access instructions](https://huggingface.co/datasets/StanfordAIMI/chexbench/blob/main/README.md) |
| CheXbench tooling / support | [Official repository](https://github.com/Stanford-AIMI/CheXagent), [issues](https://github.com/Stanford-AIMI/CheXagent/issues) |
| MedGemma model and citation | [MedGemma 1.5 model card](https://huggingface.co/google/medgemma-1.5-4b-it), [1.5 technical report](https://arxiv.org/abs/2604.05081), [official code](https://github.com/google-health/medgemma) |
| MedSigLIP model and citation | [Model card](https://huggingface.co/google/medsiglip-448), [technical report referenced by its card](https://arxiv.org/abs/2507.05201), [official code](https://github.com/google-health/medsiglip) |
| AnomalyCLIP identity / citation | [Official repository](https://github.com/zqhang/AnomalyCLIP), [paper](https://arxiv.org/abs/2310.18961) |
| Modal execution documentation | [GPU](https://modal.com/docs/guide/gpu), [volumes](https://modal.com/docs/guide/volumes) |
