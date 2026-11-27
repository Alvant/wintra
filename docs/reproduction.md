# Reproduce the paper tables

Run these commands from the root of the public checkout. The analysis uses NumPy, SciPy and pandas. The seven corpus snapshots, the own-affinity sums, the 4,872 model scores and the published comparison tables are in `docs/results/`.

```sh
python -m pip install '.[analysis]'
OPENBLAS_NUM_THREADS=1 python -m wintra.experiments.reproduce_paper --output-dir replay
```

The output directory must be new. From another directory, pass `--input-dir /path/to/checkout/docs/results`. The command reads the documents, populations, model and topic axes from the NPZ snapshots. Each corpus contributes equally to the mean.

| Output in `replay/` | Calculation |
|---|---|
| `model-correlations-llm2.csv` | For each corpus, rank the 24 models by their LLM2 chain-micro mean and by each of the 29 oriented metrics. The 203 corpus correlations and 29 equal-corpus means include the median and individual 95% interval over 9,999 paired document draws. The perplexity coordinate uses the in-vocabulary validation perplexity with reversed sign. |
| `model-selection-gap.csv` | For each corpus, select the model with the largest training posterior-weighted NPMI. Compare its LLM2 score with the best observed score. The gap is in percentage points and the simultaneous interval uses the same 9,999 document draws. |
| `topic-agreement-topics.csv`, `topic-agreement-models.csv`, `topic-agreement-summary.csv` | Rank topics within each model using 27 topic-level metrics. Take the median model correlation within corpus and the mean across corpora. The primary analysis requires at least one contributing document. The point sensitivity tables also require two or five. |
| `topic-agreement-components.csv`, `topic-agreement-weighting.csv` | Compute the own-topic and nearest-competitor affinity contrasts, their difference and the effect of equal topic weights. |
| `comparison.json` | Counts of differing cells per column for the model correlations, model-selection table and topic-level CSV tables. Rows are matched by their identities. Numeric comparisons use absolute and relative tolerances of 1e-10. |

For the frozen inputs, posterior-weighted NPMI leads the model panel at **+0.335031**. Semantic cosine leads the topic panel at **+0.241236**, with **3,279 of 3,360** model–topic pairs contributing. The comparison reports zero differing cells. This replay uses fixed models and the observed annotation.

## Saved inputs and provenance

The model table has one row per corpus, configuration, seed and metric. `value` is on the original scale and `oriented_value` is larger for better scores. For `negative_validation_perplexity`, these are the positive, in-vocabulary validation perplexity and its negative. All 4,872 rows come from the coordinates file identified by SHA-256 `313d17845cf3c114fd4e5354c9a100fdf70e77a4c66ddf6b688d91d8479db83d` in the frozen experiment specification. [Model scores](results/model-metrics.csv) · [Source binding](../specs/intracoh-phase-b-coherence-diagnostics-d285-source-binding.json)

The historical specifications retain their original bytes. Paths inside their source bindings identify inputs in the research archive. To verify the distributed specifications and split files, run `sha256sum -c specs/SHA256SUMS` from the checkout root. [Checksums](../specs/SHA256SUMS) · [Index of published tables](README.md)

## Full topic bootstrap

```sh
OPENBLAS_NUM_THREADS=1 python -m wintra.experiments.reproduce_paper \
    --full-topic-bootstrap --output-dir replay-full
```

This runs the original analysis for all five LLM length thresholds and the TF-IDF chains. It adds document-bootstrap intervals for the topic panel, paired component contrasts, Holm tests, simultaneous max-T contrasts and the attempt-level support tables. It uses 9,999 LLM draws and 10,525 TF-IDF attempts, retaining the first 9,999 jointly available TF-IDF attempts for formal inference. The quick run computes topic point estimates. Both runs perform the full model-selection bootstrap. Use `--batch-size` to adjust peak memory during topic resampling. [Document resampling and inference](uncertainty.md)

## Analyze a newly scored grid

```sh
OPENBLAS_NUM_THREADS=1 python -m wintra.experiments.reproduce_paper \
    --grid-dir grid --output-dir replay-grid
```

The grid must contain all 168 dataset/configuration/seed combinations, each with `result/model-metrics.csv`, `result/topic-metrics.csv` and `result/llm2.json`. The command reads these scores and sums the valid chain deltas, own affinities and counts by document and assigned topic. Documents without usable chains retain their places in the published sampling frame. The resulting primary tables describe the supplied models. Differences from the paper are recorded in `comparison.json`. An incomplete grid or an unexpected result directory raises an error before publication. Training produces the LLM2 chains required by the primary panels. The frozen snapshots also contain the other five variants used by the full topic bootstrap. [Corpus preparation, fitting and scoring](training.md)

The separate permutation replay uses the release asset `wintra-permutations-v1.zip`, which also provides the annotations for scoring trained models. [Permutation archive and replay](permutations.md) · [Project README](../README.md)
