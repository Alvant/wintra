# Replay the chain-label permutations

The release asset `wintra-permutations-v1.zip` contains the frozen annotation
and the position-level probabilities used in the paper. From the checkout root, install the analysis dependencies, place the archive and
its companion `wintra-permutations-v1.zip.sha256` there, and run the commands
below. Use Python 3.11 and the reference versions shown for byte-for-byte comparison.

```sh
python -m pip install '.[analysis]' numpy==1.24.4 scipy==1.10.1 pandas==2.0.3 scikit-learn==1.3.2
sha256sum -c wintra-permutations-v1.zip.sha256
OPENBLAS_NUM_THREADS=1 python -m wintra.experiments.replay_chain_permutations \
    --archive wintra-permutations-v1.zip --output-dir replay
cmp replay/chain-permutation-draws.csv docs/results/chain-permutation-draws.csv
cmp replay/chain-permutation-summary.csv docs/results/chain-permutation-summary.csv
```

The archive contains 1,300 documents and occupies 445,833,015 bytes. Its
SHA-256 is `342dc8c5e50e49598582aba16d19560fe1351102cc2f1fd1e778264ae7cf958f`.

The two CSVs contain 8,000 draw rows and 48 summary rows covering seven corpora
and the overall result. Draw 0 uses the published annotation. Each subsequent
draw reassigns labels among positions in the same document, separately for
in-vocabulary and out-of-vocabulary positions. Each reassignment applies to
all 24 models of the corpus.

The generator for document `i` in corpus `c` is
`numpy.random.Generator(numpy.random.PCG64([20261127, c, i]))`, with both
indices starting at zero. The implementation processes draws in batches of 64,
shuffling IV rows first and OOV rows second using `permuted(axis=1)`.
It skips draw zero during the first shuffle. Changing the batch size or order
changes the random assignments. Before writing the two CSVs, the command checks
each original document–model–topic count and sum against the archived baseline.

## Archive layout

All indices are zero-based. Each dataset name in `manifest.json` identifies a
directory. The order of that list determines the corpus index in the seed.

| Member under each dataset | Contents and order |
| --- | --- |
| `annotation.json` | Array of validation documents in the original RNG order. Each entry gives the public document ID, opaque annotation ID, canonical token-sequence SHA-256, position count and complete decision sequence. The decision at each canonical token position is a class ID, `NONE` or `OTHER`. Each chain has its source chain ID, class ID and canonical occurrence indices. The original chain order and singleton chains are preserved. |
| `documents/<i>.npz` | `positions` gives the sorted canonical token positions in all subject chains. `chain_indices` selects the owning chain from the document's annotation. The Boolean `iv` marks positions in the corpus vocabulary. `posterior` is a float64 array indexed by IV position, model and specific topic. Its first axis follows `positions[iv]`. |
| `topic-snapshot.npz` | The paper's corresponding topic-agreement input. The aligned arrays `configurations` and `seeds` identify models. `topics`, `metrics`, `directions` and `coherence[model, topic, metric]` define the metric comparisons. `llm_document_ids` defines document order. The `llm2_sums_*` and `llm2_counts_*` arrays store the original sparse document-by-model/topic baseline. |

The posterior is obtained by multiplying each word's normalized Phi row by the
document's normalized Theta column, normalizing over all model topics, then
selecting the specific topics. A zero denominator is represented by NaN.
Thus the saved specific-topic probabilities can sum to less than one.
The replay retains chains of length at least two, applies the original
80% IV coverage rule and requires a competing chain. For each corpus it
reports both model-level and within-model topic-level agreement and their
support. The overall row averages the seven corpus correlations and sums the
support counts. The summary uses draws 1–999 for its quantiles.
