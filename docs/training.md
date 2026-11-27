# Train and evaluate the paper's topic models

The BBC News example fits one pLSA model, calculates 28 coherences and validation perplexity, then evaluates the model against frozen LLM chains with at least two token occurrences. The full experiment repeats these steps for eight configurations and three seeds on each of seven corpora.

## Environment

Use Linux x86-64 and Python 3.11.15. From the repository root, install the training dependencies and TopicNet. The training extra pins the BigARTM distribution bigartm10. Installing TopicNet separately preserves that native implementation.

```bash
python -m pip install '.[training]'
python -m pip install --no-deps topicnet==0.9.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The runtime checks the Python, BigARTM, TopicNet, NumPy, pandas, SciPy and protobuf versions before training. Git LFS is needed for corpus downloads. Obtain `wintra-permutations-v1.zip` from the [reproduction guide](reproduction.md) and put it in the current directory. It contains document IDs, token-sequence digests and annotated positions. The corpus texts come from the original dataset repositories under their own access conditions.

## BBC News with pLSA and seed 0

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/TopicNet/BBC-News BBC-News
GIT_LFS_SKIP_SMUDGE=1 git -C BBC-News checkout fa53b40dff106e16b23ae7f112d2444acd4399ce
git -C BBC-News lfs pull --include='data/noow.csv,data/splits.json'
python -m wintra.train prepare --dataset bbc-news --source BBC-News --output bbc-input
python -m wintra.train fit --inputs bbc-input --configuration plsa --seed 0 --output bbc-model
python -m wintra.train score --inputs bbc-input --model bbc-model --annotations wintra-permutations-v1.zip --output bbc-result
```

`prepare` checks the SHA-256 digests of the downloaded files, recovers the ordered token occurrences and emits fit, calibration and validation VW files. It verifies all three byte streams against the original model inputs. It builds the BigARTM dictionary on fit documents, retaining words present in at least five and at most 90% of those documents. It checks the ordered vocabulary, native term and document frequencies and token weights. BBC News and SciNews use article bodies. For 20 Newsgroups the ordered lemmas come from the lemmatized column. The RWGT-2026 dictionary uses the integer fit token total to normalize frequencies.

`fit` writes Phi, fit Theta and validation Theta to `matrices.npz`. The file `model.json` records their topic order, the corpus checksums and validation perplexity computed on the in-vocabulary projection. Each input directory also contains the ordered document IDs for each split and the ordered dictionary. All output paths must be fresh directories.

`score` writes three files.

- `model-metrics.csv` holds 29 model scores. Join on dataset, configuration, seed and metric to compare against the [published values](results/model-metrics.csv). A metric with direction minimize has oriented_value equal to minus value.
- `topic-metrics.csv` holds the raw values and directions of 27 measures for each of the 20 specific topics. Empty values retain their position in the table.
- `llm2.json` holds the annotated document IDs, all eligible chains, their contributions and missingness reasons. The chain-micro mean averages the defined delta values. Each defined contribution carries its document and assigned topic IDs. Sum delta and count defined rows within each document and topic to obtain the inputs for document bootstrap. The topics array also gives support counts and means for individual topics.

## Prepare all seven corpora and run the 168 models

The [corpus registry](../specs/training-corpora.json) lists the seven Hugging Face repositories, full commits, source filenames and content digests. Five datasets supply their research split IDs in data/splits.json. The package includes the frozen split memberships for 20 Newsgroups and PostNauka. Corpus access on Hugging Face may require the dataset owner's approval and authenticated Git credentials.

Run this block once in a directory with space for the source checkouts, intermediate VW files and model outputs. It reads the installed registry and fetches the required LFS objects for each dataset at the recorded revision. It then prepares the input files in `inputs/<dataset>/`.

```bash
python - <<'PY'
from importlib.resources import files
import json
import os
from pathlib import Path
import subprocess
import sys

registry = json.loads((files("wintra") / "specs" / "training-corpora.json").read_bytes())
env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
Path("sources").mkdir(exist_ok=True)
for dataset, spec in registry.items():
    source = Path("sources") / dataset
    subprocess.run(["git", "clone", "--no-checkout",
                    "https://huggingface.co/datasets/" + spec["repo"], source],
                   check=True, env=env)
    subprocess.run(["git", "-C", source, "checkout", spec["revision"]], check=True, env=env)
    subprocess.run(["git", "-C", source, "lfs", "pull",
                    "--include=" + ",".join(spec["files"])], check=True)
    subprocess.run([sys.executable, "-m", "wintra.train", "prepare",
                    "--dataset", dataset, "--source", source,
                    "--output", Path("inputs") / dataset], check=True)
PY
```

The [method specification](../specs/intracoh-0.5.9-methods.json) defines the priors and regularization schedules. Each model has 20 specific topics. The sparse background model and both combined ARTM configurations add one background topic. Each run uses 20 collection passes, 10 document passes and one native processor. To retrain and score the entire panel, run the following in the same directory.

```bash
set -e
for dataset in postnauka 20ng watan-2004 bbc-news scinews wos-11967 ruwiki-good-thematized-2026
do
  for cfg in plsa lda-asymmetric lda-symmetric lda-heuristic sparse-artm-background decorrelated-plsa combined-artm-v1 combined-artm-v2
  do
    for seed in 0 1 2
    do
      prefix="grid/$dataset/$cfg/$seed"
      python -m wintra.train fit --inputs "inputs/$dataset" --configuration "$cfg" --seed "$seed" --output "$prefix/model"
      python -m wintra.train score --inputs "inputs/$dataset" --model "$prefix/model" --annotations wintra-permutations-v1.zip --output "$prefix/result"
    done
  done
done
```

Pass `--grid-dir grid` to the paper-table command in the [reproduction guide](reproduction.md). The model CSV, topic CSV and document-level chain contributions under each result directory provide the inputs for both panels.

## Verification

For all seven pinned source checkouts, the document IDs and ordered model input lines matched the historical fit, calibration and validation data for all 111,738 documents. All 24 configuration and seed combinations expanded to the original training parameters.

The end-to-end native run covered **BBC News, pLSA, seed 0**. It used 1,250 fit, 419 calibration and 416 validation documents, with 4,910 entries in the fit dictionary. All 29 model metrics matched the released coordinates to within an absolute difference of $7\times10^{-18}$, and all 540 topic-level values matched to within $1.4\times10^{-15}$. Validation perplexity was 1087.6149737947806. The 200 annotated validation documents contained 371 chains at the primary threshold. The model had 167 defined chain contributions with a mean of 0.15432080603348658. The sums and counts for every document and topic matched the released snapshot exactly. The other 167 models are covered by the full-grid commands above.
