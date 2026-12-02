# Weighted Intra-Text Coherence

Score a topic model on its training documents using weighted intra-text coherence and the comparison measures from the study.

[Score your model](#score-your-model) · [По-русски](README.ru.md) · [Reproduce the experiment](docs/reproduction.md)

In each excerpt, matching colors and underlines show which words a large language model grouped into a thematic chain, and we used these chains to evaluate topic models on held-out documents.

![PostNauka. Three thematic chains run through a Russian passage about Hamlet in Klingon and machine translation.](docs/images/chains-postnauka-en.svg)

*English translation.* Several books have been translated into Klingon, including *Hamlet*. Klingon also became the only language invented for artistic purposes to earn a place in a working machine translation system.

The LLM assigned *переведено* (“translated”) to Language and philology, *Гамлет* (*Hamlet*) to Culture, and *систему машинного перевода* (“machine translation system”) to Technology.

[Alexander Piperski, PostNauka](https://postnauka.org/longreads/51238) · `51238.txt`

![20 Newsgroups. In a post about Finnish car tax, “cars” belongs to Automobiles, “sold” and “cheap” to Sale and trade, and “car tax” to General politics.](docs/images/chains-20ng-en.svg)

[20 Newsgroups collection](https://huggingface.co/datasets/TopicNet/20-Newsgroups) · `rec.autos.103438`

![BBC News. In a story about an interactive Christmas tree, “Christmas tree” and “Tate Britain” belong to Entertainment, while “text messages” and “Bluetooth” belong to Technology.](docs/images/chains-bbc-en.svg)

[BBC News collection](https://github.com/derekgreene/bbc-datasets) · `bbc_entertainment_001`

## Score your model

Install from the repository root with Python 3.10 or later. Scoring needs only NumPy.

```sh
python -m pip install .
python examples/score_model.py
python examples/score_topics.py
```

Pass **Phi** of shape (vocabulary size, topics) and, for posterior-based measures, **Theta** of shape (topics, documents). Each column is a probability distribution. If float32 rounding affects the column sums, cast the matrix to float64 and divide each column by its sum. Supply the vocabulary in Phi row order and the tokenized fit documents in Theta column order. Keep repetitions and out-of-vocabulary positions. A bag of counts loses distances. From the repository root, compute the model’s posterior-weighted NPMI on the [example data](examples/score_model.py).

```python
from wintra import score_coherence
from examples.score_model import phi, theta, vocabulary, documents

model = score_coherence(phi, vocabulary, documents, theta=theta,
                        metric="weighted_posterior_npmi")
print(model.value)
```

Compute cosine SemantiC and its occurrence-pair support for each topic on the same data.

```python
from wintra import score_coherence
from examples.score_model import phi, theta, vocabulary, documents

scores = score_coherence(phi, vocabulary, documents, theta=theta, metric="semantic_cos")
for topic in scores.topics:
    print(topic.topic_id, topic.value, topic.support_count)
```

Topic IDs default to `topic-0`, `topic-1`, … in matrix order. Supply `topic_ids` for named topics. All topics are specific by default. Pass `background_topic_ids` to exclude those topics from the model mean. Optional `specific_topic_ids` and the background IDs must partition the supplied IDs. Backgrounds still participate in normalization and assignment, and their scores appear in `.topics`. Ties go to the first matrix column.

## Measures and support

| `metric` | Required inputs | Calculation and support | Better |
|---|---|---|---|
| `weighted_posterior_pmi`, `weighted_posterior_ppmi`, `weighted_posterior_npmi` | Phi, Theta, tokens | Mean association of distinct word types at occurrence pairs up to 10 positions apart, weighted by the geometric mean of endpoint topic posteriors. Reports positive-weight occurrences, distinct pairs and effective sample size. | Higher |
| `weighted_phi_pmi`, `weighted_phi_ppmi`, `weighted_phi_npmi` | Phi, tokens | Same associations with endpoint word probabilities from Phi. Requires only Phi and the fit corpus. | Higher |
| `uci_pmi`, `npmi` | Phi, tokens | Top-word PMI and NPMI average over at least two observed type pairs. Each full 10-position window pairs its first token with the following nine. | Higher |
| `umass` | Phi, tokens | Sum of smoothed log conditional document frequencies over ordered top-word pairs. Earlier words need positive document frequency. | Higher |
| `cv` | Phi, tokens | Röder C_v, mean cosine of top-word NPMI context vectors against their sum, using boolean windows of 110 positions (one window per short document). Undefined vectors yield a missing score. | Higher |
| `semantic_cos`, `semantic_l2` | Phi, Theta, tokens | Cosine similarity or Euclidean distance between lexical topic profiles, averaged over word pairs up to nine positions apart assigned to the same topic by their posteriors. | Higher for cosine, lower for L2 |
| `semantic_var` | Phi, Theta, tokens | Mean posterior variance in full 10-position windows containing at least two known tokens. | Lower |
| `published_toplen`, `topicnet_segment_toplen` | Phi, tokens. Theta for published TopLen | Published TopLen averages posterior-defined span lengths. TopicNet needs only Phi and the corpus. It averages lexical-winner cluster sizes within documents and then across documents with hits. | Higher |
| `focon` | Phi, Theta, tokens | Mean posterior drift across adjacent known tokens, computed directly for the whole model. Support counts adjacent pairs. | Lower |

Top-word measures take `top_n` (default 10, from 2 to the vocabulary size) and work without Theta. The article evaluated 10, 20, 50 and 100 separately. Values retain their original sign. For topic-based measures `.value` is the equal-weight mean over **all specific topics**. The result includes `.valid_topic_count` and `.topic_denominator`. If any specific topic lacks support, the mean is `None` (`STRUCTURAL_MISSING`), and the topic rows report their values and reasons. An undefined posterior normalization yields `INVALID`. Malformed matrices or axes raise an exception. FoCon has an empty `.topics` and a model-level `.support_count`.

## Data and reproduction

The study evaluated 168 models, 24 on each of seven corpora. It compared 29 model-level indicators (28 coherence measures and perplexity) and 27 topic-level coherence measures. The research splits for two corpora are included in this repository. [20 Newsgroups](specs/training-20ng-splits.json.gz) · [PostNauka](specs/training-postnauka-splits.json.gz)

The dataset cards describe the texts and labels. [20 Newsgroups](https://huggingface.co/datasets/TopicNet/20-Newsgroups) · [BBC News](https://huggingface.co/datasets/TopicNet/BBC-News) · [PostNauka](https://huggingface.co/datasets/TopicNet/PostNauka) · [RuWiki Good Thematized](https://huggingface.co/datasets/TopicNet/RuWiki-Good-Thematized-2026) · [SciNews](https://huggingface.co/datasets/TopicNet/SciNews) · [Watan-2004](https://huggingface.co/datasets/TopicNet/Watan-2004) · [WOS-11967](https://huggingface.co/datasets/TopicNet/WOS-11967)

For Watan-2004, sign in to Hugging Face and request access for non-commercial research or education. Give your affiliation (or independent researcher status), describe the intended use and acknowledge the conditions. After approval, authenticate with the same account using `huggingface_hub.login()`. Load `load_dataset("TopicNet/Watan-2004", "noow", split="corpus", token=True)`. Join `data/splits.json` and `data/labels.json` by document ID and select the fit documents. Approval does not grant redistribution rights. [Watan-2004 access and loading](https://huggingface.co/datasets/TopicNet/Watan-2004#access-and-loading)

Install optional dependencies with `pip install '.[analysis]'` for analysis or `pip install '.[training]'` for the native model bindings. For the experiment use Python 3.11.15, install the training extra and then run `pip install --no-deps topicnet==0.9.0` in that environment. This uses the pinned bigartm10 bindings with TopicNet. See the commands, data requirements and available reproduction paths in the [reproduction guide](docs/reproduction.md).

For software and data sources, see the [third-party notices](THIRD_PARTY.md).

## Citation

If you use wintra in your research, please cite our [preprint on arXiv](https://arxiv.org/abs/2612.01863). [Citation metadata](CITATION.cff)

```bibtex
@article{zhgutov2026wintra,
    title={Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability},
    author={Zhgutov, Kirill and Alekseev, Vasiliy and Vorontsov, Konstantin},
    journal={arXiv preprint arXiv:2612.01863},
    url={https://arxiv.org/abs/2612.01863},
    year={2026}
}
```
