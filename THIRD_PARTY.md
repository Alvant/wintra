# Sources and reuse

The MIT license in this repository covers the contributors’ code. For the software and research that informed the implementations, please credit the following sources.

- SemantiC, TopLen and FoCon follow the definitions of Vasiliy Alekseev, Victor Bulatov and Konstantin Vorontsov. The segment-based TopLen variant follows TopicNet. [Dialogue paper](https://dialogue-conf.org/media/4281/alekseevva.pdf) · [TopicNet implementation and MIT license](https://github.com/machine-intelligence-laboratory/TopicNet)
- The weighted measures build on the experiments of Kirill Zhgutov and colleagues. The top-word measures use PMI and NPMI, Mimno et al.’s document coherence and Röder et al.’s indirect cosine measure. [Earlier code and MIT license](https://github.com/intsystems/2024-Project-148) · [Newman et al.](https://aclanthology.org/N10-1012/) · [Mimno et al.](https://aclanthology.org/D11-1024/) · [Röder et al.](https://doi.org/10.1145/2684822.2685324)
- Training uses BigARTM and TopicNet. The external-Phi regularizer follows the OptimalNumberOfTopics implementation. [BigARTM and its license](https://github.com/bigartm/bigartm) · [TopicNet license](https://github.com/machine-intelligence-laboratory/TopicNet/blob/master/LICENSE.txt) · [OptimalNumberOfTopics and its MIT license](https://github.com/Alvant/OptimalNumberOfTopics)

TopicNet is copyright © 2019 Machine Intelligence Laboratory. OptimalNumberOfTopics is copyright © 2020 Machine Intelligence Laboratory. The earlier weighted-coherence project is copyright © 2022 Intelligent Systems, Phystech.edu. Their MIT copyright notices and permission terms apply to reused code. [MIT permission terms](LICENSE)

## Text and corpus materials

The release archive contains document identifiers, annotation positions, labels and numerical outputs. Obtain text from the corpus distributors. The six worked examples identify the original publications, document IDs and positions alongside the quoted words. [Sources for the examples](docs/examples.md)

| Corpus | Source and terms |
|---|---|
| PostNauka | PostNauka reserves rights in its articles. The TopicNet distribution has separate software terms. [Corpus card](https://huggingface.co/datasets/TopicNet/PostNauka) · [Publisher](https://postnauka.org/about) |
| 20 Newsgroups | Cite the 20 Newsgroups collection and its by-date split. Individual messages are attributed to their respective authors. [Corpus card](https://huggingface.co/datasets/TopicNet/20-Newsgroups) · [Ken Lang and Jason Rennie’s collection](http://qwone.com/~jason/20Newsgroups/) |
| Watan-2004 | Mourad Abbas compiled the newspaper corpus. Access is by request for non-commercial research or education. Redistribution rights for articles remain unresolved. [Access and source notices](https://huggingface.co/datasets/TopicNet/Watan-2004) |
| BBC News | BBC holds copyright in the articles. Derek Greene and Pádraig Cunningham provide the collection for non-commercial research. [Compiler’s notice](https://github.com/derekgreene/bbc-datasets) · [Corpus card](https://huggingface.co/datasets/TopicNet/BBC-News) |
| SciNews | Liu et al.’s release lists CC BY 4.0 and has access conditions for non-commercial academic research or education. Individual articles may have additional rights holders. [Original card](https://huggingface.co/datasets/dongqi-me/SciNews) · [TopicNet preparation](https://huggingface.co/datasets/TopicNet/SciNews) |
| WOS-11967 | Cite Kowsari et al., *HDLTex* (2017). The Mendeley release v6 declares CC BY 4.0. Preserve its copyright and permission notice for copies or substantial portions. Check the rights in individual abstracts. [Release](https://doi.org/10.17632/9rw3vkcfy4.6) · [Source notice](https://huggingface.co/datasets/TopicNet/WOS-11967/blob/main/SOURCE_README.txt) |
| RWGT-2026 | The paragraph from «Планеризм», the annotated illustration and the article text are by Russian Wikipedia contributors, under CC BY-SA 4.0. The annotations add class colours and underlining. Credit the contributors and link the revision and license when reusing the adaptation. [Revision 152916092](https://ru.wikipedia.org/w/index.php?oldid=152916092) · [Edit history](https://ru.wikipedia.org/w/index.php?curid=1026527&action=history) · [License](https://creativecommons.org/licenses/by-sa/4.0/) · [Corpus card](https://huggingface.co/datasets/TopicNet/RuWiki-Good-Thematized-2026) |
