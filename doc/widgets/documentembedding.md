Document Embedding
==================

Embeds documents from input corpus into vector space.

**Inputs**

- Corpus: A collection of documents.

**Outputs**

- Corpus: Corpus with new features appended.

- Skipped documents: Documents that could not be embedded (fastText only: documents without any known word).

**Document Embedding** computes a vector (embedding) for each document with a pretrained model. All models run locally on your computer: a model is downloaded on its first use and stored for later use, so the internet connection is needed only for the first use of each model.

![](images/Document-Embedding-stamped.png)

1. Embedders. The table lists the available models with the year of their publication, size (number of parameters), the number of dimensions of embeddings, and the number of tokens to which documents are truncated. A check mark denotes models that are already downloaded. Hover over a model for a description of its intended use.
    - For fastText, select the language of the model and the aggregator, the operation that aggregates word embeddings into a single document vector.
2. Cancel current execution.
3. If *Apply automatically* is checked, changes in parameters are sent automatically. Alternatively press *Apply*.

Embedders
---------

| Embedder | Recommended use |
| --- | --- |
| [Harrier 270M](https://huggingface.co/microsoft/harrier-oss-v1-270m) (default) | General-purpose multilingual embedder (94 languages, including Slovenian). |
| [MiniLM L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Very fast, English only. |
| [E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) | Fast multilingual embedder. |
| [Nomic Embed v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | Long English documents. |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | Established multilingual embedder. |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | High-accuracy multilingual embedder; the slowest. |
| [SPECTER2](https://huggingface.co/allenai/specter2) | Scientific publications: titles and abstracts (English). |
| [Multilingual SBERT](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | Multilingual sentence embedder; the model formerly computed on a server. |
| [fastText](https://fasttext.cc/docs/en/crawl-vectors.html) | Aggregated word vectors of preprocessed tokens. |

All embedders except fastText embed the document text, which is truncated to the number of tokens given in the table; the widget shows a warning with the number of truncated documents. Where a model's authors recommend a prompt (an instruction prepended to the text), the widget uses the one intended for clustering, classification and semantic similarity rather than for search. Embeddings are normalized to unit length.

**fastText** embeds n-grams (tokens), usually produced by the [Preprocess Text](preprocesstext.md) widget. One can see tokens in the [Corpus Viewer](corpusviewer.md) widget by selecting *Show tokens and tags* or in [Word Cloud](wordcloud.md). Each token is embedded with Common Crawl word vectors (E. Grave et al., 2018) and the aggregator combines the vectors into a document vector. The widget uses the 200,000 most frequent words of each language; other tokens are ignored, so fastText will give the best results if the corpus is preprocessed so that n-grams are words.

Examples
--------

In first example, we will inspect how the widget works. Load *book-excerpts.tab* using [Corpus](corpus-widget.md) widget and connect it to **Document Embedding**. Check the output data by connecting **Document Embedding** to **Data Table**. We see additional features that the widget has appended (640 for the default embedder).

![](images/Document-Embedding-Example1.png)

In the second example we will try to predict document category. We will keep working on *book-excerpts.tab* loaded with [Corpus](corpus-widget.md) widget and sent through [Preprocess Text](preprocesstext.md) with default parameters. Connect **Preprocess Text** to **Document Embedding** to obtain features for predictive modelling. Here we chose fastText and set aggregator to Sum.

Connect **Document Embedding** to **Test and Score** and also connect learner of choice to the left side of **Test and Score**. We chose SVM and changed kernel to Linear. **Test and Score** will now compute performance of each learner on the input. We can see that we achieved great results.

Let's now inspect confusion matrix. Connect **Test and Score** to **Confusion Matrix**.
Clicking on *Select Misclassified* will output documents that were misclassified. We can further inspect them by connecting [Corpus Viewer](corpusviewer.md) to **Confusion Matrix**.

![](images/Document-Embedding-Example2.png)

References
----------

E. Grave, P. Bojanowski, P. Gupta, A. Joulin, T. Mikolov. "Learning Word Vectors for 157 Languages." *Proceedings of the International Conference on Language Resources and Evaluation*, 2018.
