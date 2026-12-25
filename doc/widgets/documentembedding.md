Document Embedding
==================

Embeds documents from input corpus into vector space.

**Inputs**

- Corpus: A collection of documents.

**Outputs**

- Corpus: Corpus with new features appended.

- Skipped documents: Documents that could not be embedded (fastText and Numberbatch only: documents without any known word).

**Document Embedding** computes a vector (embedding) for each document with a pretrained model. All models run locally on your computer: a model is downloaded on its first use and stored for later use, so the internet connection is needed only for the first use of each model.

![](images/Document-Embedding-stamped.png)

1. Embedders. The table lists the available models with the year of their publication, size (number of parameters), the number of dimensions of embeddings, and the number of tokens to which documents are truncated. A check mark denotes models that are already downloaded; hover over its column to see the size of the download for others. Click a column header to sort the table; the third click restores the original order. Hover over a model for a description of its intended use. The widget shows a warning if a model intended for English is used on a corpus in another language.
2. Settings of particular embedders; those that the selected embedder does not use are disabled.
    - *Instruction* tells the model what kind of similarity matters (see [below](#instructions)).
    - *Max. tokens* is the number of tokens (word pieces) to which documents are truncated. Embedding time is proportional to it. In our tests on news articles, 512 tokens (the default) gave as good results as whole articles. Choose *Maximum* to use as many as the model can take.
    - For fastText and Numberbatch, select the *Language* of the model and the *Aggregator*, the operation that aggregates word embeddings into a single document vector.
3. If *Hide embedding attributes* is checked, embeddings are not shown in, for instance, **Data Table**.
4. If *Commit Automatically* is checked, changes in parameters are sent automatically. Alternatively press *Commit*.
5. Cancel current execution.

Embedders
---------

| Embedder | Recommended use |
| --- | --- |
| [E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) (default) | Fast multilingual embedder. |
| [Harrier 270M](https://huggingface.co/microsoft/harrier-oss-v1-270m) | General-purpose multilingual embedder (94 languages, including Slovenian). |
| [MiniLM L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Very fast, English only. |
| [Potion 8M](https://huggingface.co/minishlab/potion-base-8M) | By far the fastest and smallest, suitable for large collections; less accurate. English only. |
| [Nomic Embed v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | Long English documents. |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | Established multilingual embedder. |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | High-accuracy multilingual embedder; the slowest. |
| [SPECTER2](https://huggingface.co/allenai/specter2) | Scientific publications: titles and abstracts (English). |
| [Multilingual SBERT](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | Multilingual sentence embedder; the model formerly computed on a server. |
| [fastText](https://fasttext.cc/docs/en/crawl-vectors.html) | Aggregated word vectors of preprocessed tokens. |
| [Numberbatch](https://github.com/commonsense/conceptnet-numberbatch) | Aggregated word vectors that include knowledge from ConceptNet; good for finding related words. |

All embedders except fastText and Numberbatch embed the document text, which is truncated to the number of tokens set with *Max. tokens* or to the maximum of the model given in the table, whichever is lower; the widget shows a warning with the number of truncated documents. Embeddings are normalized to unit length.

To keep downloads small, weights of all models are stored with 4 bits. The effect on results is negligible: in our tests, the area under the ROC curve for predicting document categories changed by at most 0.01.

**Potion** averages stored vectors of word pieces instead of running a neural network, so it embeds thousands of documents in seconds. It uses the whole text, but it ignores the order of words.

**fastText** embeds n-grams (tokens), usually produced by the [Preprocess Text](preprocesstext.md) widget. One can see tokens in the [Corpus Viewer](corpusviewer.md) widget by selecting *Show tokens and tags* or in [Word Cloud](wordcloud.md). Each token is embedded with Common Crawl word vectors (E. Grave et al., 2018) and the aggregator combines the vectors into a document vector. The widget uses the 200,000 most frequent words of each language; other tokens are ignored, so fastText will give the best results if the corpus is preprocessed so that n-grams are words.

**Numberbatch** (R. Speer et al., 2017) works in the same way, but its word vectors combine word co-occurrence with ConceptNet, a graph of general knowledge. Only single words are included. It does not support Bengali, Nepali and Tajik. Numberbatch was developed by Luminoso Technologies, Inc., and is available under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.

Instructions
------------

Some models can follow an instruction that is added before each document. By default, Harrier and Qwen3 get only the document; their authors recommend instructions for search queries, but not for the documents that are searched. With the instruction *Similar meaning*, Harrier embeds the word *relax* as

    Instruct: Retrieve semantically similar text
    Query: relax

The instruction affects which documents are similar. It may help when grouping documents by their topic, or when embedding single words to find related things (*relax* and *sofa*). It can also make results worse, so compare them with those without an instruction.

| Embedder | Instructions |
| --- | --- |
| Harrier, Qwen3 | None (default) or any. Choose *Similar meaning*, *Topic* or *Associated words*, or write your own, preferably in English. |
| Nomic Embed | *Clustering* or *Classification*. |
| E5 Small | Always uses *query*, which its authors recommend for comparing texts. |
| Others | None; they were trained without instructions. |

Workflows saved with versions of the add-on in which the instruction could not be chosen keep using *Similar meaning* with Harrier and Qwen3, and as many tokens as the model can take.

Embeddings computed with different instructions are not comparable. To embed new data in the same way, use **Apply Domain**, with the output of **Document Embedding** as the template data.

Examples
--------

In first example, we will inspect how the widget works. Load *book-excerpts.tab* using [Corpus](corpus-widget.md) widget and connect it to **Document Embedding**. Check the output data by connecting **Document Embedding** to **Data Table**. We see additional features that the widget has appended (384 for the default embedder).

![](images/Document-Embedding-Example1.png)

In the second example we will try to predict document category. We will keep working on *book-excerpts.tab* loaded with [Corpus](corpus-widget.md) widget and sent through [Preprocess Text](preprocesstext.md) with default parameters. Connect **Preprocess Text** to **Document Embedding** to obtain features for predictive modelling. Here we chose fastText and set aggregator to Sum.

Connect **Document Embedding** to **Test and Score** and also connect learner of choice to the left side of **Test and Score**. We chose SVM and changed kernel to Linear. **Test and Score** will now compute performance of each learner on the input. We can see that we achieved great results.

Let's now inspect confusion matrix. Connect **Test and Score** to **Confusion Matrix**.
Clicking on *Select Misclassified* will output documents that were misclassified. We can further inspect them by connecting [Corpus Viewer](corpusviewer.md) to **Confusion Matrix**.

![](images/Document-Embedding-Example2.png)

References
----------

E. Grave, P. Bojanowski, P. Gupta, A. Joulin, T. Mikolov. "Learning Word Vectors for 157 Languages." *Proceedings of the International Conference on Language Resources and Evaluation*, 2018.

R. Speer, J. Chin, C. Havasi. "ConceptNet 5.5: An Open Multilingual Graph of General Knowledge." *Proceedings of AAAI*, 2017.
