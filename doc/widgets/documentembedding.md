Document Embedding
==================

Represents documents with numeric vectors that capture their meaning.

**Inputs**

- Corpus: A collection of documents.

**Outputs**

- Corpus: Corpus with new features appended.

- Skipped documents: Documents that could not be embedded (fastText and Numberbatch only: documents without any known word).

**Document Embedding** represents each document with a vector of numbers, called an embedding. Documents with similar meaning get similar vectors, even if they use different words. Embeddings can be used in other widgets as any other numeric features, for instance to cluster documents, show them on a map, predict their categories, or find similar documents.

Embeddings are computed by pretrained models that run on your computer; documents are not sent anywhere. The internet connection is needed only for the first use of each model, when the widget downloads it.

![](images/Document-Embedding-stamped.png)

1. Embedders: the available models with the year of publication, size (number of parameters), number of dimensions of embeddings, the largest number of tokens (word pieces) the model can take, and typical use. A check mark denotes models that are already downloaded. Hover over a model for its description, and click a column header to sort the table.
2. Settings of the selected embedder; those that it does not use are disabled.
    - *Instruction* tells the model what kind of similarity matters (see [Instructions](#instructions)).
    - *Max. tokens*: longer documents are truncated to this number of tokens. Lower values make embedding of long documents faster. *Maximum* uses as many tokens as the model can take.
    - *Language* and *Aggregator* are used by fastText and Numberbatch: the language of word vectors, and the operation that combines vectors of words into a vector of the document.
3. If *Hide embedding attributes* is checked, embeddings are omitted from lists of variables in other widgets, such as **Box Plot**, where hundreds of them would be in the way. They are still shown in **Data Table** and used in computation, for instance of distances or predictive models.
4. If *Commit Automatically* is checked, changes are communicated automatically. Alternatively, press *Commit*.
5. Cancel the embedding.

The widget warns you when some documents were truncated or skipped, and when a model for English is used on a corpus in another language.

Choosing an embedder
--------------------

Start with **E5 Small**, the default: it is fast and supports many languages. Consider another embedder in the following cases.

- For better quality, use **Harrier 270M**. It is multilingual, too, but slower.
- For very large collections in English, use **Potion 8M**, which embeds thousands of documents in seconds.
- For scientific papers in English, use **SPECTER2** on titles and abstracts.
- For long documents in English, use **Nomic Embed v1.5** with a higher *Max. tokens*.
- For lists of single words, use **fastText** or **Numberbatch**. Numberbatch is particularly good at finding related words.

When documents have categories, you can compare embedders by how well the categories can be predicted in **Test and Score**.

| Embedder | Languages | Description |
| --- | --- | --- |
| [E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) | multilingual | Fast, general purpose; the default. |
| [Harrier 270M](https://huggingface.co/microsoft/harrier-oss-v1-270m) | multilingual | General purpose; can follow instructions. |
| [MiniLM L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | English | Very fast; for short texts. |
| [Potion 8M](https://huggingface.co/minishlab/potion-base-8M) | English | The fastest and the smallest; less accurate, ignores the order of words. |
| [Nomic Embed v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | English | Long documents. |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | multilingual | Established and accurate; large and slow. |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | multilingual | Accurate; can follow instructions; the slowest. |
| [SPECTER2](https://huggingface.co/allenai/specter2) | English | Titles and abstracts of scientific publications. |
| [Multilingual SBERT](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | multilingual | Sentences and short texts; used in earlier versions of the widget. |
| [fastText](https://fasttext.cc/docs/en/crawl-vectors.html) | one model per language | Combines vectors of words. |
| [Numberbatch](https://github.com/commonsense/conceptnet-numberbatch) | one model per language | Combines vectors of words that include general knowledge; good for finding related words. |

**fastText** and **Numberbatch** differ from the others: they embed individual words and combine them into a vector of the document. Words are tokens produced by [Preprocess Text](preprocesstext.md), so preprocessing affects the results. For the other embedders, it does not: they always embed the original text. Choose the language of the corpus in *Language*. Documents without any known word are sent to the output *Skipped documents*.

Instructions
------------

Harrier and Qwen3 can follow an instruction, which is added before each document. Use it to tell the model what kind of similarity you are interested in. For example, with the instruction *Similar meaning*, Harrier embeds the word *relax* as

    Instruct: Retrieve semantically similar text
    Query: relax

An instruction may help when grouping documents by topic, or when looking for related things, such as *relax* and *sofa*. It can also make results worse, so compare the results with those obtained without an instruction.

| Embedder | Instructions |
| --- | --- |
| Harrier, Qwen3 | None (default), *Similar meaning*, *Topic*, *Associated words*, or your own, preferably in English |
| Nomic Embed | *Clustering* or *Classification* |
| E5 Small | Always *query*, as recommended by its authors for comparing texts |
| Others | None |

Embeddings computed with different instructions are not comparable. To embed new data in the same way, use **Apply Domain** with the output of **Document Embedding** as the template data.

Examples
--------

The examples below show what the widget outputs, how to use embeddings for predicting categories and choosing an embedder, how to find related words across two data sets, and how to draw a map of documents.

### Inspecting the embedding

We first look at what the widget outputs. The [Corpus](corpus-widget.md) widget already comes with a few simple example data sets. Load *book-excerpts.tab*, which contains 140 excerpts from books for children and for adults, and connect **Corpus** to **Document Embedding**. Here we chose Multilingual SBERT. To check the output, connect **Document Embedding** to **Data Table**.

![](images/Document-Embedding-Example1.png)

The widget appends the embedding to the original data: columns *Dim1*, *Dim2* and so on. Their number depends on the embedder and is given in the column *Dims*. Multilingual SBERT represents each document with a vector of 384 numbers, regardless of the length of the document. Individual numbers have no meaning by themselves; what matters is that documents with similar content have similar vectors.

The widget also warns that all 140 documents were truncated to 128 tokens. This is the most that Multilingual SBERT can take, about 100 words, while the excerpts have about 900 words on average. The embeddings thus represent only the beginning of each excerpt. This is often enough to recognize the topic of a document. To use more of the text, choose an embedder with a larger value in the column *Max tokens*, such as Harrier 270M, and increase *Max. tokens* below the table, or use Potion 8M, which always embeds the whole document.

### Predicting categories and comparing embedders

Embeddings can serve as features for predicting categories of documents, and the accuracy of predictions tells us which embedder suits the data best. The data comes from the **Datasets** widget, which offers data sets from an online repository. Choose *Household Words with Categories*, a list of 250 English words, such as names of furniture and kitchen tools, in five categories. Connect **Datasets** to [Corpus](corpus-widget.md). Here, **Corpus** does not load any data; it only defines which features contain the text to process. This data set has a single text feature, *words*, which is already under *Used text features*.

In **Document Embedding**, choose fastText with *English* as the language and *Mean* as the aggregator. Connect its output and **Logistic Regression** to **Test and Score**.

![](images/Document-Embedding-Example2.png)

In 5-fold cross-validation, logistic regression assigns about 80% of the words to the correct category (CA 0.796, AUC 0.959). Always predicting the largest category would be correct for only 26% of them. To see which categories are confused with each other, connect **Test and Score** to **Confusion Matrix**.

To compare embedders, choose another one in **Document Embedding** and observe how the scores change. On this data, we obtained the following results:

| Embedder | AUC | CA |
| --- | --- | --- |
| Numberbatch | 0.97 | 0.83 |
| fastText | 0.96 | 0.80 |
| Potion 8M | 0.93 | 0.69 |
| MiniLM L6 | 0.92 | 0.72 |
| Harrier 270M | 0.90 | 0.63 |
| Multilingual SBERT | 0.90 | 0.68 |
| E5 Small | 0.82 | 0.41 |

fastText and Numberbatch, the two embedders built from vectors of words, excel when documents are single words. The other embedders are designed for sentences and longer texts, where the context helps them to determine the meaning; a single word provides none. For such texts, they are usually the better choice.

### Finding related words

Which household objects are associated with *relax*? To answer such questions, we embed two data sets, objects and activities, and look for the objects whose embeddings are the closest to that of the chosen activity.

![](images/Document-Embedding-Example3.png)

The objects are again from *Household Words with Categories*, passed through [Corpus](corpus-widget.md) to **Document Embedding**. Here we chose Harrier 270M with the instruction *Associated words*, since we are looking for related things rather than for words with the same meaning.

The activities come from another data set in **Datasets**, *Household Activities*, with 30 verbs such as *bake*, *relax* and *sweep*. Load it with a second **Datasets** widget and pass it through a second **Corpus**.

Embeddings can be compared only if they were computed in the same way. Instead of adding another **Document Embedding** and keeping its settings the same, use **Apply Domain**. Connect the output of **Document Embedding** to its input *Template Data*, and the activities to its input *Data*. **Apply Domain** then embeds the activities with the same embedder and instruction as the objects. If you change the embedder, the activities are embedded anew, too.

Connect **Apply Domain** to [Corpus Viewer](corpusviewer.md), in which we select an activity. **Neighbors** needs two inputs: connect **Document Embedding** to *Data*, the objects to search through, and **Corpus Viewer** to *Reference*, the selected activity. In **Neighbors**, set the distance to *Cosine* and the number of neighbors to 3. Another **Corpus Viewer** shows the result: the objects closest to *relax* are *Bed*, *Pillow* and *Armchair*. The smaller the *distance*, the stronger the association.

Select other activities to explore their neighbors, or change the embedder. With fastText, for instance, the objects closest to *relax* are *Hammock*, *Patio* and *Sofa*.

### Mapping scientific papers

Embeddings can also be used to draw a map in which documents with similar content lie close together. In **Datasets**, choose *arXiv Abstracts from Six Research Fields*, with 1,020 papers from 2024, 170 from each field. Pass the data through [Corpus](corpus-widget.md) to **Document Embedding**, and connect it to **t-SNE**. Here we chose Potion 8M, the smallest and the fastest embedder, which embeds all the abstracts in less than a second.

![](images/Document-Embedding-Example4.png)

The embedder knows nothing about the research fields, which are used only to color the points, yet papers from the same field are grouped together. Number theory and astrophysics of galaxies are clearly separated from the rest. Computation and language lies next to computer vision, which makes sense, as both fields rely on machine learning.

This data set is great for comparing embedders. Choose another one and see how the map changes. As the papers are labeled with fields, we can also measure the differences, just like with household words: connect **Document Embedding** and **Logistic Regression** to **Test and Score**. With 5-fold cross-validation and *Max. tokens* set to 512, we obtained the following results:

| Embedder | AUC | CA |
| --- | --- | --- |
| SPECTER2 | 0.998 | 0.97 |
| MiniLM L6 | 0.998 | 0.97 |
| E5 Small | 0.996 | 0.96 |
| Potion 8M | 0.991 | 0.92 |
| Multilingual SBERT | 0.991 | 0.91 |
| fastText | 0.902 | 0.69 |

The order is quite different from that for household words. fastText, among the best on single words, is the least accurate here, while E5 Small, the least accurate there, does very well. The best embedder thus depends on the data, so it pays to compare several.

Technical details
-----------------

- **Truncation.** Embedding time is proportional to the number of tokens. In our tests on news articles, 512 tokens (the default) gave as good results as whole articles. If the model can take fewer tokens than set in *Max. tokens*, the limit of the model is used. Potion, fastText and Numberbatch always use the whole document.
- **Size of models.** To keep downloads small, the weights are stored with 4 bits. In our tests, the area under the ROC curve for predicting document categories changed by at most 0.01.
- **Normalization.** Embeddings are normalized to unit length, except for fastText and Numberbatch.
- **fastText** uses Common Crawl word vectors (Grave et al., 2018) for the 200,000 most frequent words of each language.
- **Numberbatch** (Speer et al., 2017) combines word co-occurrence with ConceptNet, a graph of general knowledge. Only single words are included. It does not support Bengali, Nepali and Tajik. Numberbatch was developed by Luminoso Technologies, Inc., and is available under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.
- **Older workflows.** Workflows saved before instructions could be chosen keep using *Similar meaning* with Harrier and Qwen3, and as many tokens as the model can take.

References
----------

The embedders are described in the following publications. Harrier has no publication that we know of; see its [model page](https://huggingface.co/microsoft/harrier-oss-v1-270m).

- **E5 Small**: L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, F. Wei. "[Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672)." arXiv:2402.05672, 2024.
- **MiniLM L6**: W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, M. Zhou. "[MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957)." arXiv:2002.10957, 2020.
- **Potion 8M**: S. Tulkens, T. van Dongen. "[Model2Vec: Fast State-of-the-Art Static Embeddings](https://github.com/MinishLab/model2vec)." Zenodo, 2024.
- **Nomic Embed v1.5**: Z. Nussbaum, J. X. Morris, B. Duderstadt, A. Mulyar. "[Nomic Embed: Training a Reproducible Long Context Text Embedder](https://arxiv.org/abs/2402.01613)." arXiv:2402.01613, 2024.
- **BGE-M3**: J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, Z. Liu. "[M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation](https://arxiv.org/abs/2402.03216)." arXiv:2402.03216, 2024.
- **Qwen3 0.6B**: Y. Zhang, M. Li, D. Long, et al. "[Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176)." arXiv:2506.05176, 2025.
- **SPECTER2**: A. Singh, M. D'Arcy, A. Cohan, D. Downey, S. Feldman. "[SciRepEval: A Multi-Format Benchmark for Scientific Document Representations](https://arxiv.org/abs/2211.13308)." *Proceedings of EMNLP*, 2023.
- **Multilingual SBERT**: N. Reimers, I. Gurevych. "[Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation](https://arxiv.org/abs/2004.09813)." *Proceedings of EMNLP*, 2020.
- **fastText**: E. Grave, P. Bojanowski, P. Gupta, A. Joulin, T. Mikolov. "[Learning Word Vectors for 157 Languages](https://arxiv.org/abs/1802.06893)." *Proceedings of LREC*, 2018.
- **Numberbatch**: R. Speer, J. Chin, C. Havasi. "[ConceptNet 5.5: An Open Multilingual Graph of General Knowledge](https://arxiv.org/abs/1612.03975)." *Proceedings of AAAI*, 2017.
