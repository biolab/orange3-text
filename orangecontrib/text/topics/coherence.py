from typing import List

import numpy as np
import scipy.sparse as sp

EPSILON = 1e-12
# number of non-zero elements after which co-occurrences are summed up
FLUSH_SIZE = 1_000_000
# number of windows of the same document processed at once
CHUNK_SIZE = 1024


def _count_windows(texts, word_index, window_size):
    """
    Count windows in which words (co-)occur.

    Returns
    -------
    Symmetric matrix with the number of windows containing both words (with
    occurrences of single words on the diagonal), and the number of windows.
    """
    n_words = len(word_index)
    counts = sp.csr_matrix((n_words, n_words), dtype=np.int64)
    rows, cols, size, n_windows = [], [], 0, 0

    def flush():
        nonlocal counts, rows, cols, size
        if size:
            row, col = np.concatenate(rows), np.concatenate(cols)
            row -= row[0]
            present = sp.csr_matrix(
                (np.ones(len(row), dtype=np.int64), (row, col)),
                shape=(row[-1] + 1, n_words),
            )
            counts = counts + present.T @ present
        rows, cols, size = [], [], 0

    for text in texts:
        ids = np.array([word_index.get(word, -1) for word in text], dtype=int)
        n_doc_windows = max(len(ids) - window_size + 1, 1)
        for start in range(0, n_doc_windows, CHUNK_SIZE):
            n_chunk = min(CHUNK_SIZE, n_doc_windows - start)
            chunk = ids[start:start + n_chunk + window_size - 1]
            words = np.unique(chunk[chunk >= 0])
            if len(words) == 0:
                continue
            if n_chunk == 1:
                row, col = np.zeros(len(words), dtype=int), words
            else:
                cumulative = np.zeros((len(chunk) + 1, len(words)), dtype=int)
                np.cumsum(chunk[:, None] == words, axis=0, out=cumulative[1:])
                row, col = np.nonzero(
                    cumulative[window_size:] > cumulative[:-window_size]
                )
                col = words[col]
            rows.append(row + n_windows + start)
            cols.append(col)
            size += len(row)
            if size > FLUSH_SIZE:
                flush()
        n_windows += n_doc_windows
    flush()
    return counts, n_windows


def coherence_cv(
    topics: List[List[str]], texts: List[List[str]], window_size: int = 110
) -> float:
    """
    C_v topic coherence: the mean cosine similarity between the vector of
    normalized pointwise mutual informations (NPMI) of each topic word with all
    words of the topic and the sum of these vectors. Probabilities are
    estimated from a sliding window.

    Röder, Both, Hinneburg (2015): Exploring the Space of Topic Coherence
    Measures. https://doi.org/10.1145/2684822.2685324

    Parameters
    ----------
    topics
        The most important words for each topic
    texts
        Tokenized documents
    window_size
        The size of the sliding window

    Returns
    -------
    Coherence averaged over topics; nan if it cannot be computed.
    """
    word_index = {}
    for topic in topics:
        for word in topic:
            word_index.setdefault(word, len(word_index))
    if not word_index:
        return np.nan
    counts, n_windows = _count_windows(texts, word_index, window_size)
    occurrences = counts.diagonal()

    coherences = []
    for topic in topics:
        ids = np.array([word_index[word] for word in topic], dtype=int)
        ids = ids[occurrences[ids] > 0]
        if len(ids) == 0:
            continue
        p = occurrences[ids] / n_windows
        p_both = counts[ids][:, ids].toarray() / n_windows + EPSILON
        npmi = np.log(p_both / np.outer(p, p)) / -np.log(p_both)
        total = npmi.sum(axis=0)
        norms = np.linalg.norm(npmi, axis=1) * np.linalg.norm(total)
        similarities = np.divide(
            npmi @ total, norms, out=np.zeros(len(ids)), where=norms > 0
        )
        coherences.append(similarities.mean())
    return float(np.mean(coherences)) if coherences else np.nan
