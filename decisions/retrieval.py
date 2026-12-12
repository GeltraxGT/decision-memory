"""Hybrid BM25 + TF-IDF retrieval over decision records.

Shared semantics (see CONTRACT.md): lowercase alphanumeric tokenisation,
stopword removal, light suffix stemming, field-weighted term frequencies
(title x3, decision x2, rationale/alternatives/evidence x1), and a
normalised sum of BM25 and TF-IDF cosine scores in the range [0, 1].

Normalisation note: BM25 is divided by its theoretical maximum for the
query (sum of ``idf * (k1 + 1)`` over query terms) rather than by the best
document's score. Max-normalising would give the top document a BM25
component of 1.0 whenever *any* term overlaps, which would make an absolute
relevance floor meaningless. The theoretical-max normalisation keeps weak
partial matches scoring low, so ``answer`` can honestly say "no record".
"""

import math
import re
from collections import Counter

__all__ = ["STOPWORDS", "tokenize", "stem", "Retriever"]

# Negation words ("not", "no", "never") are deliberately NOT stopwords:
# "why not Postgres?" is a meaningful decision question.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by can could did do does doing
    down during each few for from further had has have having he her here
    hers herself him himself his how i if in into is it its itself just me
    more most my of off on once only or other our ours out over own same she
    should so some such than that the their theirs them themselves then
    there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your
    yours yourself
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Field weights applied to term frequencies.
FIELD_WEIGHTS = {
    "title": 3,
    "decision": 2,
    "rationale": 1,
    "alternatives": 1,
    "evidence": 1,
}

_BM25_K1 = 1.5
_BM25_B = 0.75


def stem(word):
    """Light suffix stemming: strip -ing / -ed / -es / -s when safe.

    Examples: running -> run, merged -> merg, merging -> merg,
    classes -> class, choices -> choice, decisions -> decision.
    Short words are left alone so e.g. "uses" -> "use", not "us".
    """
    if len(word) > 5 and word.endswith("ing"):
        return _undouble(word[:-3])
    if len(word) > 4 and word.endswith("ed"):
        return _undouble(word[:-2])
    if len(word) > 4 and word.endswith("es"):
        # -es only after a sibilant (classes, boxes, watches); otherwise
        # the final -s rule below handles it (choices -> choice).
        if word[-3] in "sxz" or word.endswith(("ches", "shes")):
            return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _undouble(base):
    """running -> runn -> run; stopped -> stopp -> stop."""
    if len(base) >= 2 and base[-1] == base[-2] and base[-1] not in "aeiou":
        return base[:-1]
    return base


def tokenize(text):
    """Tokenise text into stemmed, stopword-free lowercase terms.

    Non-string input yields an empty list. Single-character tokens are
    dropped (they carry no retrieval signal here).
    """
    if not isinstance(text, str):
        return []
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if len(raw) < 2 or raw in STOPWORDS:
            continue
        tokens.append(stem(raw))
    return tokens


def _field_texts(decision):
    """Yield (field_name, text) pairs that participate in retrieval."""
    yield "title", decision.get("title") or ""
    yield "decision", decision.get("decision") or ""
    yield "rationale", decision.get("rationale") or ""
    alternatives = decision.get("alternatives") or []
    if isinstance(alternatives, str):
        alternatives = [alternatives]
    for alternative in alternatives:
        if isinstance(alternative, str):
            yield "alternatives", alternative
    evidence = decision.get("evidence") or []
    if isinstance(evidence, dict):
        evidence = [evidence]
    for item in evidence:
        if isinstance(item, dict):
            quote = item.get("quote")
            if isinstance(quote, str):
                yield "evidence", quote
        elif isinstance(item, str):
            yield "evidence", item


class Retriever:
    """Hybrid BM25 + TF-IDF cosine search over a list of decision dicts."""

    def __init__(self, decisions):
        self.decisions = [d for d in (decisions or []) if isinstance(d, dict)]
        self._weighted_tf = []  # per-doc Counter of weighted term frequencies
        self._doc_lengths = []
        document_frequency = Counter()
        for decision in self.decisions:
            weighted = Counter()
            for field, text in _field_texts(decision):
                weight = FIELD_WEIGHTS[field]
                for token in tokenize(text):
                    weighted[token] += weight
            self._weighted_tf.append(weighted)
            self._doc_lengths.append(sum(weighted.values()))
            for token in weighted:
                document_frequency[token] += 1
        self._df = document_frequency
        self.vocabulary = frozenset(document_frequency)
        count = len(self.decisions)
        self._avg_length = (
            sum(self._doc_lengths) / count if count else 0.0
        ) or 1.0
        # BM25 idf (Robertson) and smoothed TF-IDF idf.
        self._bm25_idf = {
            term: math.log(1.0 + (count - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }
        self._tfidf_idf = {
            term: math.log((count + 1.0) / (df + 1.0)) + 1.0
            for term, df in document_frequency.items()
        }
        # Precompute TF-IDF document vectors and their norms.
        self._doc_vectors = []
        self._doc_norms = []
        for weighted in self._weighted_tf:
            vector = {
                term: tf * self._tfidf_idf[term]
                for term, tf in weighted.items()
            }
            self._doc_vectors.append(vector)
            self._doc_norms.append(
                math.sqrt(sum(value * value for value in vector.values()))
            )

    def __len__(self):
        return len(self.decisions)

    def has_overlap(self, query):
        """True if any query term appears anywhere in the corpus."""
        return any(token in self.vocabulary for token in tokenize(query))

    def search(self, query, top=5):
        """Return [(decision, score), ...] best first, score in [0, 1].

        Only documents with a positive score are returned. Ties break
        deterministically by date, then id (both ascending).
        """
        if top is None or top <= 0 or not self.decisions:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_tf = Counter(query_tokens)
        # Terms absent from the corpus still count towards the BM25
        # normaliser (with df=0 idf) and the query vector norm, so a query
        # that mostly misses the corpus scores low overall.
        count = len(self.decisions)
        unseen_bm25_idf = math.log(1.0 + (count + 0.5) / 0.5)
        unseen_tfidf_idf = math.log(count + 1.0) + 1.0

        bm25_max = 0.0
        query_vector = {}
        for term, tf in query_tf.items():
            bm25_max += self._bm25_idf.get(term, unseen_bm25_idf) * (
                _BM25_K1 + 1.0
            )
            query_vector[term] = tf * self._tfidf_idf.get(
                term, unseen_tfidf_idf
            )
        query_norm = math.sqrt(
            sum(value * value for value in query_vector.values())
        )
        if bm25_max <= 0 or query_norm <= 0:
            return []

        scored = []
        for index, decision in enumerate(self.decisions):
            weighted = self._weighted_tf[index]
            if not weighted:
                continue
            length_norm = 1.0 - _BM25_B + _BM25_B * (
                self._doc_lengths[index] / self._avg_length
            )
            bm25 = 0.0
            dot = 0.0
            doc_vector = self._doc_vectors[index]
            for term in query_tf:
                tf = weighted.get(term, 0)
                if not tf:
                    continue
                bm25 += self._bm25_idf[term] * (
                    tf * (_BM25_K1 + 1.0)
                    / (tf + _BM25_K1 * length_norm)
                )
                dot += query_vector[term] * doc_vector[term]
            if bm25 <= 0:
                continue
            bm25_normalised = bm25 / bm25_max
            doc_norm = self._doc_norms[index]
            cosine = dot / (query_norm * doc_norm) if doc_norm else 0.0
            score = 0.5 * bm25_normalised + 0.5 * cosine
            if score > 0:
                scored.append((decision, score))

        scored.sort(
            key=lambda item: (
                -item[1],
                str(item[0].get("date") or ""),
                str(item[0].get("id") or ""),
            )
        )
        return scored[:top]
