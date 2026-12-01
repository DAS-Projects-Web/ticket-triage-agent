"""Hybrid search with no vector database: keyword search (BM25) plus optional embeddings.

* Keyword search always works, even with no embedding model, and is good at exact terms
  (error codes, product names, "2FA").
* Embeddings, when a model is available, find matches that use different words
  ("money back" vs "refund").
* The two rankings are merged with reciprocal rank fusion (RRF), a simple, robust way to
  combine ranked lists without having to compare their raw scores.

Each hit carries a `score` used for the "is anything relevant?" gate: cosine similarity when
embeddings are on, otherwise a 0-1 keyword match strength (squashed BM25).
"""
import math
import re
from collections import Counter

STOPWORDS = set("""a about above after again all am an and any are as at be because been before being
below between both but by can could did do does doing don down during each few for from further had has
have having he her here hers him his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours out over own same she should so some such than that
the their them then there these they this those through to too under until up very was we were what
when where which while who whom why will with would you your yours hi hello hey thanks thank please
help get got im ive id dont cant wont its yes also really still since keep keeps one two any every
need want like know way back go going make made see use using new just""".split())


def stem(w):
    """A tiny stemmer so 'syncing', 'synced' and 'syncs' all match 'sync'. Deliberately conservative."""
    if len(w) <= 4:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    elif w.endswith(("sses", "xes", "ches", "shes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("e") and len(w) > 4:  # so 'delete' and 'deleted' both become 'delet'
        w = w[:-1]
    return w


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    out = []
    for w in words:
        if w in STOPWORDS or len(w) < 2:
            continue
        out.append(stem(w))
    return out


class KeywordIndex:
    """Okapi BM25 over a list of texts."""

    def __init__(self, texts, k1=1.4, b=0.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.max_idf = math.log(1 + (n + 0.5) / 0.5)
        self.k1, self.b = k1, b

    def scores(self, query):
        q = set(tokenize(query))
        out = []
        for d, ln in zip(self.docs, self.lens):
            s = 0.0
            for w in q:
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out

    @staticmethod
    def strength(bm25_score, half=6.0):
        """Squash a raw BM25 score into 0-1 ("keyword match strength"). A score of `half` maps to 0.5.
        Raw BM25 grows with how many rare query words a chunk shares, so a ticket that no article
        covers scores low even when it shares a common word or two."""
        return bm25_score / (bm25_score + half) if bm25_score > 0 else 0.0


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-9)


def hybrid_search(query, chunks, keyword_index, query_vector=None, k=3, rrf_k=60):
    """Return the top-k chunks (dicts, without vectors) with `score`, `keyword_score`, `semantic_score`."""
    kw = keyword_index.scores(query)
    kw_rank = sorted(range(len(chunks)), key=lambda i: kw[i], reverse=True)
    fused = Counter()
    for r, i in enumerate(kw_rank):
        if kw[i] > 0:
            fused[i] += 1 / (rrf_k + r)
    sem = None
    if query_vector is not None:
        sem = [cosine(query_vector, c["vector"]) for c in chunks]
        for r, i in enumerate(sorted(range(len(chunks)), key=lambda i: sem[i], reverse=True)):
            fused[i] += 1 / (rrf_k + r)
    order = [i for i, _ in fused.most_common()] or kw_rank
    hits = []
    for i in order[:k]:
        hit = {key: v for key, v in chunks[i].items() if key != "vector"}
        hit["keyword_score"] = round(keyword_index.strength(kw[i]), 3)
        hit["semantic_score"] = round(sem[i], 3) if sem else None
        hit["score"] = hit["semantic_score"] if sem else hit["keyword_score"]
        hits.append(hit)
    return hits
