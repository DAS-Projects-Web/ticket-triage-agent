"""Help-article knowledge base: load, chunk, (optionally) embed, and search."""
import hashlib
import json
import re
from pathlib import Path

import config
from llm import embed
from retrieval import KeywordIndex, hybrid_search


def load_articles(kb_dir=None):
    """Each article is a .md file that starts with 'id: KB-001' and 'title: ...' lines. Articles that say a
    person must handle some cases add 'handoff: <description>' and 'handoff_if: <regex on the ticket text>'."""
    articles = []
    for path in sorted(Path(kb_dir or config.KB_DIR).glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        meta, i = {}, 0
        while i < len(lines) and re.match(r"^(id|title|handoff|handoff_if):", lines[i]):  # header lines
            key, value = lines[i].split(":", 1)
            meta[key] = value.strip()
            i += 1
        articles.append({"id": meta["id"], "title": meta["title"], "handoff": meta.get("handoff", ""),
                         "handoff_if": meta.get("handoff_if", ""),
                         "body": "\n".join(lines[i:]).strip()})
    return articles


def chunk_article(article, max_chars=800):
    """Split on blank lines, then pack paragraphs into chunks of up to max_chars."""
    chunks, current = [], ""
    for para in article["body"].split("\n\n"):
        if current and len(current) + len(para) > max_chars:
            chunks.append(current.strip())
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(current.strip())
    return [{"article_id": article["id"], "title": article["title"], "handoff": article["handoff"],
             "handoff_if": article["handoff_if"], "text": c}
            for c in chunks]


class KnowledgeBase:
    def __init__(self, chunks, embed_model=""):
        self.chunks = chunks
        self.embed_model = embed_model
        self.keyword = KeywordIndex([f"{c['title']}\n{c['text']}" for c in chunks])

    @property
    def mode(self):
        return "hybrid (keywords + embeddings)" if self.embed_model else "keyword search"

    def search(self, query, k=None):
        qvec = None
        if self.embed_model:
            qvec = embed([config.EMBED_QUERY_PREFIX + query], self.embed_model, config.BASE_URL,
                         config.API_KEY, config.TIMEOUT)[0]
        return hybrid_search(query, self.chunks, self.keyword, qvec, k=k or config.TOP_K)

    def min_score(self):
        return config.MIN_RETRIEVAL_SCORE if self.embed_model else config.MIN_KEYWORD_SCORE

    def articles(self):
        return sorted({(c["article_id"], c["title"]) for c in self.chunks})


def _fingerprint(chunks, model):
    return hashlib.sha256((model + json.dumps([[c["text"], c.get("handoff", ""), c.get("handoff_if", "")] for c in chunks])).encode()).hexdigest()


def build(embed_model=None, log=print):
    """Load and chunk the articles; embed them once if an embedding model is set (cached on disk)."""
    model = config.EMBED_MODEL if embed_model is None else embed_model
    chunks = [c for a in load_articles() for c in chunk_article(a)]
    if not model:
        return KnowledgeBase(chunks)
    fp = _fingerprint(chunks, model)
    path = Path(config.INDEX_PATH)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fp:
            return KnowledgeBase(cached["chunks"], model)
    log(f"Embedding {len(chunks)} help-article chunks with {model} (one time)...")
    texts = [config.EMBED_DOC_PREFIX + f"{c['title']}\n{c['text']}" for c in chunks]
    for c, v in zip(chunks, embed(texts, model, config.BASE_URL, config.API_KEY, config.TIMEOUT)):
        c["vector"] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fingerprint": fp, "chunks": chunks}), encoding="utf-8")
    return KnowledgeBase(chunks, model)
