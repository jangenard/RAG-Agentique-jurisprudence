"""Retrieval hybride : BM25 (lexical) + e5 multilingue (dense), fusionnés par RRF."""
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DATA = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-small")
STOP = set("le la les un une des du de d l et ou en au aux a ce cet cette ces qui que quoi dont ou par pour "
           "sur sous dans avec sans son sa ses leur leurs est sont ete etre il elle ils elles ne pas plus se "
           "s y c qu n m t je tu nous vous on ci quel quelle quels quelles comment".split())


def tokenize(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()
    toks = [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]
    return [w[:-1] if len(w) > 4 and w[-1] in "sx" else w for w in toks]  # pluriels


class Index:
    def __init__(self):
        with open(DATA / "docs.jsonl", encoding="utf-8") as f:
            self.docs = {d["id"]: d for d in map(json.loads, f)}
        with open(DATA / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.emb = np.load(DATA / "embeddings.npy")
        self.by_doc: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self.by_doc.setdefault(c["doc"], []).append(i)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self._model = None

    def _qvec(self, q: str):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(EMB_MODEL)
        return self._model.encode("query: " + q, normalize_embeddings=True)

    def _rank(self, query: str, pool=None, depth: int = 100):
        """RRF entre classement lexical et classement dense, éventuellement restreint à `pool`."""
        pool = np.arange(len(self.chunks)) if pool is None else np.asarray(pool)
        lex = self.bm25.get_scores(tokenize(query))[pool]
        den = (self.emb @ self._qvec(query))[pool]
        fused: dict[int, float] = {}
        for scores, lexical in ((lex, True), (den, False)):
            for rank, j in enumerate(np.argsort(-scores)[:depth]):
                if lexical and scores[j] <= 0:
                    break
                fused[int(pool[j])] = fused.get(int(pool[j]), 0.0) + 1.0 / (60 + rank)
        return sorted(fused.items(), key=lambda x: -x[1])

    def search(self, query: str, k: int = 10) -> list[dict]:
        """Une affaire = son meilleur chunk."""
        seen, out = set(), []
        for ci, score in self._rank(query):
            c = self.chunks[ci]
            if c["doc"] in seen:
                continue
            seen.add(c["doc"])
            d = self.docs[c["doc"]]
            out.append({"id": d["id"], "score": round(score, 4), "snippet": c["text"][:350], "chunk": ci, "chunk_id": ci, "kind": c["kind"], "passage": c["text"],
                        **{x: d[x] for x in ("number", "date", "location", "chamber", "solution", "themes")}})
            if len(out) >= k:
                break
        return out

    def retrieve_in_doc(self, doc_id: str, question: str, k: int = 4) -> list[int]:
        pool = [i for i in self.by_doc.get(doc_id, []) if self.chunks[i]["kind"] == "text"]
        return [ci for ci, _ in self._rank(question, pool)[:k]]
