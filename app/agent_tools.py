"""Outils de l'agent : le retrieval du TP2 exposé comme fonctions, plus une API externe."""
from .legal import zone_text

WIKI_API = "https://fr.wikipedia.org/w/api.php"


def label(d: dict) -> str:
    n = f"n° {d['number']}" if d.get("number") else None
    return ", ".join(str(x) for x in (d.get("location") or d.get("jurisdiction"), d.get("date"), n) if x)


class Tools:
    def __init__(self, index, external: bool = True):
        self.index, self.external = index, external

    def case_label(self, case_id: str) -> str | None:
        d = self.index.docs.get(case_id)
        return label(d) if d else None

    def search_cases(self, query: str, k: int = 5) -> dict:
        """Recherche hybride dans l'index : une décision = son meilleur passage."""
        hits = self.index.search(query, k)
        return {
            "cases": [{"case_id": h["id"], "label": label(h), "solution": h.get("solution")} for h in hits],
            "passages": [{"case_id": h["id"], "label": label(h), "text": self.index.chunks[h["chunk"]]["text"][:1000],
                          "chunk": h["chunk"]}
                         for h in hits],
        }

    def read_case(self, case_id: str, query: str, exclude=frozenset(), with_dispositif: bool = True) -> dict:
        """Les 3 passages les plus proches de `query` PARMI CEUX PAS ENCORE LUS (`exclude` = indices de chunks),
        plus le dispositif à la première lecture de l'affaire."""
        doc = self.index.docs.get(case_id)
        if not doc:
            raise KeyError(f"affaire inconnue : {case_id}")
        lab = label(doc)
        idxs = [i for i in self.index.retrieve_in_doc(case_id, query, k=3 + len(exclude)) if i not in exclude][:3]
        passages = [{"case_id": case_id, "label": lab, "text": self.index.chunks[i]["text"][:1000], "chunk": i}
                    for i in idxs]
        dispositif = zone_text(doc, "dispositif", 900) if with_dispositif else ""
        if dispositif:
            passages.append({"case_id": case_id, "label": lab + " (dispositif)", "text": "DISPOSITIF : " + dispositif})
        return {"label": lab, "passages": passages}

    def external_search(self, query: str) -> dict:
        """Source externe : Wikipédia FR (API publique, sans clé). Lève une exception en cas d'échec réseau."""
        if not self.external:
            raise RuntimeError("recherche externe désactivée (EXTERNAL_SEARCH=off)")
        import httpx
        r = httpx.get(WIKI_API, timeout=10, headers={"User-Agent": "jurisprudence-tp3/1.0"}, params={
            "action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": 3,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 3})
        r.raise_for_status()
        pages = sorted(r.json().get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
        return {"passages": [{"label": f"Wikipédia FR — {p['title']}", "text": p["extract"][:1000],
                              "url": f"https://fr.wikipedia.org/?curid={p['pageid']}"}
                             for p in pages if p.get("extract")]}