"""Résumé structuré et question-réponse ancrée sur une affaire."""
import json

import app.llm as llm
from .legal_prompts import (ABSENT, QA_SCHEMA, SUMMARY_SCHEMA, build_qa, build_summary)


def zone_text(doc: dict, name: str, cap: int) -> str:
    """Texte d'une zone Judilibre (exposé, motivations, dispositif…) via ses offsets, avec garde-fous."""
    text = doc["text"]
    parts = []
    for seg in ((doc.get("zones") or {}).get(name)) or []:
        a, b = seg.get("start"), seg.get("end")
        if isinstance(a, int) and isinstance(b, int) and 0 <= a < b <= len(text):
            parts.append(text[a:b].strip())
    return "\n".join(parts)[:cap]


def digest(doc: dict) -> str:
    """Sélectionne ce qui entre dans le contexte du LLM : exposé, motivations, dispositif."""
    blocks = [("INTRODUCTION", zone_text(doc, "introduction", 1200)),
              ("EXPOSÉ DU LITIGE (faits et procédure)", zone_text(doc, "expose", 4000)),
              ("MOTIVATION", zone_text(doc, "motivations", 3500)),
              ("DISPOSITIF", zone_text(doc, "dispositif", 2000))]
    blocks = [(t, x) for t, x in blocks if x]
    if not any(t.startswith(("EXPOSÉ", "MOTIVATION")) for t, _ in blocks):  # zones absentes : début + fin
        t = doc["text"]
        blocks = [("DÉBUT DU TEXTE", t[:4500]), ("FIN DU TEXTE", t[-2500:])]
    return "\n\n".join(f"### {t}\n{x}" for t, x in blocks)


async def _json_chat(messages, schema, num_ctx):
    err = None
    for _ in range(2):
        raw = await llm.chat(messages, schema, num_ctx)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            err = e
    raise ValueError(f"Sortie du modèle invalide : {err}")


async def summarize(doc: dict) -> dict:
    out = await _json_chat(build_summary(digest(doc)), SUMMARY_SCHEMA, 8192)
    return {k: str(out.get(k, "")).strip() for k in ("faits", "procedure", "decision")}


async def answer(index, doc: dict, question: str) -> dict:
    idxs = index.retrieve_in_doc(doc["id"], question, k=4)
    passages = [index.chunks[i]["text"] for i in idxs]
    out = await _json_chat(build_qa(passages, question), QA_SCHEMA, 6144)
    cites = sorted({c for c in out.get("citations", []) if isinstance(c, int) and 1 <= c <= len(passages)})
    found = bool(out.get("found")) and bool(cites)  # une réponse sans citation valide est rejetée
    return {
        "found": found,
        "answer": str(out.get("answer", "")).strip() if found else ABSENT,
        "passages": [{"n": i, "text": p, "cited": i in cites} for i, p in enumerate(passages, 1)],
    }
