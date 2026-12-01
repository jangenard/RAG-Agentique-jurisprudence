"""Test bout en bout : recherche -> résumé -> Q&R sur plusieurs requêtes et affaires.
   python -m tests.run_tests      (index construit + `ollama serve` actif)
Écrit tests/report.md."""
import asyncio
import re
from pathlib import Path

import app.legal as legal
from app.retrieval import Index, tokenize

QUERIES = [
    "licenciement sans cause réelle et sérieuse",
    "expulsion pour loyers impayés clause résolutoire",
    "responsabilité de la banque devoir de mise en garde",
    "indemnisation d'une victime d'accident de la circulation",
    "prescription de l'action en paiement",
    "harcèlement moral salarié",
    "un locataire peut-il obtenir des délais de paiement ?",   # langage naturel
]
QUESTIONS = [
    ("Quelle est la décision rendue ?", True),
    ("Qui sont les parties au litige ?", True),
    ("Quelle est la profession exacte du témoin entendu à l'audience ?", False),  # piège : absent
]


def numbers(s):
    return set(re.findall(r"\d[\d  .,]*\d|\d", s))


async def main():
    idx = Index()
    out = ["# Rapport de test\n", f"{len(idx.docs)} décisions, {len(idx.chunks)} chunks\n", "## Recherche\n"]
    firsts = []
    for q in QUERIES:
        res = idx.search(q, 5)
        qt = set(tokenize(q))
        cov = [len(qt & set(tokenize(r["snippet"]))) / max(len(qt), 1) for r in res]
        out.append(f"**{q}** : couverture lexicale moyenne du top-5 = {sum(cov)/max(len(cov),1):.2f}")
        for r, c in zip(res, cov):
            out.append(f"- {r['date']} {r['location']} n° {r['number']} (couv. {c:.2f}) : {r['snippet'][:110]!r}")
        out.append("")
        if res:
            firsts.append(res[0]["id"])

    out.append("## Résumé et Q&R\n")
    for doc_id in list(dict.fromkeys(firsts))[:4]:
        doc = idx.docs[doc_id]
        out.append(f"### {doc['location']} {doc['date']} n° {doc['number']}\n")
        s = await legal.summarize(doc)
        out += [f"- Faits : {s['faits']}", f"- Procédure : {s['procedure']}", f"- Décision : {s['decision']}", ""]
        for question, answerable in QUESTIONS:
            r = await legal.answer(idx, doc, question)
            cited = " ".join(p["text"] for p in r["passages"] if p["cited"])
            ungrounded = numbers(r["answer"]) - numbers(cited) if r["found"] else set()
            verdict = ("OK" if r["found"] == answerable else "ATTENDU: " + ("réponse" if answerable else "refus"))
            out.append(f"- Q : {question}\n  - found={r['found']} [{verdict}] nombres non retrouvés dans les passages cités : {sorted(ungrounded) or 'aucun'}"
                       f"\n  - R : {r['answer']}")
        out.append("")
    Path(__file__).with_name("report.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


asyncio.run(main())
