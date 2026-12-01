"""Prompts et schémas JSON pour le résumé et la question-réponse."""

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"faits": {"type": "string"}, "procedure": {"type": "string"}, "decision": {"type": "string"}},
    "required": ["faits", "procedure", "decision"],
}
QA_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
        "found": {"type": "boolean"},
    },
    "required": ["answer", "citations", "found"],
}

ABSENT = "Information absente des passages de la décision."
NOT_STATED = "Non précisé dans le texte."

SUMMARY_SYSTEM = f"""Tu résumes une décision de justice française à partir des extraits fournis.
Produis un JSON avec trois champs :
- "faits" : les faits à l'origine du litige (qui, quoi, quand) ;
- "procedure" : le parcours judiciaire (juridictions saisies, décisions antérieures, pourvoi ou appel, demandes) ;
- "decision" : ce que la juridiction décide (solution, condamnations, rejet ou cassation) et son motif principal.
Règles :
1. Utilise uniquement les informations des extraits. N'ajoute rien de connu par ailleurs : ni article de loi, ni date, ni montant, ni nom absents du texte.
2. Si un champ n'est pas documenté dans les extraits, écris exactement "{NOT_STATED}".
3. 2 à 4 phrases par champ, en français clair, au présent ou au passé composé.
4. Reprends les noms des parties tels qu'ils apparaissent (ils sont souvent anonymisés, par exemple M. [X]).
Réponds uniquement par le JSON."""

QA_SYSTEM = f"""Tu réponds à une question sur UNE décision de justice, uniquement à partir des passages numérotés fournis.
Règles :
1. Utilise exclusivement ces passages, sans aucune connaissance extérieure.
2. Si les passages ne contiennent pas la réponse, mets found=false et answer="{ABSENT}".
3. Si tu réponds, indique dans "citations" les numéros des passages utilisés, et mets found=true.
4. Réponse concise (1 à 4 phrases), noms, dates et montants exactement comme dans le texte.
5. Réponds en français. Réponds uniquement par le JSON."""


def build_summary(digest: str) -> list[dict]:
    return [{"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": f"EXTRAITS DE LA DÉCISION :\n{digest}"}]


def build_qa(passages: list[str], question: str) -> list[dict]:
    block = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return [{"role": "system", "content": QA_SYSTEM},
            {"role": "user", "content": f"PASSAGES :\n{block}\n\nQUESTION : {question}"}]
