"""Construction des prompts : zero-shot (v1) et enrichi (v2)."""
import json

# Vocabulaire fermé : le modèle ne doit utiliser que ces relations.
RELATIONS = {
    "educated_at":  "le sujet (personne) a étudié dans l'organisation (école, université)",
    "employed_by":  "le sujet (personne) travaille ou a travaillé pour l'organisation",
    "born_in":      "le sujet (personne) est né dans le lieu",
    "lives_in":     "le sujet (personne) vit ou a vécu dans le lieu",
    "founded":      "le sujet (personne) a fondé l'organisation",
    "member_of":    "le sujet est membre d'une organisation, d'un groupe ou d'un parti",
    "married_to":   "le sujet (personne) est marié à l'objet (personne)",
    "located_in":   "le sujet (organisation ou lieu) est situé dans le lieu objet",
    "acquired":     "le sujet (organisation) a racheté l'objet (organisation)",
    "works_as":     "le sujet (personne) occupe la fonction ou le métier objet",
}

# --- V1 : zero-shot simple ---------------------------------------------------
ZERO_SHOT_SYSTEM = (
    "Extract the factual relations from the user's text. "
    'Answer only with JSON of the form {"relations": [{"subject": "...", '
    '"relation": "...", "object": "..."}]}.'
)


def build_zero_shot(text: str) -> list[dict]:
    return [
        {"role": "system", "content": ZERO_SHOT_SYSTEM},
        {"role": "user", "content": text},
    ]


# --- V2 : contexte, règles, vocabulaire fermé, few-shot ------------------------
def _relations_block() -> str:
    return "\n".join(f"- {name}: {desc}" for name, desc in RELATIONS.items())


IMPROVED_SYSTEM = f"""You are an information-extraction engine. You read a text and output the \
factual relations it states, as (subject, relation, object) triples, in JSON.

ALLOWED RELATIONS (use these exact names, nothing else):
{_relations_block()}

RULES:
1. Extract only facts explicitly stated in the text. Never infer or invent.
2. Resolve pronouns ("she", "he", "the company") to the full name of the entity they refer to.
3. Use the full, canonical name of each entity as written in the text (e.g. "Alice Martin", not "Alice").
4. Subject and object must be entities (people, organizations, places, roles), never a date or a sentence.
5. If a relation is not in the allowed list, skip it.
6. Do not repeat the same triple.
7. If the text contains no relevant fact, return {{"relations": []}}.
8. Output JSON only, with no comment and no explanation."""

FEW_SHOT = [
    (
        "Alice Martin studied at Stanford University. After graduating, she joined Google in 2018.",
        {"relations": [
            {"subject": "Alice Martin", "relation": "educated_at", "object": "Stanford University"},
            {"subject": "Alice Martin", "relation": "employed_by", "object": "Google"},
        ]},
    ),
    (
        "Marie Curie was born in Warsaw. She married Pierre Curie, and the weather was nice that day.",
        {"relations": [
            {"subject": "Marie Curie", "relation": "born_in", "object": "Warsaw"},
            {"subject": "Marie Curie", "relation": "married_to", "object": "Pierre Curie"},
        ]},
    ),
    ("It rained all afternoon and nobody came.", {"relations": []}),
]


def build_improved(text: str) -> list[dict]:
    messages = [{"role": "system", "content": IMPROVED_SYSTEM}]
    for example_text, example_out in FEW_SHOT:
        messages.append({"role": "user", "content": f"TEXT:\n{example_text}"})
        messages.append({"role": "assistant", "content": json.dumps(example_out, ensure_ascii=False)})
    messages.append({"role": "user", "content": f"TEXT:\n{text}"})
    return messages


BUILDERS = {"zero_shot": build_zero_shot, "improved": build_improved}
