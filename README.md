# Extraction de relations avec Llama 3.2 (local)

Architecture : navigateur → FastAPI (construit le prompt, valide) → Ollama (Llama 3.2).

## Installation
```bash
# 1. Modèle local
ollama pull llama3.2
ollama serve

# 2. Backend + frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Ouvrir http://localhost:8000

## Lancer les tests
```bash
python -m scripts.build_index --jurisdiction cour_de_cassation --n 1500   # construire l'index si besoin (petit corpus de 100 décisions déjà fourni avec le projet pour le tester, il faudra le reconstruire avec plus de décisions pour des résultats pertinents)
uvicorn app.main:app --reload             # http://localhost:8000/agent
python -m tests.run_tests                 # teste le RAG statique, génère tests/report.md
python -m tests.run_agent_scenarios       # teste le RAG statique et agentique, 3 scénarios + comparaison -> tests/traces/
```

## Architecture agentique
```mermaid
flowchart TD
  Q[Question + mémoire de session] --> D{DECISION<br/>planificateur LLM<br/>sortie JSON contrainte}
  D -->|search_cases| S[Index hybride TP2<br/>BM25 + e5, 1 passage par décision]
  D -->|read_case| R[Passages de l'affaire<br/>+ dispositif]
  D -->|external_search| E[API externe<br/>Wikipédia FR]
  S --> O[OBSERVATION<br/>résultat résumé]
  R --> O
  E --> O
  O --> D
  D -->|answer| A[Rédaction sourcée<br/>citations C1.. / E1..]
  A --> V{CHECK<br/>preuves, citations,<br/>chiffres, juge LLM}
  V -->|ok| F[FINAL<br/>réponse + sources corpus / externes]
  V -->|échec, étapes restantes| D
  V -->|échec, limite atteinte| X[STOP max_iterations<br/>réponse marquée non vérifiée]
```


## Outils
| Outil | Rôle | Source des passages |
|---|---|---|
| `search_cases(query, k)` | recherche hybride dans l'index ; une décision = son meilleur passage | corpus (`C1`, `C2`…) |
| `read_case(case_id, query)` | 3 passages de l'affaire les plus proches de `query` + son dispositif | corpus |
| `external_search(query)` | Wikipédia FR (API publique sans clé) : définitions, textes de loi | **externe** (`E1`…) |


## Livrables
- Schéma : ci-dessus. Rapport du RAG : `tests/report.md` après `tests/run_tests.py`. Traces : `tests/traces/` après `tests/run_agent_scenarios.py`. Analyse : `ANALYSE.md`.
