"""Exécute les 3 scénarios du TP3 avec le vrai modèle et le vrai index, et compare avec le RAG statique.
   python -m tests.run_agent_scenarios       (index construit + `ollama serve` actif)
Écrit tests/traces/scenario_*.md / .json et tests/traces/comparaison.md.
Adaptez les questions au contenu de votre sous-ensemble si besoin."""
import asyncio
import json
import os
from pathlib import Path

from app import llm
from app.agent import Agent
from app.agent_tools import Tools
from app.retrieval import Index

OUT = Path(__file__).with_name("traces")
SCENARIOS = [
    ("scenario_1_rag_simple",
     "Dans quels cas un licenciement est-il sans cause réelle et sérieuse ?"),
    ("scenario_2_multi_etapes",
     "Trouve une décision sur le harcèlement moral d'un salarié et explique précisément ce que la Cour a décidé et pourquoi."),
    ("scenario_3_info_insuffisante",
     "Que prévoit exactement l'article 1792 du code civil sur la garantie décennale des constructeurs ?"),
]


def trace_md(question, events):
    f = events[-1]
    L = [f"# {question}\n", "| # | Type | Détail | t (s) |", "|---|---|---|---|"]
    for e in events:
        txt = ("Réponse finale" if e["type"] == "FINAL" else e["text"]).replace("|", "\\|").replace("\n", " ")
        L.append(f"| {e['step']} | {e['type']} | {txt} | {e['t']} |")
    s = f["stats"]
    L += ["", f"**Arrêt** : {f['stop_reason']} · **vérifiée** : {f['verified']} · itérations : {s['iterations']} · "
          f"appels LLM : {s['llm_calls']} · outils : {s['tools']} · latence : {s['latency_s']} s", "",
          "## Réponse", "", f["text"], "", "## Sources"]
    for x in f["sources"]:
        tag = "EXTERNE" if x["source"] == "externe" else "CORPUS"
        L.append(f"- [{x['id']}] {tag}{' · cité' if x['cited'] else ''} — {x['label']}" + (f" ({x['url']})" if x["url"] else ""))
    return "\n".join(L)


async def main():
    OUT.mkdir(exist_ok=True)
    ext = os.getenv("EXTERNAL_SEARCH", "on") != "off"
    agent = Agent(llm.chat, Tools(Index(), external=ext), max_iters=int(os.getenv("AGENT_MAX_ITERS", "5")), external=ext)
    rows = ["| Scénario | Agent : étapes | appels LLM | latence | vérifiée | outils | RAG statique : appels LLM | latence |",
            "|---|---|---|---|---|---|---|---|"]
    for name, q in SCENARIOS:
        events = [e async for e in agent.run(q)]
        base = await agent.baseline(q)
        (OUT / f"{name}.md").write_text(trace_md(q, events) + "\n\n## RAG statique (TP2)\n\n" + base["answer"], encoding="utf-8")
        (OUT / f"{name}.json").write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")
        f, b = events[-1], base["stats"]
        rows.append(f"| {name} | {len(events)} | {f['stats']['llm_calls']} | {f['stats']['latency_s']} s | {f['verified']} | "
                    f"{f['stats']['tools']} | {b['llm_calls']} | {b['latency_s']} s |")
        print(f"\n===== {name} =====\n{trace_md(q, events)}\n\n--- RAG statique ---\n{base['answer']}")
    (OUT / "comparaison.md").write_text("\n".join(rows), encoding="utf-8")
    print("\n" + "\n".join(rows))


asyncio.run(main())
