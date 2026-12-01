"""API FastAPI : extraction de relations + recherche/résumé/Q&R de décisions de justice."""
import json
import os
import threading
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from . import legal, llm
from .agent import Agent
from .agent_tools import Tools
from .prompts import BUILDERS, RELATIONS
from .retrieval import Index

app = FastAPI(title="Jurisprudence + extraction de relations")
STATIC = Path(__file__).resolve().parent.parent / "static"


# ============================== Extraction de relations (TP1) ==============================
class Triple(BaseModel):
    subject: str
    relation: str
    object: str


class Extraction(BaseModel):
    relations: list[Triple] = []


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    mode: Literal["zero_shot", "improved"] = "improved"


class ExtractResponse(BaseModel):
    mode: str
    model: str
    relations: list[Triple]
    dropped: int = 0


def clean(extraction: Extraction, strict: bool) -> tuple[list[Triple], int]:
    seen, out, dropped = set(), [], 0
    for t in extraction.relations:
        t = Triple(subject=t.subject.strip(), relation=t.relation.strip(), object=t.object.strip())
        key = (t.subject.lower(), t.relation, t.object.lower())
        invalid = not (t.subject and t.relation and t.object) or (strict and t.relation not in RELATIONS)
        if invalid or key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(t)
    return out, dropped


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest):
    messages = BUILDERS[req.mode](req.text)
    strict = req.mode == "improved"
    schema = llm.output_schema(list(RELATIONS) if strict else None)
    last_error = ""
    for _ in range(2):
        try:
            raw = await llm.chat(messages, schema)
            parsed = Extraction.model_validate(json.loads(raw))
            relations, dropped = clean(parsed, strict)
            return ExtractResponse(mode=req.mode, model=llm.MODEL, relations=relations, dropped=dropped)
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = str(e)
        except httpx.HTTPError as e:
            raise HTTPException(503, f"Ollama injoignable ({e}). Lancez « ollama serve ».")
    raise HTTPException(502, f"Sortie du modèle invalide : {last_error}")


# ============================== Jurisprudence ==============================
_index: Index | None = None
_lock = threading.Lock()
_summaries: dict[str, dict] = {}


def get_index() -> Index:
    global _index
    with _lock:
        if _index is None:
            try:
                _index = Index()
            except FileNotFoundError:
                raise HTTPException(503, "Index absent. Lancez : python -m scripts.build_index")
        return _index


def get_doc(doc_id: str) -> tuple[Index, dict]:
    index = get_index()
    doc = index.docs.get(doc_id)
    if not doc:
        raise HTTPException(404, "Affaire inconnue.")
    return index, doc


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=10, ge=1, le=30)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/api/health")
async def health():
    return {"ollama": await llm.is_up(), "model": llm.MODEL}


@app.post("/api/search")
async def search(req: SearchRequest):
    index = await run_in_threadpool(get_index)
    return {"results": await run_in_threadpool(index.search, req.query, req.k)}


@app.get("/api/case/{doc_id}")
async def case(doc_id: str):
    _, doc = await run_in_threadpool(get_doc, doc_id)
    return {k: doc[k] for k in ("id", "number", "date", "location", "chamber", "solution", "themes",
                                "summary", "jurisdiction", "text")}


@app.post("/api/case/{doc_id}/summary")
async def case_summary(doc_id: str):
    _, doc = await run_in_threadpool(get_doc, doc_id)
    if doc_id not in _summaries:
        try:
            _summaries[doc_id] = await legal.summarize(doc)
        except httpx.HTTPError as e:
            raise HTTPException(503, f"Ollama injoignable ({e}). Lancez « ollama serve ».")
        except ValueError as e:
            raise HTTPException(502, str(e))
    return _summaries[doc_id]


@app.post("/api/case/{doc_id}/ask")
async def case_ask(doc_id: str, req: AskRequest):
    index, doc = await run_in_threadpool(get_doc, doc_id)
    try:
        return await legal.answer(index, doc, req.question)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Ollama injoignable ({e}). Lancez « ollama serve ».")
    except ValueError as e:
        raise HTTPException(502, str(e))


# ============================== Agent (TP3) ==============================
_sessions: dict[str, dict] = {}  # mémoire par session : affaire courante + 3 derniers échanges


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=800)
    session_id: str = Field(default="default", max_length=64)


def make_agent(index: Index) -> Agent:
    external = os.getenv("EXTERNAL_SEARCH", "on") != "off"
    return Agent(llm.chat, Tools(index, external=external),
                 max_iters=int(os.getenv("AGENT_MAX_ITERS", "5")), external=external)


@app.post("/api/agent/run")
async def agent_run(req: AgentRequest):
    """Trace de l'agent en direct (Server-Sent Events) : une ligne `data:` JSON par étape."""
    agent = make_agent(await run_in_threadpool(get_index))
    mem = _sessions.setdefault(req.session_id, {"case_id": None, "history": []})

    async def stream():
        try:
            async for e in agent.run(req.question, mem):
                if e["type"] == "FINAL":
                    mem["case_id"] = e.get("case_id") or mem["case_id"]
                    mem["history"] = (mem["history"] + [{"q": req.question, "a": e["text"][:300]}])[-3:]
                yield f"data: {json.dumps(e, ensure_ascii=False)}\n\n"
        except Exception as ex:  # erreur contrôlée, visible dans la trace
            yield f"data: {json.dumps({'step': -1, 'type': 'ERROR', 'text': str(ex), 't': 0}, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/agent/baseline")
async def agent_baseline(req: AgentRequest):
    """RAG statique (TP2) pour comparaison : 1 recherche + 1 rédaction, sans vérification."""
    agent = make_agent(await run_in_threadpool(get_index))
    try:
        return await agent.baseline(req.question)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Ollama injoignable ({e}).")


# ============================== Pages ==============================
@app.get("/")
async def home():
    return FileResponse(STATIC / "jurisprudence.html")


@app.get("/agent")
async def agent_page():
    return FileResponse(STATIC / "agent.html")


@app.get("/extraction")
async def extraction_page():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
