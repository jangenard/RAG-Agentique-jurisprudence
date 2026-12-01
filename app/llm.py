"""Client Ollama : appel du modèle local (Llama 3.2)."""
import os

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


def output_schema(allowed_relations: list[str] | None = None) -> dict:
    """JSON Schema passé à Ollama (structured outputs) : le décodage est contraint à cette forme."""
    relation = {"type": "string"}
    if allowed_relations:
        relation["enum"] = allowed_relations
    return {
        "type": "object",
        "properties": {
            "relations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "relation": relation,
                        "object": {"type": "string"},
                    },
                    "required": ["subject", "relation", "object"],
                },
            }
        },
        "required": ["relations"],
    }


async def chat(messages: list[dict], schema: dict | None = None, num_ctx: int = 4096) -> str:
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    if schema:
        payload["format"] = schema
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        r.raise_for_status()
        return r.json()["message"]["content"]


async def is_up() -> bool:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            return (await client.get(f"{OLLAMA_URL}/api/tags")).status_code == 200
    except httpx.HTTPError:
        return False
