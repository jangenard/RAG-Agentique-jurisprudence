"""Prépare les données et construit l'index.

  python -m scripts.build_index --jurisdiction cour_de_cassation --n 1500
  python -m scripts.build_index --local ./cour_de_cassation.parquet   (fichier déjà téléchargé)

Le parquet est lu à distance, row group par row group, avec uniquement les colonnes utiles :
pas besoin de télécharger les 1,6 Go.
"""
import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent.parent / "data"
COLS = ["id", "jurisdiction", "number", "decision_date", "location", "chamber",
        "solution", "themes", "summary", "nac", "zones", "text"]


def open_parquet(jurisdiction: str, local: str | None):
    if local:
        return pq.ParquetFile(local)
    from huggingface_hub import HfFileSystem
    f = HfFileSystem().open(f"datasets/antoinejeannot/jurisprudence/{jurisdiction}.parquet", "rb")
    return pq.ParquetFile(f)


def collect(pf, n, since, min_len, max_len, seed):
    """Échantillon réparti sur le corpus : quelques décisions dans une quarantaine de row groups tirés au hasard."""
    rng = random.Random(seed)
    cols = [c for c in COLS if c in pf.schema_arrow.names]
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    per_group = math.ceil(n / min(len(groups), 40))
    docs = []
    for g in groups:
        rows = pf.read_row_group(g, columns=cols).to_pylist()
        rng.shuffle(rows)
        taken = 0
        for r in rows:
            text = r.get("text") or ""
            date = r.get("decision_date") or ""
            if not (min_len <= len(text) <= max_len) or date < since:
                continue
            zones = r.get("zones")
            if isinstance(zones, str):
                try:
                    zones = json.loads(zones)
                except json.JSONDecodeError:
                    zones = None
            docs.append({
                "id": r["id"], "jurisdiction": r.get("jurisdiction"), "number": r.get("number"),
                "date": date, "location": r.get("location"), "chamber": r.get("chamber"),
                "solution": r.get("solution"), "themes": r.get("themes") or [],
                "summary": r.get("summary"), "nac": r.get("nac"), "zones": zones, "text": text,
            })
            taken += 1
            if taken >= per_group or len(docs) >= n:
                break
        print(f"row group {g}: {len(docs)}/{n}")
        if len(docs) >= n:
            break
    return docs


def split_long(p, size):
    out, cur = [], ""
    for s in re.split(r"(?<=[.;:])\s+", p):
        if cur and len(cur) + len(s) + 1 > size:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return [x[i:i + size] for x in out for i in range(0, len(x), size)]  # coupe dure si phrase géante


def chunk(text, size=1200, overlap=200):
    """Découpage par paragraphes, ~1200 caractères, avec chevauchement d'un paragraphe court."""
    pieces = []
    for p in (q.strip() for q in text.split("\n")):
        if p:
            pieces.extend(split_long(p, size) if len(p) > size else [p])
    chunks, cur, last = [], "", ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = last if len(last) <= overlap else ""
        cur = f"{cur}\n{p}".strip()
        last = p
    if cur:
        chunks.append(cur)
    return chunks


def fiche(d):
    parts = [d["location"], d["chamber"], d["solution"], d["nac"]]
    if d["themes"]:
        parts.append("Thèmes : " + " ; ".join(d["themes"]))
    if d["summary"]:
        parts.append("Sommaire : " + d["summary"][:800])
    return ". ".join(str(p) for p in parts if p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jurisdiction", default="cour_de_cassation",
                    choices=["cour_de_cassation", "cour_d_appel", "tribunal_judiciaire"])
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--since", default="2010-01-01")
    ap.add_argument("--min-len", type=int, default=3000)
    ap.add_argument("--max-len", type=int, default=80000)
    ap.add_argument("--local")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    a = ap.parse_args()

    docs = collect(open_parquet(a.jurisdiction, a.local), a.n, a.since, a.min_len, a.max_len, a.seed)
    chunks = []
    for d in docs:
        chunks.append({"doc": d["id"], "kind": "fiche", "text": fiche(d)})
        chunks += [{"doc": d["id"], "kind": "text", "text": c} for c in chunk(d["text"])]
    print(f"{len(docs)} décisions, {len(chunks)} chunks")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(a.model)
    emb = model.encode(["passage: " + c["text"] for c in chunks], batch_size=32,
                       normalize_embeddings=True, show_progress_bar=True)

    DATA.mkdir(exist_ok=True)
    with open(DATA / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(DATA / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(DATA / "embeddings.npy", emb.astype("float32"))
    print("Index écrit dans", DATA)


if __name__ == "__main__":
    main()
