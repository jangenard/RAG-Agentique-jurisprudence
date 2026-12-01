"""Agent RAG sur la jurisprudence : décision → outil → observation → vérification → réponse.

Le LLM (`chat`) et les outils (`tools`) sont injectés : la logique se teste sans modèle
(tests/test_agent_logic.py). `run` est un générateur asynchrone qui émet un événement par étape de la trace.
"""
import asyncio
import json
import re
import time

from .agent_prompts import (ANSWER_SCHEMA, ANSWER_SYSTEM, JUDGE_SCHEMA, JUDGE_SYSTEM, PLANNER_SYSTEM)

NUM = re.compile(r"\d[\d.,/-]*\d|\d")
CITE_STRIP = re.compile(r"\[\s*[CE]\s*\d+(?:\s*[,;]\s*[CE]?\s*\d+)*\s*\]", re.I)   # [C1], [C1, C2]
CITE_BRACKET = re.compile(r"\[([^\[\]]{1,40})\]")
CITE_ID = re.compile(r"\b([CE])\s*0*(\d+)\b", re.I)
# Question sur ce que la Cour a décidé dans UNE affaire précise (heuristique)
DECISION_Q = re.compile(r"(?:a|ont|avait|avaient)\s+(?:décidé|jugé|statué|tranché)|\bque\s+(?:décide|juge|retient)\b"
                        r"|\bdécid\w*|\bsolution\b|\bdispositif\b", re.I)
SPECIFIC = re.compile(r"\b(?:une|cette|la|cet)\s+(?:décision|affaire|arrêt)\b|\bl['’](?:arrêt|affaire|décision)\b|\bn°\s*\d", re.I)
MAX_PASSAGES = 8
MAX_READS_PER_CASE = 2
ABSTAIN = "Les sources disponibles ne permettent pas de répondre de façon fiable à cette question."


def _short(s, n=110) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def _is_disp(p) -> bool:
    return p["label"].endswith("(dispositif)")


def asks_court_decision(query: str, has_selected_case: bool = False) -> bool:
    return bool(DECISION_Q.search(query) and (SPECIFIC.search(query) or has_selected_case))


def _cite_ids(raw, text: str, valid: set) -> list:
    """Normalise les citations : "C1", "[C1]", "c 1", "C1, C2", "1" (numéro seul), entiers, et [C#] dans le texte."""
    cands = [str(x) for x in (raw if isinstance(raw, list) else [raw]) if x is not None]
    cands += [m.group(1) for m in CITE_BRACKET.finditer(text or "")]
    found = set()
    for s in cands:
        ids = [f"{m.group(1).upper()}{int(m.group(2))}" for m in CITE_ID.finditer(s)]
        if not ids and re.fullmatch(r"\s*\d+\s*", s):  # numéro seul : C d'abord, sinon E
            n = int(s)
            ids = [f"C{n}" if f"C{n}" in valid else f"E{n}"]
        found |= {i for i in ids if i in valid}
    return sorted(found)


class Agent:
    def __init__(self, chat, tools, max_iters: int = 5, external: bool = True):
        self.chat, self.tools, self.max_iters, self.external = chat, tools, max_iters, external

    # ------------------------------------------------------------------ état
    def _new_state(self, query, memory):
        st = {"query": query, "memory": memory or {}, "passages": [], "refs": {}, "labels": {}, "log": [],
              "calls": set(), "n": {"C": 0, "E": 0}, "stats": {"llm_calls": 0, "tools": {}},
              "reads": {},          # case_id -> {"n": lectures faites, "chunks": chunks déjà vus}
              "hint": None}         # consigne de correction transmise à la prochaine rédaction
        cid = st["memory"].get("case_id")
        lab = self.tools.case_label(cid) if cid else None
        if lab:
            st["refs"]["M"], st["labels"][cid] = cid, lab
        st["asks_decision"] = asks_court_decision(query, bool(lab))
        return st

    def _add(self, st, source, label, text, case_id=None, url=None):
        if any(p["text"] == text for p in st["passages"]):
            return None
        k = "E" if source == "externe" else "C"
        st["n"][k] += 1
        pid = f"{k}{st['n'][k]}"
        st["passages"].append({"id": pid, "source": source, "label": label, "text": text,
                               "case_id": case_id, "url": url})
        return pid

    def _ref_for(self, st, case_id, label):
        for r, c in st["refs"].items():
            if c == case_id:
                return r
        r = f"R{sum(1 for k in st['refs'] if k.startswith('R')) + 1}"
        st["refs"][r], st["labels"][case_id] = case_id, label
        return r

    async def _json(self, st, messages, schema, num_ctx=6144):
        err = None
        for _ in range(2):
            st["stats"]["llm_calls"] += 1
            raw = await self.chat(messages, schema, num_ctx)
            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                err = e
        raise ValueError(f"sortie JSON invalide du modèle : {err}")

    # ------------------------------------------------------------------ planificateur
    def _view(self, st, it, feedback):
        mem, L = st["memory"], [f"QUESTION : {st['query']}"]
        if mem.get("history"):
            L.append("ÉCHANGES PRÉCÉDENTS : " + " | ".join(
                f"Q: {_short(h['q'], 80)} → R: {_short(h['a'], 120)}" for h in mem["history"][-3:]))
        if "M" in st["refs"]:
            L.append(f"AFFAIRE EN MÉMOIRE (ref M) : {st['labels'][st['refs']['M']]}")
        L.append(f"ÉTAPE {it}/{self.max_iters}. Actions déjà faites : " + ("; ".join(st["log"]) or "aucune"))
        cases = [f"{r} = {st['labels'][c]}" for r, c in st["refs"].items() if r != "M"]
        if cases:
            L.append("DÉCISIONS TROUVÉES : " + " ; ".join(cases))
        if st["passages"]:
            L.append("PREUVES DISPONIBLES :")
            L += [f"- [{p['id']}] ({p['label']}) {_short(p['text'], 220)}" for p in st["passages"][-MAX_PASSAGES:]]
        else:
            L.append("PREUVES DISPONIBLES : aucune")
        if feedback:
            L.append(f"RETOUR DU VÉRIFICATEUR / ERREUR : {feedback}")
        return "\n".join(L)

    async def _decide(self, st, it, feedback, force):
        if force:  # dernière itération : pas d'appel LLM, on répond avec ce qu'on a
            return {"action": "answer", "forced": True,
                    "reason": "Limite d'étapes atteinte : réponse avec les preuves disponibles."}
        actions = ["search_cases"] + (["read_case"] if st["refs"] else []) \
            + (["external_search"] if self.external else []) + ["answer"]
        props = {"action": {"type": "string", "enum": actions}, "query": {"type": "string"},
                 "reason": {"type": "string"}}
        if st["refs"]:  # le modèle ne peut citer qu'une référence existante
            props["case_ref"] = {"type": "string", "enum": list(st["refs"])}
        schema = {"type": "object", "properties": props, "required": ["action", "reason"]}
        msgs = [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": self._view(st, it, feedback)}]
        return await self._json(st, msgs, schema)

    @staticmethod
    def _args(st, action, d):
        q = (d.get("query") or st["query"]).strip()
        if action in ("search_cases", "external_search"):
            return {"query": q}
        if action == "read_case":
            return {"case_ref": d.get("case_ref"), "query": q}
        return {}

    # ------------------------------------------------------------------ outils
    def _observe(self, st, action, args, res):
        if action == "search_cases":
            for c in res["cases"]:
                self._ref_for(st, c["case_id"], c["label"])
            ids = [self._add(st, "corpus", p["label"], p["text"], p["case_id"]) for p in res["passages"]]
            refs = [self._ref_for(st, c["case_id"], c["label"]) for c in res["cases"]]
            txt = f"{len(res['cases'])} décision(s) : " + " ; ".join(
                f"{r} {c['label']} ({c['solution'] or '—'})" for r, c in zip(refs, res["cases"])) if refs else "Aucun résultat."
        elif action == "read_case":
            ids = [self._add(st, "corpus", p["label"], p["text"], p["case_id"]) for p in res["passages"]]
            txt = f"{len(res['passages'])} passage(s) lus dans {args['case_ref']} ({res['label']})"
        else:
            ids = [self._add(st, "externe", p["label"], p["text"], None, p.get("url")) for p in res["passages"]]
            txt = f"{len(res['passages'])} résultat(s) externe(s) : " + " ; ".join(p["label"] for p in res["passages"]) \
                if res["passages"] else "Aucun résultat externe."
        ids = [i for i in ids if i]
        return txt + (f" — nouveaux passages : {', '.join(ids)}" if ids else " — aucun nouveau passage."), ids

    # ------------------------------------------------------------------ rédaction et vérification
    @staticmethod
    def _block(passages):
        return "\n\n".join(f"[{p['id']}] ({'SOURCE EXTERNE' if p['source'] == 'externe' else 'CORPUS'} — {p['label']})\n"
                           f"{p['text'][:1000]}" for p in passages)

    async def _answer(self, st, hint=None):
        ps = st["passages"][-MAX_PASSAGES:]
        user = f"PASSAGES :\n{self._block(ps)}\n\nQUESTION : {st['query']}"
        if hint:
            user += f"\n\nCORRECTION DEMANDÉE : {hint}"
        out = await self._json(st, [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}],
                               ANSWER_SCHEMA, 8192)
        text = str(out.get("answer", "")).strip()
        raw = out.get("citations", [])
        return {"answer": text, "raw_citations": raw, "valid_ids": [p["id"] for p in ps],
                "citations": _cite_ids(raw, text, {p["id"] for p in ps}),
                "enough_evidence": bool(out.get("enough_evidence"))}

    @staticmethod
    def _decision_check(st, cited):
        """Question sur ce que la Cour a décidé : le dispositif doit figurer parmi les passages cités."""
        if not st["asks_decision"]:
            return None
        corpus = [p for p in cited if p["case_id"]]
        if not corpus or any(_is_disp(p) for p in corpus):
            return None
        ids = {p["case_id"] for p in corpus}
        avail = [p["id"] for p in st["passages"] if p["case_id"] in ids and _is_disp(p)]
        if avail:
            return {"reason": f"la question porte sur ce que la Cour a décidé : cite le dispositif ({', '.join(avail)}), "
                              "pas seulement des moyens ou des motifs",
                    "hint": f"Pour dire ce que la Cour a décidé, cite le dispositif ({', '.join(avail)}). Les passages "
                            "« ALORS QUE », « moyen », « fait grief à l'arrêt » sont des arguments des parties."}
        return {"reason": "la question porte sur ce que la Cour a décidé mais le dispositif de l'affaire citée n'a pas "
                          "été lu : utilise read_case sur cette affaire", "hint": None}

    async def _verify(self, st, draft):
        """Preuves, citations, dispositif (si question sur la décision), chiffres, puis juge LLM."""
        cited = [p for p in st["passages"] if p["id"] in draft["citations"]]
        reasons, passed, hint = [], [], None
        if not st["passages"]:
            reasons.append("aucune preuve récupérée")
        elif not draft["enough_evidence"]:
            reasons.append("preuves insuffisantes selon la rédaction : " + _short(draft["answer"], 160))
        elif not cited:
            reasons.append("aucune citation valide")
        else:
            passed += ["preuves présentes", "citations valides"]
            problem = self._decision_check(st, cited)
            if problem:
                reasons.append(problem["reason"])
                hint = problem["hint"]
                return {"ok": False, "reasons": reasons, "passed": passed, "hint": hint}
            if st["asks_decision"] and any(_is_disp(p) for p in cited):
                passed.append("dispositif cité")
            blob = re.sub(r"\s+", "", " ".join(p["text"] for p in cited))
            bad = sorted({n for n in NUM.findall(CITE_STRIP.sub(" ", draft["answer"]))
                          if len(n) > 1 and re.sub(r"\s+", "", n) not in blob})
            if bad:
                reasons.append("chiffres ou dates absents des passages cités : " + ", ".join(bad))
                hint = "Retire ou corrige ces chiffres absents des passages cités : " + ", ".join(bad) + "."
            else:
                passed.append("chiffres retrouvés")
                case_ids = {p["case_id"] for p in cited if p["case_id"]}
                ctx = [p for p in st["passages"] if p["case_id"] in case_ids and _is_disp(p) and p not in cited]
                user = f"RÉPONSE :\n{draft['answer']}\n\nPASSAGES CITÉS :\n{self._block(cited)}"
                if ctx:
                    user += ("\n\nDISPOSITIF DES AFFAIRES CITÉES (contexte ; la réponse ne doit pas le contredire) :\n"
                             + self._block(ctx))
                j = await self._json(st, [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                                     JUDGE_SCHEMA, 6144)
                if j.get("supported"):
                    passed.append("juge : réponse cohérente avec les passages")
                else:
                    un = _short("; ".join(map(str, j.get("unsupported", []))) or "?", 200)
                    reasons.append("affirmations non soutenues : " + un)
                    hint = "Retire ou reformule les affirmations non soutenues par les passages : " + un
        return {"ok": not reasons, "reasons": reasons, "passed": passed, "hint": hint}

    # ------------------------------------------------------------------ boucle principale
    async def run(self, query: str, memory: dict | None = None):
        st = self._new_state(query, memory)
        t0, step = time.perf_counter(), 0

        def ev(kind, text, **data):
            nonlocal step
            step += 1
            return {"step": step, "type": kind, "text": text, "t": round(time.perf_counter() - t0, 1), **data}

        def draft_event(d, n):
            return ev("DRAFT", f"Brouillon {n} : citations brutes {d['raw_citations']} → reconnues {d['citations']} ; "
                               f"preuves suffisantes déclarées : {d['enough_evidence']}. « {_short(d['answer'], 200)} »",
                      raw_citations=d["raw_citations"], citations=d["citations"])

        draft, feedback, stop, verified, its, forced = None, None, "max_iterations", False, 0, False
        for it in range(1, self.max_iters + 1):
            its, last = it, it == self.max_iters
            try:
                d = await self._decide(st, it, feedback, last)
            except Exception as e:
                yield ev("ERROR", f"planificateur : {e}")
                stop = "error"
                break
            action, reason = d.get("action", "answer"), _short(d.get("reason", ""), 160)
            forced = bool(d.get("forced"))
            args = self._args(st, action, d)
            key = json.dumps([action, args], sort_keys=True)
            cid = st["refs"].get(args.get("case_ref")) if action == "read_case" else None
            # garde-fous : pas d'appel répété, pas de lecture sans fin, pas de réponse sans preuve
            if action != "answer" and key in st["calls"]:
                action, args, reason = "answer", {}, f"{action} déjà exécuté avec ces arguments → passage à la réponse."
            elif cid and st["reads"].get(cid, {}).get("n", 0) >= MAX_READS_PER_CASE:
                action, args = "answer", {}
                reason = f"{d.get('case_ref')} déjà lue {MAX_READS_PER_CASE} fois → passage à la réponse."
            elif action == "answer" and not st["passages"] and not last:
                fk = json.dumps(["search_cases", {"query": query}], sort_keys=True)
                if fk not in st["calls"]:
                    action, args, key = "search_cases", {"query": query}, fk
                    reason = "Aucune preuve disponible : recherche nécessaire avant de répondre."
            feedback = None
            yield ev("DECISION", reason or action, action=action, iteration=it)

            if action == "answer":
                hint, st["hint"] = st["hint"], None
                try:
                    draft = await self._answer(st, hint)
                    yield draft_event(draft, 1)
                    if draft["enough_evidence"] and not draft["citations"]:  # relance sans consommer d'itération
                        retry = (f"Ta réponse précédente ne cite aucun passage reconnu (citations reçues : "
                                 f"{draft['raw_citations']}). Réécris-la en plaçant [C#] ou [E#] après chaque affirmation "
                                 f"et liste ces identifiants exacts dans citations. Identifiants valides : "
                                 f"{', '.join(draft['valid_ids'])}.")
                        draft = await self._answer(st, retry)
                        yield draft_event(draft, 2)
                    chk = await self._verify(st, draft)
                except Exception as e:
                    yield ev("ERROR", f"rédaction ou vérification : {e}")
                    stop = "error"
                    break
                if chk["ok"]:
                    yield ev("CHECK", "Preuves suffisantes : oui — " + " ; ".join(chk["passed"]) + " → réponse finale", ok=True)
                    stop, verified = ("forced_by_budget" if forced else "answered"), True
                    break
                feedback, st["hint"] = " ; ".join(chk["reasons"]), chk["hint"]
                yield ev("CHECK", f"Preuves suffisantes : non — {feedback} → "
                         + ("limite d'étapes atteinte" if last else "nouvelle action"), ok=False)
                continue

            rd = None
            if action == "read_case":
                if not cid:
                    feedback = f"référence de décision inconnue : {args.get('case_ref')}"
                    yield ev("ERROR", feedback, tool=action)
                    continue
                rd = st["reads"].setdefault(cid, {"n": 0, "chunks": set()})
                seen, first = frozenset(rd["chunks"]), rd["n"] == 0
                call = lambda: self.tools.read_case(cid, args["query"], seen, first)  # noqa: E731
                shown = {**args, "case_id": cid}
            elif action == "search_cases":
                call, shown = (lambda: self.tools.search_cases(args["query"], 5)), {**args, "k": 5}
            else:
                call, shown = (lambda: self.tools.external_search(args["query"])), args
            st["calls"].add(key)
            st["log"].append(f"{action}({_short(json.dumps(args, ensure_ascii=False), 70)})")
            st["stats"]["tools"][action] = st["stats"]["tools"].get(action, 0) + 1
            yield ev("TOOL", f"{action}({json.dumps(shown, ensure_ascii=False)})", tool=action, args=shown)
            try:
                res = await asyncio.to_thread(call)
            except Exception as e:  # erreur d'outil visible et gérée : retour au planificateur
                feedback = f"l'outil {action} a échoué ({_short(e, 120)}) : utilise un autre outil ou réponds"
                yield ev("ERROR", f"{action} a échoué : {_short(e, 160)}", tool=action)
                continue
            if rd is not None:  # mémorise les chunks lus pour ne plus les renvoyer
                rd["n"] += 1
                rd["chunks"] |= {p["chunk"] for p in res["passages"] if p.get("chunk") is not None}
            elif action == "search_cases":
                for p in res["passages"]:
                    if p.get("chunk") is not None:
                        st["reads"].setdefault(p["case_id"], {"n": 0, "chunks": set()})["chunks"].add(p["chunk"])
            txt, ids = self._observe(st, action, args, res)
            if action == "read_case" and not ids:
                feedback = f"{args['case_ref']} n'apporte plus de passage nouveau : lis une autre décision ou réponds"
            yield ev("OBSERVATION", txt, tool=action, passages=ids)

        # ---------------- fin : réponse finale ou arrêt contrôlé
        if not verified:
            yield ev("STOP", f"Arrêt sans réponse vérifiée : {stop}", stop_reason=stop)
            text = (f"⚠ Réponse non vérifiée ({_short(feedback or stop, 160)}). Brouillon : {draft['answer']}"
                    if draft and draft["enough_evidence"] else ABSTAIN)
        else:
            text = draft["answer"]
        cited = draft["citations"] if draft else []
        sources = [{**{k: p[k] for k in ("id", "source", "label", "text", "url")}, "cited": p["id"] in cited}
                   for p in st["passages"]]
        case_id = next((p["case_id"] for p in st["passages"] if p["id"] in cited and p["case_id"]), None)
        yield ev("FINAL", text, verified=verified, stop_reason=stop, forced_by_budget=forced, sources=sources,
                 case_id=case_id, stats={**st["stats"], "iterations": its, "latency_s": round(time.perf_counter() - t0, 1)})

    # ------------------------------------------------------------------ baseline : RAG statique du TP2
    async def baseline(self, query: str) -> dict:
        """Une recherche, une rédaction, aucune vérification : point de comparaison."""
        st, t0 = self._new_state(query, None), time.perf_counter()
        res = await asyncio.to_thread(self.tools.search_cases, query, 4)
        for p in res["passages"]:
            self._add(st, "corpus", p["label"], p["text"], p["case_id"])
        draft = await self._answer(st)
        return {"answer": draft["answer"], "citations": draft["citations"], "raw_citations": draft["raw_citations"],
                "stats": {**st["stats"], "latency_s": round(time.perf_counter() - t0, 1)}}