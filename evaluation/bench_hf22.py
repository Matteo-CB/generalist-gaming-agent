"""Run the frozen Phase 22 arms through a pinned, metered HF vision route."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path
from statistics import median
from types import ModuleType

import requests
from PIL import Image

ROUTER = "https://router.huggingface.co/v1/chat/completions"
MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
PROVIDER = "parasail"
EXPECTED = {"22-top": "df567944a732f3ff01e11f97a3e3fece3e2c45a34a8abd9081c2f0ffbde691b0",
            "22-plus": "04fb825cc5eea268d7814ac9c5bf4d3e42207736b98ee48c4f343ec135e16d7b"}
INPUT_PRICE, OUTPUT_PRICE = Decimal(".80"), Decimal("1.00")
CONTEXT_LIMIT = 128000
HARD_LIMIT = Decimal("4.50")
PROBE_RESERVE = Decimal(".009")
BRAS = ("22-top", "22-plus")


def price(prompt, completion):
    return (INPUT_PRICE*prompt+OUTPUT_PRICE*completion)/1_000_000


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


class Trace:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def add(self, data):
        with self.lock, self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n")
            file.flush()


class Budget:
    """Reserve a full provider context per outstanding or uncertain request."""
    def __init__(self, limit, trace):
        if not PROBE_RESERVE < limit <= HARD_LIMIT:
            raise ValueError("Budget outside the authorized range")
        self.limit, self.trace = limit, trace
        self.reserved = PROBE_RESERVE
        self.actual = Decimal(0)
        self.lock = threading.Lock()
        self.stopped = ""
        self.count = 0

    def before(self, max_tokens, episode):
        reserve = price(CONTEXT_LIMIT, max_tokens)
        with self.lock:
            if self.stopped or self.reserved+reserve > self.limit:
                self.stopped = self.stopped or "budget"
                raise RuntimeError("HF budget stopped")
            self.count += 1
            self.reserved += reserve
            self.trace.add({"id":self.count,"episode":episode,"reserved_usd":str(reserve),"status":"reserved"})
            return self.count, reserve

    def after(self, ticket, usage=None, *, rejected=False):
        ident, reserve = ticket
        upper = reserve
        actual = None
        with self.lock:
            if rejected:
                upper, actual = Decimal(0), Decimal(0)
            elif usage is not None:
                prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if type(prompt) is int and type(completion) is int and min(prompt,completion)>=0:
                    upper = price(prompt,completion)
                    actual = Decimal(str(usage.get("cost", upper)))
                    if not actual.is_finite() or actual < 0:
                        actual, upper = None, reserve
                    elif upper > reserve or actual > reserve:
                        self.stopped = "pricing_or_context_changed"
                    if actual is not None:
                        upper = max(upper,actual)
            if actual is None:
                self.stopped = self.stopped or "billing_unconfirmed"
            else:
                self.actual += actual
            self.reserved += upper-reserve
            self.trace.add({"id":ident,"status":"settled" if actual is not None else "uncertain",
                            "usage":usage,"reported_or_list_usd":str(actual) if actual is not None else None,
                            "conservative_usd":str(upper)})
            return actual


def wire_prompt(messages, token):
    """Retain the exact text. Record image identity and geometry without base64 payloads."""
    result = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content,str):
            content = [{"type":"text","text":content}]
        parts = []
        for part in content:
            if part["type"]=="text":
                parts.append({"type":"text","text":part["text"].replace(token,"[REDACTED]")})
            elif part["type"]=="image_url":
                data = base64.b64decode(part["image_url"]["url"].split(",",1)[1])
                with Image.open(io.BytesIO(data)) as img:
                    size = img.size
                parts.append({"type":"image","size":size,"sha256":hashlib.sha256(data).hexdigest()})
        result.append({"role":msg["role"],"content":parts})
    return result


class Router:
    def __init__(self, budget, token, trace, episode):
        self.budget, self.token, self.trace, self.episode = budget, token, trace, episode
        self.play_time = 0.
        self.dt_views = None
        self.running = False
        self.api_slot = budget.api_slot

    def __call__(self, req, timeout):
        data = json.loads(req.data)
        compact = data.get("stop")==["\n"]
        calm = data["max_tokens"]==160
        role = "actor" if compact or calm else "coach"
        # These fields belong to the local SGLang adapter. Qwen2.5-VL has no thinking switch.
        body = {k:v for k,v in data.items() if k in ("messages","max_tokens","temperature","top_p","stop")}
        body["model"] = f"{MODEL}:{PROVIDER}"
        messages = wire_prompt(body["messages"],self.token)
        row = {"episode":self.episode,"t":self.play_time,"role":role,"calm":calm,
               "view_dt_s":self.dt_views if role=="actor" else None,"messages":messages,
               "max_tokens":body["max_tokens"]}
        gate = time.perf_counter()
        with self.api_slot:
            ticket = self.budget.before(body["max_tokens"],self.episode)
            row["id"] = ticket[0]
            row["queue_ms"] = (time.perf_counter()-gate)*1000
            start = time.perf_counter()
            try:
                response = requests.post(ROUTER,headers={"Authorization":"Bearer "+self.token},
                                         json=body,timeout=(min(4,timeout),timeout),allow_redirects=False)
                row["http_status"] = response.status_code
                row["latency_ms"] = (time.perf_counter()-start)*1000
                rejected = response.status_code in (400,401,403,404,413,422,429)
                if not response.ok:
                    self.budget.after(ticket,rejected=rejected)
                    if response.status_code != 429:
                        self.budget.stopped = self.budget.stopped or "provider_rejected"
                    row["error"] = "rejected" if rejected else "http_uncertain"
                    if response.status_code==429:
                        time.sleep(.8)
                    raise RuntimeError("HF response refused")
                answer = response.json()
                usage = answer.get("usage")
            except (requests.RequestException, ValueError):
                if "error" not in row:
                    self.budget.after(ticket)
                row["error"] = "transport_or_invalid_response"
                raise RuntimeError("HF response unavailable") from None
            else:
                actual = self.budget.after(ticket,usage)
                row["usage"] = usage
                row["cost_usd"] = str(actual) if actual is not None else None
                row["model"] = answer.get("model")
                row["provider"] = answer.get("provider")
                first = answer["choices"][0]
                reply = first["message"].get("content") or ""
                row["reply"] = reply.replace(self.token,"[REDACTED]")
                row["finish_reason"] = first.get("finish_reason")
                return io.BytesIO(response.content)
            finally:
                row.setdefault("latency_ms",(time.perf_counter()-start)*1000)
                self.trace.add(row)


def module(bras):
    from notebooks.generer_phase22 import code22
    source = code22(preset=bras) if bras=="22-plus" else code22()
    if hashlib.sha256(source.encode()).hexdigest()!=EXPECTED[bras]:
        raise ValueError(f"{bras} does not match the frozen notebook source")
    m = ModuleType("hf22_"+bras.replace("-","_"))
    sys.modules[m.__name__] = m
    exec(compile(source,m.__name__,"exec"),m.__dict__)
    return m


def party(bras, game_id, seed, duration, mod, budget, token, calls, ticks):
    from evaluation.score_public_phase13 import score_jeu13
    from gga.game import Game

    ident = f"{bras}/{game_id}/{seed}"
    os.environ["GGA_SEED"] = str(seed)
    transport = Router(budget,token,calls,ident)
    agent = mod.Agent(mod.Client22(ouvrir=transport))
    game = Game(game_id)
    row = {"id":ident,"bras":bras,"jeu":game_id,"graine":seed,"budget_s":duration}
    last, refused, decisions, exceptions = 0., 0, 0, 0
    start = time.perf_counter()
    try:
        game.initialize({"minutes":duration/60,"wall_s":duration+85})
        tools = game.tools()
        while not budget.stopped and not game.is_terminal():
            obs = game.get_observation()
            if game.is_terminal() or obs.info.get("remaining_s")==0:
                break
            last = transport.play_time = obs.elapsed_s
            if len(agent.images)>0:
                bounds = (.30,1.35) if agent.fenetre_vues_large else (.45,.75)
                ages = [last-t for t,_ in reversed(agent.images)
                        if bounds[0]<=last-t<=bounds[1] and t>=max(agent.rupture_t,agent.mort_t)]
                transport.dt_views = (min(ages,key=lambda dt:abs(dt-.55)) if agent.fenetre_vues_large
                                      else ages[0]) if ages else None
            else:
                transport.dt_views = None
            tick = time.perf_counter()
            action = agent.step(obs,tools)
            took = (time.perf_counter()-tick)*1000
            outcome = game.handle_tool(action.tool,action.params)
            refuse = (outcome.get("ok") is False or outcome.get("accepted") is False) and not game.is_terminal()
            refused += refuse
            decisions += 1
            exceptions += action.meta.get("phase22")=="erreur"
            ticks.add({"episode":ident,"t":last,"tool":action.tool,"params":action.params,
                       "step_ms":took,"refused":refuse,"score_visible_reader":game.best_value,
                       "meta":action.meta.get("phase22"),"menu":agent.menu is not None})
    except Exception as exc:
        row["erreur"] = type(exc).__name__
    finally:
        game.stop()
        if agent.coach.fil is not None:
            agent.coach.fil.join(timeout=48)
    return {**row,"dernier_t_s":last,"refus_sdk":refused,"decisions":decisions,"exceptions":exceptions,
            "duree_murale_s":time.perf_counter()-start,"score_local":score_jeu13(game,None,duration),
            "stats":agent.bilan22(),"budget_stop":budget.stopped or None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--limit",type=Decimal,default=HARD_LIMIT)
    parser.add_argument("--seeds",type=int,choices=(1,2),default=1)
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("HF_TOKEN must be set in the process environment")
    from evaluation.banc_elargi22 import GRAINES_INEDITS20, JEUX_CORE22, installer22
    if len(JEUX_CORE22)!=9:
        raise ValueError("Unexpected validation corpus")
    modules = {arm:module(arm) for arm in BRAS}
    installer22()
    os.environ.setdefault("GGA_HEADLESS","1")
    args.output.mkdir(parents=True,exist_ok=False)
    calls,ticks = (Trace(args.output/name) for name in ("calls.jsonl","ticks.jsonl"))
    money = Budget(args.limit,Trace(args.output/"billing.jsonl"))
    money.api_slot = threading.Lock()
    report = {"model":MODEL,"provider":PROVIDER,"route":"HF Inference Providers","sha256":EXPECTED,
              "transport":{"serialized_api_requests":True,"network_latency_in_decision_loop":True},
              "rates_usd_per_million":{"prompt":str(INPUT_PRICE),"completion":str(OUTPUT_PRICE)},
              "budget_cap_usd":str(args.limit),"probe_reserve_usd":str(PROBE_RESERVE),
              "jeux":JEUX_CORE22,"graines_prevues":GRAINES_INEDITS20[:args.seeds],"episodes":[]}
    duration = 120
    cost_per_episode = []
    try:
        for i,seed in enumerate(GRAINES_INEDITS20[:args.seeds]):
            if i and money.reserved+max(cost_per_episode,default=args.limit)*len(JEUX_CORE22)*2>args.limit:
                report["second_seed_skipped"] = "projected_budget"
                break
            for n,game in enumerate(JEUX_CORE22):
                for arm in (BRAS if (n+i)%2==0 else BRAS[::-1]):
                    if money.stopped:
                        return
                    debut = money.reserved
                    e = party(arm,game,seed,duration,modules[arm],money,token,calls,ticks)
                    e["cout_conservateur_usd"] = str(money.reserved-debut)
                    cost_per_episode.append(money.reserved-debut)
                    report["episodes"].append(e)
                    print(json.dumps({k:v for k,v in e.items() if k!="stats"},ensure_ascii=False),flush=True)
                    report["conservative_usd"] = str(money.reserved)
                    report["total_reported_or_list_usd"] = str(money.actual)
                    dump(args.output/"duel.json",report)
    finally:
        report["conservative_usd"] = str(money.reserved)
        report["total_reported_or_list_usd"] = str(money.actual)
        report["budget_stop"] = money.stopped or None
        dump(args.output/"duel.json",report)


if __name__=="__main__":
    main()
