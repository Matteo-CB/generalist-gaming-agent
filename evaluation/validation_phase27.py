"""Measure the exact standalone Phase 27 sources with the official SDK relay and the 125B tokenizer.

Two things are proven before any GPU is paid for: every action the agent sends is one the official relay
accepts (32 games, 768 decisions), and its largest requests fit the engine: the player's in the context of the
plain engine, the coach's conversation in the 64k context of the Phase 27 engine, a cut included.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from evaluation.bench_hf_rtx6000 import write_json
from evaluation.validation_phase24 import mesurer_jetons, verifier_relais
from evaluation.validation_phase26 import _image
from notebooks.generer_phase27 import BRAS27, MOTEUR_A27, code_bras27

CONTEXTE27 = int(MOTEUR_A27["remplacer"]["--context-length"][0])


class _Reponse:
    def __init__(self, data):
        self.data, self.status = data, 200

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def requetes27(source):
    """The largest requests the agent sends: the player's with long notes, three lessons and every warning, the
    coach's first turn with its four pictures, and an audit turn with the journal's digest."""
    module = ModuleType("validation_assemblee27")
    sys.modules[module.__name__] = module
    exec(compile(source, "phase27-agent.py", "exec"), module.__dict__)
    corps = []

    def ouvrir(requete, timeout):
        demande = json.loads(requete.data)
        corps.append(demande)
        acteur = demande.get("stop") == ["\n"]
        message = {"content": "hold ArrowRight 250" if acteur else (
            "STATE: playing\nSCREEN: "+"a wide field with many things. "*12+"\nSCORE: 12500\nLEARNED: "
            + "the arrows move the player one step. "*10+"\nPLAN: "+"go right, then up, avoid the red things. "*9
            + "\nMODE: live\nACT: hold ArrowRight 400\nREFLECT: "+"I was hit from above: step aside earlier. "*4)}
        if not acteur:
            message["reasoning_content"] = "The picture shows a field. "*40
        return _Reponse(json.dumps({"choices": [{"message": message, "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 3000, "completion_tokens": 300}}).encode())

    agent = module.Agent(module.Client27(ouvrir=ouvrir))
    jpeg = _image()
    info = {"width": 1600, "height": 1000, "fps": 20, "grid_frames": 4, "remaining_s": 600.,
            "controls": ("Click START. Use the arrow keys or WASD to walk and the mouse to aim; hold the left button "
                         "to fire. Press 1, 2 or 3 to use an item, Space to jump and Enter to confirm. "*3)[:1100],
            "description": ("Explore the visible terrain, collect the resources, bring them back and use the exit. "
                            "Score is the value of what was delivered; maximize it. "*5)[:1100]}
    try:
        for i in range(60):                                  # twelve seconds: the start step, replies, a coach turn
            t = round(.2*i, 2)
            obs = SimpleNamespace(image=jpeg, elapsed_s=t, info={**info, "remaining_s": 600.-t},
                                  frames=[(t, jpeg)], held={}, program_left_s=0., last_action={"ok": True}, frame=4*i)
            agent.step(obs, [])
            if agent.coach.fil is not None:
                agent.coach.fil.join(10)
        for k in range(3):
            agent.notes27.noter(5.+k, f"lesson {k}: "+"I was hit from above, step aside earlier next time. "*4)
        agent.fige, agent.sans_effet = 7, {"*": set()}
        t = 150.                                             # a quarter of the game: the audit is due
        for i in range(8):
            obs = SimpleNamespace(image=jpeg, elapsed_s=t+.2*i, info={**info, "remaining_s": 450.-.2*i},
                                  frames=[(t+.2*i, jpeg)], held={}, program_left_s=0., last_action={"ok": False, "error": "refused: too many keys"},
                                  frame=3000+4*i)
            agent.step(obs, [])
            if agent.coach.fil is not None:
                agent.coach.fil.join(10)
    finally:
        agent.fermer()
    acteurs = [c for c in corps if c.get("stop") == ["\n"]]
    coachs = [c for c in corps if c.get("stop") != ["\n"]]
    plus_long = max(acteurs, key=lambda c: len(json.dumps(c["messages"])))
    yield "actor", False, plus_long["max_tokens"], plus_long["messages"]
    yield "coach premier tour", True, coachs[0]["max_tokens"], coachs[0]["messages"]
    audits = [c for c in coachs if "AUDIT:" in c["messages"][-1]["content"][-1]["text"]]
    if not audits:
        raise ValueError("The audit turn was not asked")
    yield "coach audit", True, audits[-1]["max_tokens"], [audits[-1]["messages"][0], audits[-1]["messages"][-1]]


def jetons27(source, tokenizer, coupe):
    """Tokens of the largest requests, and what is left of each context. A coach call may follow a conversation
    of `coupe` tokens (the cut comes after), so that much is added to its largest turn."""
    mesure = mesurer_jetons(source, tokenizer, requetes=requetes27)
    appels = mesure["appels"]
    acteur = next(x for x in appels if x["role"] == "actor")
    tours = [x for x in appels if x["role"].startswith("coach")]
    pire = max(tours, key=lambda x: x["total"])
    return {"appels": appels, "acteur_total": acteur["total"], "marge_acteur_8k": 8192-acteur["total"],
            "coach_tour_max": pire["total"], "contexte": CONTEXTE27,
            "marge_coach": CONTEXTE27-(coupe+pire["total"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sorties", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--bras", nargs="*", default=[*BRAS27, "27-final"])
    args = parser.parse_args()
    args.sorties.mkdir(parents=True, exist_ok=True)
    from agent.phase27 import CONVO_COUPE27
    for nom in args.bras:
        source = code_bras27(nom)
        jetons = jetons27(source, args.tokenizer, CONVO_COUPE27)
        relais = verifier_relais(source)
        assert jetons["marge_acteur_8k"] >= 4000 and jetons["marge_coach"] >= 4000, jetons
        assert relais["ok"] and relais["parties_reconnues"] == 32 and relais["tours"] == 768
        assert relais["actions_refusees"] == 0
        write_json(args.sorties/f"{nom}-validation.json", {
            "source_sha256": sha256(source.encode()).hexdigest(), "moteur": MOTEUR_A27["nom"], "jetons": jetons,
            "relais": relais})
        print(nom, jetons["acteur_total"], jetons["marge_acteur_8k"], jetons["coach_tour_max"], jetons["marge_coach"],
              relais["parties_reconnues"], relais["tours"], relais["actions_refusees"], flush=True)


if __name__ == "__main__":
    main()
