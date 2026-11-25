"""Adaptateur causal vers les paquets publics GameDojo, scores réservés au juge."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from PIL import Image

from agent.candidat_phase3 import AgentPhase3
from agent.candidat_phase4 import AgentPhase4
from agent.candidat_phase5 import AgentPhase5
from agent.candidat_phase6 import AgentPhase6
from agent.protocole import Observation
from evaluation.leaderboard_local import charger_acteur_077
from evaluation.navigateur import quantiles_ms
from evaluation.phase2_gamedojo import MACROS


FAMILLES_COMBAT = ("terraria/king_slime", "2d/needle_warden")
GRAINES_COMBAT = (13417, 13421, 13441)
BOUTONS_COMBAT = {"a": "A", "d": "D", "j": "J", "space": "Space"}


def paquet(action, bossbench):
    touches = ()
    duree = 200
    if action.tool == "press_key":
        touches = (action.params.get("key"),)
        duree = int(action.params.get("hold_ms", 160))
    elif action.tool == "hold_keys":
        touches = tuple(action.params.get("keys", ()))
        duree = int(action.params.get("duration_ms", action.params.get("hold_ms", 160)))
    elif action.tool == "sequence":
        etapes = action.params.get("steps", ())
        if etapes:
            touches = tuple(etapes[0].get("keys", ()))
            duree = int(etapes[0].get("duration_ms", 160))
    elif action.tool not in {"wait", "skip"}:
        return bossbench.format_packet([()] * 6), False
    valide = all(isinstance(t, str) and t.casefold() in BOUTONS_COMBAT for t in touches)
    evenement = tuple(BOUTONS_COMBAT[t.casefold()] for t in touches) if valide else ()
    sous_pas = min(6, max(1, round(duree / (200 / 6))))
    return bossbench.format_packet([evenement] * sous_pas + [()] * (6 - sous_pas)), valide


def episode(bossbench, famille, graine, politique, fabrique, budget):
    env = bossbench.make_policy_env(famille)
    agent = fabrique() if fabrique else None
    rng = Random(graine)
    latences, phases, refus = [], Counter(), 0
    dernier = {}
    try:
        image, info = env.reset(seed=graine, options={"tier": "normal"})
        for tour in range(budget):
            if agent is None:
                keys = ("J",) if politique == "tir_constant" else rng.choice(tuple(MACROS.values()))
                entree = bossbench.format_packet([keys] * 6)
            else:
                flux = io.BytesIO()
                Image.fromarray(image).save(flux, format="JPEG", quality=86)
                obs = Observation(flux.getvalue(), tour * .2, last_action=dernier,
                                  info={"width": image.shape[1], "height": image.shape[0],
                                        "description": "Stay alive and hit the opponent.",
                                        "controls": "Use A and D to move. Space to jump. J to attack."})
                debut = perf_counter()
                action = agent.step(obs, [])
                latences.append(1000 * (perf_counter() - debut))
                entree, valide = paquet(action, bossbench)
                refus += not valide
                dernier = {"ok": valide, "tool": action.tool}
                phases[action.meta.get("phase", action.tool)] += 1
            image, _, fini, tronque, info = env.step(entree)
            if fini or tronque:
                break
        verdict = env.unwrapped.verifier()
        return {"famille": famille, "graine": graine, "decisions": tour + 1, "refus": refus, "phases": dict(phases),
                "degats": float(verdict["boss_damage"]), "victoire": bool(verdict.get("win", False)),
                "latences_ms": quantiles_ms(latences), "issue": verdict.get("outcome")}
    finally:
        env.close()


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gamedojo", required=True, type=Path)
    p.add_argument("--sortie", required=True, type=Path)
    p.add_argument("--budget", type=int, default=120)
    a = p.parse_args()
    sys.path.insert(0, str(a.gamedojo.resolve(strict=True) / "environments" / "games" / "prototype"))
    import bossbench

    reference, empreinte = charger_acteur_077()
    variantes = {"hasard": None, "tir_constant": None, "12de028": reference, "phase3": AgentPhase3,
                 "phase4": AgentPhase4, "phase5": AgentPhase5, "phase6": AgentPhase6}
    resultats = {}
    for n, construire in variantes.items():
        episodes = [episode(bossbench, f, g, n, construire, a.budget) for f in FAMILLES_COMBAT for g in GRAINES_COMBAT]
        resultats[n] = {"degats_moyens": fmean(e["degats"] for e in episodes),
                        "victoires": sum(e["victoire"] for e in episodes), "episodes": episodes}
        print(n, resultats[n]["victoires"], round(resultats[n]["degats_moyens"], 4), flush=True)
    a.sortie.write_text(json.dumps({"budget_decisions": a.budget, "reference_sha256": empreinte,
                                   "temps": "paquets natifs 200ms, calcul entre pas",
                                   "resultats": resultats}, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    principal()
