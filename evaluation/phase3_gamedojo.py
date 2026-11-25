"""Compare des experts sur deux familles GameDojo, à paquets de 200 ms."""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.arbitrage_experts import Proposition
from agent.explorateur_ecran import ExplorateurEcran
from evaluation.phase2_gamedojo import MACROS, demander
from outils.lancer_shinka_phase2 import attendre


CAS = ("terraria/king_slime", "2d/needle_warden")
GRAINES = (7457, 7459, 7477)
BUDGET = 120


def jouer(bossbench, famille, graine, politique, base=None):
    env = bossbench.make_policy_env(famille)
    a = ExplorateurEcran(tuple(MACROS), graine, experts=politique != "memoire")
    hasard = random.Random(graine)
    actions, desaccords, demandes = [], 0, 0
    pending = None
    try:
        image, info = env.reset(seed=graine, options={"tier": "normal"})
        with ThreadPoolExecutor(max_workers=1) as travaux:
            for frame in range(BUDGET):
                proposition = None
                if pending and pending[1].done():
                    date, futur = pending
                    prediction, _ = futur.result()
                    if prediction is not None:
                        proposition = Proposition("neuronal", prediction, .90, date, 7)
                    else:
                        desaccords += 1
                    pending = None
                if base and frame % 12 == 0 and pending is None:
                    pending = frame, travaux.submit(demander, base, image.copy())
                    demandes += 1
                commande = hasard.choice(tuple(MACROS)) if politique == "hasard" else a.step(image, proposition)
                actions.append(commande)
                paquet = bossbench.format_packet([MACROS[commande]] * 6)
                image, _, fini, tronque, info = env.step(paquet)
                if fini or tronque:
                    break
            if pending:
                pending[1].cancel()
        verdict = env.unwrapped.verifier()
        return {
            "famille": famille, "graine": graine, "decisions": len(actions),
            "degats": float(verdict["boss_damage"]), "victoire": bool(verdict.get("win", False)),
            "issue_native": verdict.get("outcome"), "simule_s": float(info["timing"]["elapsed_seconds"]),
            "diagnostic": "plafond" if len(actions) == BUDGET else str(verdict.get("outcome")),
            "conseils_demandes": demandes, "conseils_invalides": desaccords,
            "experts": dict(a.arbitre.selections), "propositions_ecartees": dict(a.arbitre.rejets),
            "images_recurrentes": a.recurrences,
        }
    finally:
        env.close()


def comparer(bossbench, base):
    r = {}
    modes = ("hasard", "memoire", "experts", "experts_neuronal") if base else ("hasard", "memoire", "experts")
    for mode in modes:
        r[mode] = []
        for nom in CAS:
            for graine in GRAINES:
                e = jouer(bossbench, nom, graine, mode, base if mode == "experts_neuronal" else None)
                r[mode].append(e)
                print(mode, nom, graine, e["decisions"], e["degats"], flush=True)
    return r


def local(args, bossbench):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    opts = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    lancement = [
        str(args.serveur.resolve(strict=True)), "-m", str(args.modele.resolve(strict=True)),
        "--mmproj", str(args.projecteur.resolve(strict=True)), "--alias", "joueur",
        "--host", "127.0.0.1", "--port", str(port), "-c", "1536", "-ngl", "99", "--parallel", "1",
    ]
    proc = subprocess.Popen(lancement, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, **opts)
    try:
        attendre(base, proc)
        return comparer(bossbench, base)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gamedojo", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    for nom in ("serveur", "modele", "projecteur"):
        p.add_argument("--" + nom, type=Path)
    a = p.parse_args()
    fourni = (a.serveur, a.modele, a.projecteur)
    if any(fourni) and not all(fourni):
        p.error("Fournir ensemble le serveur, le modèle et le projecteur.")
    sys.path.insert(0, str(a.gamedojo.resolve(strict=True) / "environments" / "games" / "prototype"))
    import bossbench

    r = local(a, bossbench) if all(fourni) else comparer(bossbench, None)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    a.sortie.write_text(json.dumps({
        "budget_actions": BUDGET, "temps": "paquets natifs de 200 ms, simulation en pause pendant calcul",
        "graine_env": GRAINES, "modele": a.modele.name if a.modele else None, "resultats": r,
    }, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
