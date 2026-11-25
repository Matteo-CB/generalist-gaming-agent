"""Banc GameWorld à cadence réelle, résultats appariés et métriques plafonnées."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from statistics import fmean, median

from evaluation.phase4_gameworld import mesurer
from evaluation.phase7_combat import intervalle_paire

CAS_PHASE7 = {
    "developpement": (("13_flappy-bird", "13_01", (42, 15413)),
                       ("15_google-snake", "15_01", (42, 15427)),
                       ("07_chrome-dino", "07_01", (42, 15439)),
                       ("09_cubefield", "09_01", (42, 15443))),
    "confirmation": (("05_breakout", "05_03", (15511,15527,15541)),
                     ("10_doodle-jump", "10_02", (42,)),
                     ("10_doodle-jump", "10_05", (42,)),
                     ("01_2048", "01_01", (15551,15559)),
                     ("16_hextris", "16_01", (15569,15581))),
}
PROTOCOLE = {
    "normalisation": "progression native du juge, bornée [0,1]. Les succès mettent le score normalisé à 1.",
    "echec_complet": "progression native nulle",
    "score_agrege": "moyenne des cas, d'abord moyenne des graines au sein d'un cas",
    "regression_significative": "perte moyenne >= .10 sur une famille réservée",
    "cadence_s": .2,
    "budget_selection": "un seul budget identique par cas et graines appariées",
}


def agreger(cas, politiques):
    resultats = {}
    for n in politiques:
        valides = [b for b in cas if "banc" in b]
        groupes = [[e["progression"] for e in b["banc"]["episodes"] if e["politique"] == n] for b in valides]
        groupes = [[float(max(0, min(1, v))) for v in g if v is not None] for g in groupes]
        par_cas = [fmean(g) for g in groupes if g]
        aligne = [v for g in groupes for v in g]
        if aligne:
            resultats[n] = {"episodes": len(aligne), "moyenne": fmean(par_cas), "mediane": median(aligne),
                            "echecs_complets": sum(v == 0 for v in aligne),
                            "iqm_par_cas": iqm(par_cas), "par_cas": par_cas}
    if "acgx2" in resultats:
        for n, g in resultats.items():
            if n != "acgx2":
                diff = [x - y for x, y in zip(g["par_cas"], resultats["acgx2"]["par_cas"], strict=True)]
                g["ic95_paire_par_cas"] = intervalle_paire(diff)
    return resultats


def iqm(valeurs):
    n = len(valeurs)
    return sum(v * max(0., min(i + 1, .75*n) - max(i, .25*n))
               for i, v in enumerate(sorted(valeurs))) / (.5*n)


def campagne(source, lot, budget, variantes, port, *, lecture=None, politiques_externes=None):
    cas = []
    for game, tache, graines in lot:
        sorties = []
        for graine in graines:
            item = {"jeu": game, "tache": tache, "graine": graine}
            try:
                sorties.append(asyncio.run(mesurer(source, game, [graine], budget, [tache], variantes,
                                                  port, True, True, politiques_externes, lecture)))
            except (RuntimeError, ValueError, KeyError) as exc:
                item["erreur"] = str(exc).splitlines()[0][:250]
                cas.append(item)
                print(game, tache, graine, "inexploitable", item["erreur"], flush=True)
        if sorties:
            fusion = sorties[0]
            for autre in sorties[1:]:
                fusion["episodes"].extend(autre["episodes"])
            cas.append({"jeu": game, "tache": tache, "banc": fusion})
    return {"protocole": PROTOCOLE, "budget_decisions": budget, "cas": cas, "resultats": agreger(cas, variantes)}


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", required=True, type=Path)
    p.add_argument("--sortie", required=True, type=Path)
    p.add_argument("--lot", choices=tuple(CAS_PHASE7), default="developpement")
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--port", type=int, default=8376)
    p.add_argument("--variantes", nargs="+", default=("hasard", "acgx2", "acgx3"))
    p.add_argument("--captures", type=Path)
    a = p.parse_args()
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    captures = a.captures.resolve() if a.captures else None
    if captures:
        captures.mkdir(exist_ok=True)
    os.chdir(source)
    sys.path.insert(0, str(source))
    def lecture(nom, tache, graine, politique, tour, obs, action):
        if captures and politique == "acgx3" and graine == 42 and tour in {0, 1, 2, 5, 8, 12, 18}:
            (captures / f"{nom}-{tour:02}.jpg").write_bytes(obs.image)
    doc = campagne(source, CAS_PHASE7[a.lot], a.budget, a.variantes, a.port, lecture=lecture)
    sortie.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    principal()
