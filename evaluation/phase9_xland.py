"""Transfert des compétences conditionnelles vers des scènes XLand RGB."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from agent.affordances_spatiales import AgentAffordances, AgentAffordancesApprises
from evaluation.phase5_xland_rgb import DecodeurGrilleRGB, episode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", required=True, type=Path)
    a = p.parse_args()
    plan = json.loads(Path(__file__).with_name("protocole_phase9_xland.json").read_text(encoding="utf-8-sig"))
    encodeur = DecodeurGrilleRGB()
    resultats = {}
    for nom, fabrique in (("reference", AgentAffordances), ("effets_appris", AgentAffordancesApprises)):
        essais = []
        for famille, but in plan["familles"]:
            for g in plan["graines"]:
                essais.append(episode(famille, but, g, plan["budget"], "dependances_rgb", encodeur, fabrique=fabrique))
            print(nom, famille, sum(e["reussite"] for e in essais if e["famille"] == famille), flush=True)
        compte = Counter()
        for e in essais:
            compte.update(e["diagnostic"])
        resultats[nom] = {"episodes": essais, "succes": sum(e["reussite"] for e in essais),
                          "moyenne": fmean(e["score"] for e in essais), "diagnostic": dict(compte)}
    d = {"protocole": plan, "resultats": resultats}
    a.sortie.write_text(json.dumps(d, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
