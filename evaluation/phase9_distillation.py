"""Distillation de trajectoires chronologiques d'apprentissage à budgets bornés."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.phase9_jaxtari import creer, distiller_trajectoires, entrainer, evaluer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(Path(__file__).with_name("protocole_phase9_distillation.json").read_text(encoding="utf-8-sig"))
    envs = {nom: creer(nom) for nom in plan["validation"]}
    journal = []
    enseignant, courbe = entrainer(envs["pong"], plan, "ppo", journal=journal)
    eleve, imitation = distiller_trajectoires(journal, envs["pong"][3], 83)
    preuves = {"protocole": plan, "courbe_enseignant": courbe, "courbe_eleve": imitation, "jeux": {}}
    for jeu, env in envs.items():
        r = {}
        for nom, p, memoire in (("hasard", None, False), ("enseignant", enseignant, False),
                                ("eleve_reinitialise", eleve, False), ("eleve_memoire", eleve, True)):
            r[nom] = evaluer(env, p, nom, plan["graines_validation"], plan["evaluation_decisions"],
                             episodes=plan["tentatives"], conserver=memoire)
            print(jeu, nom, r[nom], flush=True)
        preuves["jeux"][jeu] = r
        a.sortie.write_text(json.dumps(preuves, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
