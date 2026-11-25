"""Compare une sélection en ligne de réflexes à chaque ablation statique."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agent.reflexes_recherche import Politique, ReflexeVisuel
from evaluation.recherche_environnements import Famille, mesurer
from entrainement.laboratoire import empreintes


class SelectionEnLigne:
    def __init__(self, politiques: list[Politique]) -> None:
        self.politiques = tuple(politiques)
        self.changements = 0
        self.reinitialiser()

    def reinitialiser(self) -> None:
        self.acteurs = [ReflexeVisuel(p) for p in self.politiques]
        self.actuel = 0
        self.reussites = np.ones(len(self.politiques))
        self.echecs = np.ones(len(self.politiques))
        self.alea = np.random.default_rng(115)
        self.derniere = None
        self.tour = 0
        self.temps = -1.0

    def step(self, obs, outils):
        if obs.elapsed_s < self.temps or (obs.elapsed_s == self.temps and not obs.last_action):
            self.reinitialiser()
        self.temps = obs.elapsed_s
        actions = [a.step(obs, outils) for a in self.acteurs]
        source = self.acteurs[0]
        if actions[0].meta.get("phase") != "recherche_repli":
            distance = float(np.linalg.norm(source.cible - source.position))
            if self.derniere is not None and obs.last_action.get("ok") is True:
                cible, ancienne = self.derniere
                if float(np.linalg.norm(cible - source.cible)) <= .1:
                    progres = float(np.clip(.5 + (ancienne - distance) * 8, 0, 1))
                    self.reussites[self.actuel] += progres
                    self.echecs[self.actuel] += 1 - progres
            self.derniere = source.cible, distance
        else:
            self.derniere = None
        self.tour += 1
        if self.tour % 6 == 0 and self.derniere is not None:
            prochain = int(np.argmax(self.alea.beta(self.reussites, self.echecs)))
            self.changements += prochain != self.actuel
            self.actuel = prochain
            for valeurs in (self.reussites, self.echecs):
                valeurs[:] = 1.0 + .91 * (valeurs - 1.0)
        mouvement = self.acteurs[self.actuel].action
        for acteur in self.acteurs:
            acteur.action = mouvement
        return actions[self.actuel]


def comparer(source: dict) -> dict:
    familles = (
        Famille("inversion_glissante", .67, rotation=-.74, change=True, vitesse_cible=.014),
        Famille("poursuite_avec_freinage", .76, vent=.009, vitesse_cible=.017, atterrissage=True),
        Famille("derive_et_axes_croises", .84, rotation=.52, vent=.013),
    )
    graines = (2203, 2207, 2213, 2221, 2237, 2239)
    configurations = source["configurations_arretees"]
    armes = [
        Politique.lire(configurations[nom]) for nom in ("reflexe_pd", "aleatoire", "sans_anticipation")
    ]
    avant = empreintes()
    instances = []

    def fabriquer():
        a = SelectionEnLigne(armes)
        instances.append(a)
        return a

    variantes = {"thompson": fabriquer}
    variantes.update((nom, lambda p=p: ReflexeVisuel(p)) for nom, p in zip(("pd", "predictif", "hybride"), armes))
    essais = {nom: mesurer(fabrique, familles, graines, 100) for nom, fabrique in variantes.items()}
    if empreintes() != avant:
        raise RuntimeError("Sources modifiées pendant l'A/B.")
    return {
        "provenance_evaluateur": avant, "graines": graines, "essais": essais,
        "changements_de_controleur": sum(a.changements for a in instances),
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rapport", required=True, type=Path)
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.rapport.read_text(encoding="utf-8"))
    donnees = comparer(source)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(donnees, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for nom, essai in donnees["essais"].items():
        print(nom, round(essai["moyenne"], 4), essai["echecs"], essai["refus"])


if __name__ == "__main__":
    principal()
