"""DAgger à poids, labels et mises à jour appariés pour l'acteur compact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.phase5_distillation import (
    ActeurCompact, COMMANDES_COMPACTES, enseignant, entrees, exemples, tester, trajectoires,
)


def etiqueter_sur_politique(rng, nombre, eleve, melange):
    erreur, reponse = exemples(rng, nombre, (.022, .045))
    corpus, etiquettes = [], []
    for _ in range(22):
        x = entrees(erreur, reponse, True)
        y = enseignant(erreur, reponse)
        commande = np.where(rng.random(nombre) < melange, y, eleve.agir(x))
        corpus.append(x)
        etiquettes.append(y)
        erreur -= np.einsum("nij,nj->ni", reponse, COMMANDES_COMPACTES[commande])
    return np.concatenate(corpus), np.concatenate(etiquettes)


def mesurer_dagger(avec_dagger):
    rng = np.random.default_rng(9701)
    x, y = trajectoires(rng, 300, (.022, .045), True)
    banque = [(x, y)]
    eleve = ActeurCompact(np.random.default_rng(9713))
    for phase in range(3):
        if phase:
            banque.append(etiqueter_sur_politique(rng, 150, eleve, (0.30 if phase == 1 else 0.08) if avec_dagger else 1.))
        x, y = (np.concatenate([b[i] for b in banque]) for i in (0, 1))
        for _ in range(220):
            ids = rng.integers(0, len(x), 128)
            eleve.apprendre(x[ids], y[ids])
    t, a = trajectoires(np.random.default_rng(9781), 240, (.045, .064), True)
    return {"echantillons": len(x), "parametres": sum(a.size for a in vars(eleve).values()), "mises_a_jour": 660,
            "accord_sur_captures_enseignant": float(np.mean(eleve.agir(t) == a)),
            "boucle_fermee": tester(lambda e, r: eleve.agir(entrees(e, r, True)), np.random.default_rng(9817))}


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", required=True, type=Path)
    a = p.parse_args()
    resultats = {"imitation": mesurer_dagger(False), "dagger": mesurer_dagger(True),
                 "enseignant": tester(enseignant, np.random.default_rng(9817))}
    a.sortie.write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print({k: v.get("boucle_fermee", v)["reussites"] for k, v in resultats.items()})


if __name__ == "__main__":
    principal()
