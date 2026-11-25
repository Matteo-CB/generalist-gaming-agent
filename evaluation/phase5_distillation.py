"""Pilote de distillation d'un contrôleur direct sur des trajectoires procédurales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.navigateur import quantiles_ms


COMMANDES_COMPACTES = np.array(((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)))


def exemples(rng, nombre, bornes):
    transformations = np.array([np.linalg.matrix_power(np.array(((0, -1), (1, 0))), k) for k in range(4)])
    vitesse = rng.uniform(*bornes, size=(nombre, 1, 1))
    reponse = transformations[rng.integers(0, 4, nombre)] * vitesse
    avantage = rng.uniform(-.65, .65, (nombre, 2))
    return avantage, reponse


def entrees(erreur, reponse, repere=False):
    if repere:
        coordonnees = np.einsum("nji,nj->ni", reponse, erreur) / np.sum(reponse[:, :, 0] ** 2, axis=1)[:, None]
        erreur = np.tanh(coordonnees * .32) * .6
    return np.concatenate((erreur * 5, reponse.reshape(len(erreur), 4) * 22), axis=1)


def enseignant(erreur, reponse):
    effets = reponse @ COMMANDES_COMPACTES.T
    couts = np.linalg.norm(erreur[:, :, None] - effets, axis=1)
    return np.argmin(couts, axis=1)


class ActeurCompact:
    def __init__(self, rng):
        self.w = rng.normal(0, .23, (6, 48))
        self.b = np.zeros(48)
        self.v = rng.normal(0, .18, (48, 5))
        self.c = np.zeros(5)

    def sorties(self, x):
        h = np.tanh(x @ self.w + self.b)
        return h, h @ self.v + self.c

    def apprendre(self, x, y):
        h, logits = self.sorties(x)
        r = np.exp(logits - logits.max(axis=1, keepdims=True))
        r /= r.sum(axis=1, keepdims=True)
        r[np.arange(len(y)), y] -= 1
        r /= len(y)
        gradient = (r @ self.v.T) * (1 - h**2)
        self.w -= .115 * (x.T @ gradient)
        self.b -= .115 * gradient.sum(axis=0)
        self.v -= .115 * (h.T @ r)
        self.c -= .115 * r.sum(axis=0)

    def agir(self, x):
        return np.argmax(self.sorties(x)[1], axis=1)


def trajectoires(rng, nombre, borne, repere=False):
    erreur, reponse = exemples(rng, nombre, borne)
    s, a = [], []
    for _ in range(22):
        action = enseignant(erreur, reponse)
        s.append(entrees(erreur, reponse, repere))
        a.append(action)
        erreur -= np.einsum("nij,nj->ni", reponse, COMMANDES_COMPACTES[action])
    return np.concatenate(s), np.concatenate(a)


def tester(agir, rng):
    erreur, reponse = exemples(rng, 240, (.045, .064))
    latences, echecs = [], []
    for _ in range(45):
        debut = perf_counter()
        codes = agir(erreur, reponse)
        latences.append((perf_counter() - debut) * 1e3 / len(erreur))
        erreur -= np.einsum("nij,nj->ni", reponse, COMMANDES_COMPACTES[codes])
        echecs.append(int(np.count_nonzero(np.linalg.norm(erreur, axis=1) > .043)))
    return {"episodes": len(erreur), "reussites": len(erreur) - echecs[-1], "actions": 45,
            "non_resolus": echecs, "ms_par_element_du_lot": quantiles_ms(latences)}


def principal():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--repere-commandes", action="store_true")
    a = parser.parse_args()
    rng = np.random.default_rng(9701)
    x, y = trajectoires(rng, 600, (.022, .045), a.repere_commandes)
    compact = ActeurCompact(rng)
    for _ in range(650):
        indices = rng.integers(0, len(x), 128)
        compact.apprendre(x[indices], y[indices])
    test_x, test_y = trajectoires(np.random.default_rng(9781), 240, (.045, .064), a.repere_commandes)
    mesures = {
        "echantillons": len(x), "parametres": sum(a.size for a in vars(compact).values()),
        "accord_hors_distribution": float(np.mean(compact.agir(test_x) == test_y)),
        "continu": {"enseignant": tester(enseignant, np.random.default_rng(9783)),
                    "compact": tester(lambda e, r: compact.agir(entrees(e, r, a.repere_commandes)), np.random.default_rng(9783))},
        "repere_commandes": a.repere_commandes,
        "interface": "variables causales simulées, trajectoires sans pixels ni état privilégié de jeu externe",
    }
    a.sortie.write_text(json.dumps(mesures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({k: v["reussites"] for k, v in mesures["continu"].items()}, mesures["accord_hors_distribution"])


if __name__ == "__main__":
    principal()
