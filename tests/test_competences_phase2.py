"""Tests des effets observés, de l'interpréteur et du planificateur."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.competences_visuelles import AgentCompetences, Vue, compiler
from agent.dynamique_temporelle import PlanificateurTemporel, ecart
from entrainement.shinka_phase2 import lire_candidat


def vue(type_devant, teinte=0):
    mur, sol = ("mur", 0), ("sol", 0)
    return Vue(((mur, (type_devant, teinte), mur), (mur, sol, mur)), "but")


class TestCompetencesPhase2(unittest.TestCase):
    def test_grammaire_bornee(self):
        self.assertEqual(compiler(["si", "competence", "acquis", "explorer"]),
                         ("si", "competence", "acquis", "explorer"))
        for candidat in ("import os", ["si", "exec", "but"], ["seuil_visites", True, "explorer", "but"]):
            with self.assertRaises(ValueError):
                compiler(candidat)

    def test_observe_ramassage_et_ouverture(self):
        a = AgentCompetences(["priorite", "porte", "cle", "tourner"])
        self.assertEqual(a.step(vue("cle", 4)), 3)
        self.assertEqual(a.poche, ("vide", 0))
        self.assertEqual(a.step(vue("sol")), 1)
        self.assertEqual(a.poche, ("cle", 4))
        self.assertEqual(a.savoirs, {"cle": 3})
        self.assertEqual(a.step(vue("verrouillee", 4)), 5)
        a.step(vue("ouverte", 4))
        self.assertEqual(a.savoirs, {"cle": 3, "verrouillee": 5})

    def test_structures_avec_boucle_indirecte_refusees(self):
        a = ["priorite"]
        a.append(a)
        with self.assertRaises(ValueError):
            compiler(a)

    def test_enveloppe_shinka_ne_contient_qu_un_arbre(self):
        with TemporaryDirectory() as dossier:
            chemin = Path(dossier) / "politique.json"
            chemin.write_text('EVOLVE-BLOCK-START\n["priorite", "but", "explorer"]\nEVOLVE-BLOCK-END\n',
                              encoding="utf-8")
            self.assertEqual(lire_candidat(chemin), ["priorite", "but", "explorer"])
            chemin.write_text('EVOLVE-BLOCK-START\n["priorite", "but", "exec"]\nEVOLVE-BLOCK-END\n',
                              encoding="utf-8")
            with self.assertRaises(ValueError):
                lire_candidat(chemin)

    def test_apprentissage_temporel_reproductible_et_borne(self):
        def jouer():
            a = PlanificateurTemporel(113, 8, False)
            x, commandes = .3, []
            for _ in range(43):
                commande = a.step(x, .81)
                commandes.append(commande)
                x = min(max(x + .023 * commande, 0), 1)
            return commandes, a.sauts
        commandes, plans = jouer()
        self.assertEqual(jouer(), (commandes, plans))
        self.assertTrue(set(commandes) <= {-1, 0, 1})
        self.assertGreater(plans, 0)
        self.assertAlmostEqual(ecart(.01, .99, True), .02)
