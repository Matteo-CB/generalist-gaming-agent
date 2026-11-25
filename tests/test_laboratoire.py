"""Régressions du laboratoire et de l'interface des politiques déclaratives."""

from __future__ import annotations

import unittest
from dataclasses import asdict

from agent.reflexes_recherche import Politique, ReflexeVisuel
from evaluation.recherche_environnements import DEVELOPPEMENT, ENTRAINEMENT, OUTILS, VALIDATION, Monde, mesurer
from harnais_local.chargeur import DOSSIER_DONNEES_DEFAUT, resoudre_donnees


class TestRecherche(unittest.TestCase):
    def test_grammaire_refuse_instruction_hors_du_vocabulaire(self):
        d = asdict(Politique())
        self.assertEqual(Politique.lire(d), Politique())
        for proposition in ({**d, "loi": "import os"}, {**d, "horizon": True}, {**d, "chemin": "secret"}):
            with self.assertRaises(ValueError):
                Politique.lire(proposition)

    def test_episode_reproductible_et_familles_distinctes(self):
        jeux = {f.nom for f in (*ENTRAINEMENT, *DEVELOPPEMENT, *VALIDATION)}
        self.assertEqual(len(jeux), len(ENTRAINEMENT) + len(DEVELOPPEMENT) + len(VALIDATION))
        def creer():
            return ReflexeVisuel(Politique(loi="predictive"))
        a = mesurer(creer, ENTRAINEMENT[:1], (127,), 24)
        b = mesurer(creer, ENTRAINEMENT[:1], (127,), 24)
        self.assertEqual(a["episodes"], b["episodes"])
        self.assertEqual(a["refus"], 0)
        self.assertGreater(a["couverture"], 0)

    def test_action_reflexe_conforme_au_protocole(self):
        monde = Monde(ENTRAINEMENT[0], 127, 42)
        agent = ReflexeVisuel(Politique())
        action = agent.step(monde.observer({}), OUTILS)
        self.assertIn(action.tool, {"hold_keys", "press_key"})
        if (DOSSIER_DONNEES_DEFAUT / "gga" / "protocol.py").is_file():
            resoudre_donnees()
            from gga.protocol import validate
            self.assertIsInstance(validate(action.tool, action.params, monde.largeur, monde.hauteur), dict)
        for _ in range(2):
            monde.jouer([0, 0])
            agent.step(monde.observer({"ok": True}), OUTILS)
        self.assertIsNotNone(agent.position)
        autre = Monde(ENTRAINEMENT[0], 223, 42)
        agent.step(autre.observer({"ok": True}), OUTILS)
        self.assertEqual(agent.observations, 0)
