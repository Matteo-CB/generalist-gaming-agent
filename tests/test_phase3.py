"""Vérifie budget de planification, contrats d'experts et transitions spatiales."""
from __future__ import annotations

import unittest

from agent.arbitrage_experts import Arbitre, Proposition
from agent.competences_spatiales import AgentSpatial, compiler
from agent.planification_multihorizon import BUDGET_TRANSITIONS, ObjectifTemporel, PlanificateurMultiHorizon


class TestPhase3(unittest.TestCase):
    def test_budget_mpc_constant(self):
        for horizon in (0, 8, 80):
            for optimise in ("tirage", "cem", "pondere"):
                a = PlanificateurMultiHorizon(15, True, ObjectifTemporel(.03, 10), horizon=horizon, optimiseur=optimise)
                self.assertIn(a._proposer(.38, .025, .5), {-1, 0, 1})
                self.assertEqual(a.transitions, BUDGET_TRANSITIONS)
                self.assertEqual(sum(a.choix.values()), 1)

    def test_arbitre_limite_action_et_age(self):
        a = Arbitre((-1, 0, 1))
        reflexe = Proposition("reflexe", 0, .4, 7, 0)
        stale = Proposition("neuronal", 1, .9, 3, 2)
        invalide = Proposition("memoire", "autre", .99, 7, 0)
        self.assertEqual(a.choisir((reflexe, stale, invalide), 7), reflexe)
        self.assertEqual(sum(a.rejets.values()), 2)
        self.assertIsNone(a.choisir((reflexe,), 8))

    def test_phase_persistante_et_duree_bornee(self):
        a = AgentSpatial(["phase", "passage_ouvert", "tourner", "paire"])
        self.assertEqual(a._executer(a.arbre), 1)
        a.carte[(1, 0)] = ("ouverte", 2)
        self.assertIsNone(a._executer(a.arbre))
        a.carte.clear()
        self.assertIsNone(a._executer(a.arbre))
        b = AgentSpatial(["engager", 2, "tourner", "paire"])
        self.assertEqual([b._executer(b.arbre) for _ in range(3)], [1, 1, None])
        with self.assertRaises(ValueError):
            compiler(["engager", 10000, "but", "tourner"])
