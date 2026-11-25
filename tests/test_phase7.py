from __future__ import annotations

import sys
import types
import unittest

from agent.candidat_phase7 import AgentPhase7
from agent.commandes_phase7 import capacites_publiques
from agent.protocole import Action, Observation, ToolSpec
from agent.roles_scene import lire_roles_scene
from notebooks.generer_notebook import assembler_code_agent


class TestPhase7(unittest.TestCase):
    def test_masque_de_liste_exhaustive(self):
        p = capacites_publiques("ACTION SPACE (ONLY LEGAL ACTIONS):\n- Space/ArrowUp: Jump\n- ArrowDown: Duck")
        self.assertEqual(p.saut, "Space")
        self.assertTrue(p.verifier(Action("press_key", {"key": "ArrowDown"}), {"press_key"}))
        self.assertFalse(p.verifier(Action("press_key", {"key": "ArrowLeft"}), {"press_key"}))
        self.assertFalse(p.verifier(Action("press_key", {"key": "Escape"}), {"press_key"}))

    def test_saut_unique(self):
        agent = AgentPhase7()
        info = {"controls": "ACTION SPACE (ONLY LEGAL ACTIONS):\n- Space: Flap upward"}
        agent.step(Observation(b"", 0., info=info), [])
        action = agent.step(Observation(b"", .2, info=info), [])
        self.assertEqual((action.tool, action.params.get("key")), ("press_key", "Space"))

    def test_tir_avec_mouvement(self):
        agent = AgentPhase7(combat="visuel")
        info = {"controls": "Use A and D to move. Space to jump. J to attack."}
        agent.step(Observation(b"", 0., info=info), [])
        action = agent.step(Observation(b"", .2, info=info), [])
        self.assertEqual(action.tool, "hold_keys")
        self.assertEqual(action.params, {"keys": ["j", "a"], "duration_ms": 130})
        seul = agent.step(Observation(b"", .4, info=info), [
            ToolSpec("press_key", "", {}), ToolSpec("wait", "", {}),
        ])
        self.assertEqual((seul.tool, seul.params.get("key")), ("press_key", "j"))

    def test_trajectoire_prefere_commande_autorisee(self):
        agent = AgentPhase7()
        info = {"controls": "ACTION SPACE (ONLY LEGAL ACTIONS):\n- Wait: Continue straight.\n"
                 "- Arrow Left: Move left\n- Arrow Right: Move right"}
        actions = [agent.step(Observation(b"", .2*i, info=info), []) for i in range(4)]
        self.assertEqual([(a.tool, a.params.get("key")) for a in actions], [
            ("press_key", "ArrowRight"), ("wait", None), ("press_key", "ArrowLeft"), ("wait", None),
        ])

    def test_designations_restreintes(self):
        self.assertEqual(lire_roles_scene('[[2,"O"],[3,"D"]]', {1,2,3}), {"O":2,"D":3})
        self.assertEqual(lire_roles_scene('[[2,"O"],[2,"D"]]', {1,2,3}), {})
        self.assertEqual(lire_roles_scene('[[4,"O"]]', {1,2,3}), {})
        self.assertEqual(lire_roles_scene('[[true,"O"]]', {1,2,3}), {})

    def test_notebook_charge_le_candidat(self):
        m = types.ModuleType("candidat_phase7_test")
        sys.modules[m.__name__] = m
        try:
            exec(assembler_code_agent(candidat=True, phase7=True), vars(m))
            self.assertIsInstance(m.Agent(), m.AgentPhase7)
        finally:
            sys.modules.pop(m.__name__)
