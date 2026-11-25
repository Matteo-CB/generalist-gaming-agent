import unittest
from unittest.mock import patch

from agent.affordances_spatiales import AgentAffordances, compiler_selection
from entrainement.shinka_phase2 import AMORCE


class TestAffordances(unittest.TestCase):
    def test_un_depot_preserve_le_passage_et_la_connectivite(self):
        agent = AgentAffordances(AMORCE)
        agent.carte = {p: ("sol", 0) for p in ((0, 0), (0, 1), (0, 3), (0, 4), (-1, 0), (-2, 0), (-2, 1))}
        agent.carte[0, 2] = ("ouverte", 0)
        with patch.object(agent, "_atteindre", return_value=1) as atteindre:
            self.assertEqual(agent._deposer_hors_chemin(()), 1)
            atteindre.assert_called_once_with({(0, 4), (-2, 1)}, action=4)

    def test_les_programmes_externes_restent_declaratifs(self):
        self.assertEqual(
            compiler_selection(["si", "objet_infirme", "deposer_objet_invalide", "dependances"]),
            ("si", "objet_infirme", "deposer_objet_invalide", "dependances"),
        )
        with self.assertRaises(ValueError):
            compiler_selection(["cascade", "memoire", ["appel", "evaluate.py"]])
