import unittest
from concurrent.futures import Future
from unittest.mock import Mock

from agent.protocole import Action, Observation
from evaluation.horloge_phase8 import decrire_horloge
from evaluation.masque_commandes_phase8 import commandes_masquees
from evaluation.player1_reprise_phase8 import DemandeConseil, HybrideCalibre
from evaluation.score_public_phase8 import lire_lignes
from evaluation.voie_libre_phase8 import trajectoire_libre


class TestReprisePhase8(unittest.TestCase):
    def test_horloge_relachements_et_creneaux_sautes(self):
        traces = [{"retard_creneau_ms": 210, "saute": True}, {
            "retard_creneau_ms": 12, "capture_debut_ms": 2020, "capture_fin_ms": 2030,
            "down_debut_ms": 2040, "touche": "a", "maintien_demande_ms": 110,
        }]
        resume = decrire_horloge(traces, {
            "trame": [5, 21.7, 38.4, 71.8],
            "entrees": [["keydown", "KeyA", 46], ["keyup", "KeyA", 154]],
        }, [{"hote_ms": 2000, "page_ms": 10}, {"hote_ms": 2100, "page_ms": 110}])
        self.assertNotIn("duree_dom_ms", traces[0])
        self.assertEqual(traces[1]["duree_dom_ms"], 108)
        self.assertEqual(traces[1]["capture_vers_dom_ms_estime"], 16)
        self.assertEqual(resume["appuis_sans_paire_dom"], 0)
        self.assertEqual(resume["trames_raf_manquantes_estime_60hz"], 1)

    def decision(self, *, ancien=1, macros=0, placebo=False, phase="navigation"):
        champion = Mock()
        champion.step.return_value = Action("press_key", {"key": "ArrowLeft"}, {"phase": phase})
        pool = Mock()
        hybride = HybrideCalibre(champion, "http://127.0.0.1", pool, 1100, placebo)
        tache = Future()
        tache.set_result(("press_key", "ArrowRight", 45))
        hybride.demande = DemandeConseil(ancien, None, tache)
        obs = Observation(b"", 1.5, info={"controls":"Use the left and right arrow keys."},
                          program_left_s=macros)
        return hybride(obs, [])

    def test_player1_seul_un_conseil_frais_et_utile_remplace(self):
        action = self.decision()
        self.assertEqual(action.meta["statut_conseil"], "applique")
        self.assertEqual(action.params["key"], "ArrowRight")
        for options, statut in (({"ancien": 0}, "perime"), ({"placebo": True}, "placebo"),
                                ({"macros": .5}, "competence_protegee"),
                                ({"phase": "interception_reflexe"}, "competence_protegee")):
            action = self.decision(**options)
            self.assertEqual(action.meta["statut_conseil"], statut)
            self.assertEqual(action.params["key"], "ArrowLeft")

    def test_score_visuel_refuse_tokens_et_etat_ambigu(self):
        self.assertEqual(lire_lignes("off_line", ["Score: 16", "Highscore: 18"]), 18)
        self.assertEqual(lire_lignes("off_line_actif", ["13"]), 13)
        self.assertIsNone(lire_lignes("off_line_actif", ["13", "9"]))
        self.assertIsNone(lire_lignes("off_line", ["hiscore 9", "Score: O"]))
        self.assertEqual(lire_lignes("blarglike", ["Nutrients: 3 | Floor: 2 | Score: 6 |"]), 6)
        self.assertIsNone(lire_lignes("blarglike", ["Nutrients: 3 | Floor: 2 | Score: 8 |"]))
        self.assertIsNone(lire_lignes("cavebots", ["Energy: 21"]))
        self.assertEqual(lire_lignes("cavebots", ["Defeat!", "Game duration 00:01:30"]), 90)
        self.assertIsNone(lire_lignes("cavebots", ["Game duration 00:01:30"]))

    def test_voie_libre_ne_remplace_pas_le_champion_hors_contrat(self):
        class Champion:
            def _choisir_action(self, obs, outils, doit_demarrer):
                return Action("press_key", {"key":"ArrowLeft"}, {"phase":"reference"})

        agent = trajectoire_libre(Champion)()
        controles = "ACTION SPACE (ONLY LEGAL ACTIONS):\n- ArrowLeft: move left.\n- ArrowRight: move right.\n- Wait: Continue straight."
        obs = Observation(b"", 0, info={"controls":controles})
        self.assertEqual(agent._choisir_action(obs, ["wait"], False).meta["phase"], "inertie_explicite")
        self.assertEqual(agent._choisir_action(obs, ["wait"], True).meta["phase"], "reference")
        self.assertEqual(agent._choisir_action(obs, [], False).meta["phase"], "reference")
        obs.program_left_s = .3
        self.assertEqual(agent._choisir_action(obs, ["wait"], False).meta["phase"], "reference")
        obs.info["controls"] = "Use arrow keys to move."
        obs.program_left_s = 0
        self.assertEqual(agent._choisir_action(obs, ["wait"], False).meta["phase"], "reference")


    def test_masque_definit_le_cycle_legal_et_restaurable_avant_le_choix(self):
        class Champion:
            _cycle = ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"]

            def _choisir_action(self, obs, outils, doit_demarrer):
                return Action("press_key", {"key":self._cycle[0]})

        ctrl = "ACTION SPACE (ONLY LEGAL ACTIONS):\n- Space/ArrowUp: Jump.\n- ArrowDown: Duck."
        obs = Observation(b"", 0, info={"controls":ctrl})
        agent = commandes_masquees(Champion)()
        self.assertEqual(agent._choisir_action(obs, ["press_key","wait"], False).params["key"], "ArrowUp")
        obs.info["controls"] = "Use the arrow keys."
        self.assertEqual(agent._choisir_action(obs, ["press_key","wait"], False).params["key"], "ArrowLeft")
