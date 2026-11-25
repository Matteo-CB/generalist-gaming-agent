import unittest

import numpy as np

from agent.commandes import lire_commandes
from agent.controleurs_acgx import compiler_acgx, executer_acgx
from agent.dynamiques_causales import EstimationCausale
from agent.protocole import Action, Observation
from notebooks.generer_notebook import assembler_code_agent
from outils.verrou_kaggle import SoumissionEquipe, blocage_kaggle


class TestPhase5(unittest.TestCase):
    def test_restreint_explicitement_les_axes_et_conserve_les_actions_annoncees(self):
        profil = lire_commandes("Use the left and right arrow keys. Space to jump. E to interact.")
        self.assertEqual(profil.directions, ("ArrowLeft", "ArrowRight"))
        self.assertEqual(profil.saut, "Space")
        self.assertEqual(profil.interaction, "e")
        a = profil.filtrer(Action("press_key", {"key": "ArrowUp"}), {"press_key", "wait"})
        self.assertEqual(a.tool, "wait")
        self.assertEqual(len(lire_commandes("Use the arrow keys.").directions), 4)
        self.assertNotIn("w", lire_commandes("Use left/right arrows. W to jump.").exclues)

    def test_apprend_un_effet_inverse_et_reserve_des_observations(self):
        modele = EstimationCausale(False, 0)
        for n in range(50):
            u = (1 if n % 2 == 0 else -1, 0)
            v = np.zeros(2)
            modele.ajouter(v, u, -.04 * np.asarray(u), reserve=n % 4 == 0)
        self.assertLess(modele.predire(v, (1, 0))[0], -.035)
        self.assertGreater(modele.qualite()[0], .03)

    def test_interpreteur_et_notebook_autonome(self):
        arbre = compiler_acgx('["si","incertain","sonder","predire"]')
        self.assertEqual(executer_acgx(arbre, {"incertain": False}), "predire")
        with self.assertRaises(ValueError):
            compiler_acgx('["ouvrir","fichier"]')
        module = {"__name__": __name__}
        exec(assembler_code_agent(candidat=True, phase5=True), module)
        agent = module["Agent"]()
        info = {"controls": "Use left and right arrow keys."}
        for t in (0., .2, .4, .6):
            obs = Observation(image=b"", elapsed_s=t, info=info, last_action={"ok": True})
            action = agent.step(obs, [])
            if action.tool == "press_key":
                self.assertIn(action.params["key"], ("ArrowLeft", "ArrowRight"))
            else:
                self.assertEqual(action.tool, "wait")

    def test_verrou_equipe_et_echec_exigent_verification(self):
        demande = dict(equipe_verifiee=True, verrou_pris=True, derniere_analysee=2)
        complete = SoumissionEquipe(1, "2026-11-25T08:00:00Z", "COMPLETE", .077)
        attente = SoumissionEquipe(2, "2026-11-25T09:00:00Z", "PENDING", None)
        echec = SoumissionEquipe(2, attente.date_utc, "COMPLETE", None)
        self.assertIsNotNone(blocage_kaggle((complete, attente), **demande))
        self.assertIsNotNone(blocage_kaggle((complete, echec), **demande))
        self.assertIsNone(blocage_kaggle((complete, echec), **demande, autorisation_apres_echec=2))
        demande["equipe_verifiee"] = False
        self.assertIsNotNone(blocage_kaggle((complete, echec), **demande, autorisation_apres_echec=2))
