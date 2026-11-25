import unittest
from types import SimpleNamespace

from agent.competence_terrain import compiler_terrain, competence_mathematique, executer_terrain
from agent.interception_visuelle import ObjetVisuel
from agent.protocole import Observation
from agent.scene_causale import EntiteScene, SceneCausale, indice_teinte
from agent.suivi_causal import PisteCausale
from notebooks.generer_notebook import assembler_code_agent
from outils.verrou_kaggle import CandidatKaggle, choisir_candidat_kaggle


class TestPhase6(unittest.TestCase):
    def test_ambiguites_et_designation_sans_forme_imposee(self):
        scene = SceneCausale()
        scene.entites = {1: EntiteScene(1, .2, .4, 0, 0, 40, .5, .9, 1),
                         2: EntiteScene(2, .7, .4, 0, 0, 42, .84, .9, 1),
                         3: EntiteScene(3, .5, .7, 0, 0, 13, .2, .9, 1)}
        suivi = SimpleNamespace(pistes={
            i: PisteCausale(i, ObjetVisuel(e.x, e.y, .071, .035, e.aire), observations=6)
            for i, e in scene.entites.items()
        })
        self.assertIsNone(scene.designer(suivi, None, None))
        self.assertEqual(scene.designer(suivi, indice_teinte("Guide it to the magenta destination."), None).identifiant, 2)

    def test_compilation_et_execution_bornee(self):
        donnees = {"distance": .35, "vitesse": .01, "incertitude": .005, "temps": .01, "stagnation": 0.}
        commandes = [("0", .35, 0., 0.), ("1", .20, .8, .02), ("2", .30, .1, .05)]
        self.assertEqual(executer_terrain(competence_mathematique(), donnees, commandes, lambda: "1"), "1")
        self.assertEqual(executer_terrain(competence_mathematique(), {**donnees, "distance": .01}, commandes,
                                         lambda: "1"), "attendre")
        with self.assertRaises(ValueError):
            compiler_terrain({"precondition": True, "programme": ["fichier", "ouvrir"],
                              "arret": False, "repli": "attendre", "effet": "explorer", "risque_max": 1})

    def test_notebook_et_reset(self):
        module = {"__name__": __name__}
        exec(assembler_code_agent(candidat=True, phase6=True), module)
        agent = module["Agent"]()
        info = {"controls": "Use left and right arrow keys."}
        agent.step(Observation(image=b"", elapsed_s=.1, info=info), [])
        agent.acgx.indice = (.3, .7)
        agent.step(Observation(image=b"", elapsed_s=0., info=info), [])
        self.assertIsNone(agent.acgx.indice)

    def test_choix_unique_sans_envois_intermediaires(self):
        c4 = CandidatKaggle("phase4", 4, True, True, .45)
        c5 = CandidatKaggle("phase5", 5, True, True, .40)
        c6 = CandidatKaggle("phase6", 6, True, True, None)
        self.assertEqual(choisir_candidat_kaggle((c4, c5, c6)), c6)
        bloquee = CandidatKaggle("phase6", 6, True, False, .65)
        self.assertEqual(choisir_candidat_kaggle((c4, c5, bloquee)), c4)
