from __future__ import annotations

import io
import sys
import types
import unittest

import numpy as np
from PIL import Image

from agent.candidat_phase8_minimale import phase8_minimale
from agent.protocole import Observation
from evaluation.phase8_delais_rgb import Monde
from evaluation.revisions_phase8 import revision_phase8
from notebooks.generer_notebook import assembler_code_agent, construire_notebook


def acteur_autonome(**options):
    code=assembler_code_agent(candidat=True,vision_reactive=True,navigation_visuelle=True,**options)
    nom=f"test_phase8_{len(sys.modules)}"
    module=types.ModuleType(nom)
    sys.modules[nom]=module
    exec(compile(code,nom+".py","exec"),vars(module))
    return module.Agent


class TestPhase8Minimale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.champion=staticmethod(revision_phase8("champion")[0])
        cls.notebook=staticmethod(acteur_autonome(phase8_minimale=True))
        image=Image.new("RGB",(256,192),(40,64,68))
        flux=io.BytesIO()
        image.save(flux,"JPEG")
        cls.jpeg=flux.getvalue()

    def comparer(self, a, b, controle, programme=0):
        for tour in range(12):
            p=Observation(self.jpeg, .2*tour, info={"controls":controle,"width":256,"height":192},
                          program_left_s=programme)
            acte, variante=a.step(p,[]), b.step(p,[])
            self.assertEqual((acte.tool,acte.params,acte.meta),(variante.tool,variante.params,variante.meta))

    def test_hors_condition_parite_exacte_des_quatre_modes(self):
        for ctrl, programme in (
            ("Use arrow keys for one grid step. Turn-based.",0),
            ("ACTION SPACE (ONLY LEGAL ACTIONS):\n- ArrowLeft/ArrowRight/ArrowUp/ArrowDown: Move.",0),
            ("ACTION SPACE (ONLY LEGAL ACTIONS):\n- ArrowUp: Jump.\n- Wait: Continue straight.",2),
            ("Click Play to start. Aim and hold the left mouse to shoot.",0),
        ):
            for traj, masque in ((True,False),(False,True),(True,True)):
                self.comparer(self.champion(),phase8_minimale(self.champion,trajectoire=traj,masque=masque)(),ctrl,programme)
            self.comparer(self.champion(),self.notebook(),ctrl,programme)

    def test_combinaison_prioritaire_et_notebook_hors_ligne(self):
        ctrl="ACTION SPACE (ONLY LEGAL ACTIONS):\n- Arrow Left: Move.\n- Arrow Right: Move.\n- Wait: Continue straight."
        p=Observation(self.jpeg,.23,info={"controls":ctrl,"width":256,"height":192})
        agent=self.notebook()
        action=agent.step(p,[])
        self.assertEqual((action.tool,action.meta["phase"]),("wait","inertie_explicite"))
        nb=construire_notebook(candidat=True,phase8_minimale=True,vision_reactive=True,navigation_visuelle=True)
        self.assertFalse(nb["metadata"]["kaggle"]["isInternetEnabled"])
        code=nb["cells"][1]["source"]
        for nom in ("class AgentPhase7","class AgentPhase8(","class CombatVisuel","class PortefeuilleCombat"):
            self.assertNotIn(nom,code)
        with self.assertRaises(ValueError):
            assembler_code_agent(candidat=True,phase8_minimale=True,phase8=True)

    def test_maintien_et_relachement_sont_distincts(self):
        action, tenue=Monde.executer_entree(np.array([3,3,3]),np.array([2,2,1]),
                                            np.array([-1,0,-1]),np.array([3,2,3]))
        self.assertEqual(action.tolist(),[3,0,0])
        self.assertEqual(tenue.tolist(),[1,2,0])
