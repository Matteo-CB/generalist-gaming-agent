from __future__ import annotations

import unittest

import numpy as np

from agent.capacites_visuelles_phase8 import analyser_contraintes, chemin_collecte, profil_mecanique
from agent.protocole import Action
from evaluation.moteur_capacites_phase8 import HYPOTHESES, juger
from evaluation.phase4_gameworld import adapter_souris
from evaluation.phase8_residu_delais import PredicteurResiduel
from evaluation.residu_confiance_phase8 import PorteResiduelle


class TestCapacitesPhase8(unittest.TestCase):
    def test_adaptateur_souris_pixels_exacts_et_refus(self):
        click=Action("click",{"x":1007,"y":205,"button":"right"})
        self.assertEqual(adapter_souris(click,1280,720),("click",{"x":1007,"y":205,"button":"right"}))
        self.assertIsNone(adapter_souris(click,900,720))
        self.assertIsNone(adapter_souris(Action("click",{"x":True,"y":2}),1280,720))
        self.assertIsNone(adapter_souris(Action("click",{"x":10,"y":2,"button":"bad"}),1280,720))

    def test_detection_par_contrat_et_non_titre(self):
        self.assertEqual(profil_mecanique({"title":"Flappy Bird","description":"Follow the target."}),(None,None))
        ctrl="ACTION SPACE (ONLY LEGAL ACTIONS):\n- Space: Flap upward."
        self.assertEqual(profil_mecanique({"controls":ctrl,"description":"Compensate gravity."}),("impulsion","Space"))
        self.assertEqual(profil_mecanique({"controls":"Left click to reveal a cell."}),("reveler",None))
        self.assertEqual(profil_mecanique({"controls":"Click Play.","description":"Lead the battle."}),(None,None))

    def test_contraintes_et_evitement(self):
        plateau={(0,0):1,(1,0):1,(0,1):None,(1,1):None,(2,1):None}
        sures,_,_=analyser_contraintes(plateau)
        self.assertIn((2,1),sures)
        self.assertEqual(chemin_collecte((0,0),(2,0),{(1,0)},3,3,None),"ArrowDown")
        self.assertIsNone(chemin_collecte((1,1),(0,1),{(1,0),(1,2),(2,1)},3,3,(1,0)))

    def test_residu_repli_si_calibration_insuffisante(self):
        m=PredicteurResiduel()
        m.coefficients[-1,:]=.045
        p=PorteResiduelle(m,{"ages":[2,4],"risques":[.12,.2],"min_cellule":96,"gain_erreur_min":.002})
        x=np.zeros((5,26)); x[:,:6]=.30
        p.calibrer(x,m.base(x))
        _,pred=p.lire(x)
        np.testing.assert_array_equal(pred[:,5:],m.base(x))
        self.assertEqual(p.utilisations,0)

    def test_recherche_ne_promeut_pas_les_repetitions_d_une_graine(self):
        def partie(tache,n,ex):
            return {"mecanique":"reveler","episodes":[
                {"politique":"minimal","progression":n,"graine":42,"tache":tache},
                {"politique":"expert","progression":ex,"graine":42,"tache":tache}]}
        h=juger(HYPOTHESES[0],[partie("a",.0,.8)],[partie("b",.0,.8),partie("c",.0,.7)])
        self.assertEqual(h["paires"],2)
        self.assertEqual(h["graines"],1)
        self.assertFalse(h["promotion_c08"])
        self.assertEqual(h["decision"],"conserver_en_experimentation")

    def test_c08_prospectif_exige_des_agents_apparies_avec_gemma(self):
        import json
        from pathlib import Path
        from evaluation.valider_c08_prospectif import verifier

        r=json.loads((Path(__file__).parents[1]/"evaluation/protocole_c08_prospectif_phase8.json").read_bytes())
        noms=["interception","plateformes","evitement","puzzle","collecte","combat","coordination","ressources"]
        p={"jeux":[{"jeu":f"jeu-{f}-{k}","famille":f,"split":"confirmation_reservee",
                    "graines":[1,2,3,4,5],"repetitions":2} for f in noms for k in range(2)],
           "familles_protegees": noms[:4],"marges_aa":dict.fromkeys(noms[:4],.02),
           "normalisation_sha256":"normalisation", "coach_sha256":"qq","gpu":"GPU fixe","budget_s":30,
           "revisions":{"champion":"a","candidat":"b"}}
        e=[{"jeu":j["jeu"],"graine":g,"repetition":k,"acteur":h,"progression":.5+(h=="candidat")*.1,
            "mode":"mural","gemma_actif":True,"coach_sha256":"qq","gpu":"GPU fixe","budget_s":30,
            "revision":p["revisions"][h]}
            for j in p["jeux"] for g in j["graines"] for k in range(2) for h in ("champion","candidat")]
        mes={"plan_sha256":"plan","episodes":e,"technique":{"parties_relais":32,"refus_relais":0,
                    "tests":True,"save_run_prive":True,"revision":"b"}}
        self.assertTrue(verifier(p,mes,r,"plan")["promotion"])
        e[0]["gemma_actif"]=False
        verdict=verifier(p,mes,r,"plan")
        self.assertFalse(verdict["promotion"])
        self.assertEqual(verdict["observations_invalides_ou_absentes"],1)

    def test_marquer_uniquement_sur_objectif_public(self):
        from agent.grille_marquage_phase8 import GrilleAvecMarquage

        p=GrilleAvecMarquage()
        info={"controls":"Left click to reveal. Right-click to flag.",
              "description":"Only reveal safe cells."}
        self.assertIsNone(p.marquer({}, {(2,1)}, info))
        info["description"] += "\nPublic task objective: Correctly flag hazards."
        self.assertEqual(p.marquer({}, {(2,1)}, info),(2,1))
        self.assertIsNone(p.marquer({}, {(2,1)}, info))
