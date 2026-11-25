"""Contrats propres aux macros et au renouvellement asynchrone de phase 10."""
import io
import unittest
from concurrent.futures import Future
from time import perf_counter
from unittest.mock import Mock

from PIL import Image

from agent.phase10 import AgentPhase10, capacites_vlm10, compiler_macro10, vision_vlm10
from agent.protocole import Action, Observation, ToolSpec
from notebooks.generer_phase10 import assembler_phase10


BRIEF = "Only legal actions:\nArrowLeft: move left\nArrowRight: move right\nEnter: start"
INFO = {"description":"Reach the exit", "controls":BRIEF, "width":100, "height":80}


def jpeg10():
    b=io.BytesIO()
    Image.new("RGB",(100,80),"black").save(b,format="JPEG")
    return b.getvalue()


class TestPhase10(unittest.TestCase):
    def test_macro_preserve_durees_et_relachement(self):
        cap=capacites_vlm10(BRIEF,INFO["description"],[])
        acte,strict=compiler_macro10('{"plan":["A4","B4","A4","B4"]}',cap,100,80,BRIEF)
        self.assertTrue(strict)
        self.assertEqual([e["duration_ms"] for e in acte.params["steps"]],[200,200,200,200,0])
        self.assertEqual(acte.params["steps"][-1]["keys"],[])
        court, strict = compiler_macro10('{"plan":["A","B","A","B"]}', cap, 100, 80, BRIEF)
        self.assertTrue(strict)
        self.assertEqual(court, acte)
        nomme, strict = compiler_macro10(
            '{"plan":["ArrowLeft","ArrowRight","ArrowLeft","ArrowRight"]}', cap, 100, 80, BRIEF)
        self.assertTrue(strict)
        self.assertEqual(nomme, acte)
        corrige, strict = compiler_macro10(
            '{"plan":["/ArrowRight","wait","wait","wait"]}', cap, 100, 80, BRIEF)
        self.assertFalse(strict)
        self.assertEqual(corrige.params["steps"][0]["keys"], ["ArrowRight"])

    def test_action_interdite_filtre_et_compteur_strict(self):
        cap=capacites_vlm10(BRIEF,"",[])
        acte,strict=compiler_macro10('{"plan":["V4","A4","c100,100/4","A4"]}',cap,100,80,BRIEF)
        self.assertFalse(strict)
        self.assertIsNotNone(acte)
        self.assertTrue(all(set(e.get("keys",())).issubset({"ArrowLeft","ArrowRight"}) for e in acte.params["steps"]))
        self.assertFalse(any(e.get("buttons") for e in acte.params["steps"]))

    def test_pointeur_converti_et_clic_relache(self):
        c="Mouse click to start. Left click to interact. Right click to inspect."
        cap=capacites_vlm10(c,"",[])
        acte,strict=compiler_macro10('{"plan":["c999,999/4","-4","r500,500/4","-4"]}',cap,100,80,c)
        self.assertTrue(strict)
        self.assertEqual((acte.params["steps"][0]["x"],acte.params["steps"][0]["y"]),(99,79))
        self.assertEqual(acte.params["steps"][1]["buttons"],[])
        self.assertEqual(vision_vlm10(jpeg10(),jpeg10(),cap.souris).size,(512,244))

    def test_ne_remplace_pas_un_programme_actif_trop_tot(self):
        a=AgentPhase10(None)
        a.vlm=Mock()
        a.index_partie=1
        a.tour=1
        a.dernier_temps=0.
        f=Future()
        f.set_result(('{"plan":["A4","A4","A4","A4"]}',40.))
        a.a_venir=(1,.0,perf_counter(),f)
        o=Observation(jpeg10(),.2,info=INFO,program_left_s=.68,last_action={"ok":True})
        self.assertEqual(a.step(o,[]).tool,"skip")
        o=Observation(jpeg10(),.8,info=INFO,program_left_s=.12,last_action={"ok":True})
        self.assertEqual(a.step(o,[]).tool,"sequence")

    def test_reinitialisation_ecarte_une_reponse_du_jeu_precedent(self):
        a=AgentPhase10(None)
        a.index_partie=1
        a.dernier_temps=1.
        a.memoire.append("private episode")
        a.a_venir=(1,.7,perf_counter(),Future())
        act=a.step(Observation(jpeg10(),.0,info=INFO),[])
        self.assertEqual(a.index_partie,2)
        self.assertIsNone(a.a_venir)
        self.assertFalse(a.memoire)
        self.assertEqual(act.tool,"skip")

    def test_reprise_est_bornee_et_declenchee_par_le_brief(self):
        a=AgentPhase10(None)
        for i in range(4):
            r=a.step(Observation(jpeg10(),i*.2,info=INFO,last_action={"ok":True} if i else {}),[])
        self.assertEqual(r.meta["phase"],"unstick10")
        self.assertEqual(r.params["steps"][0]["keys"],["Enter"])
        self.assertEqual(a.step(Observation(jpeg10(),.8,info=INFO,last_action={"ok":True}),[]).tool,"skip")

    def test_source_autonome_et_masque_schema(self):
        out=ToolSpec("press_key","",{"properties":{"key":{"enum":["ArrowRight"]}}})
        cap=capacites_vlm10(BRIEF,"",[out])
        self.assertEqual(list(cap.cles.values()),["ArrowRight"])
        code=assembler_phase10()
        self.assertNotIn("from agent.",code)
        compile(code,"agent.py","exec")
