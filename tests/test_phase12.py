import io
import json
import unittest
from concurrent.futures import Future
from unittest.mock import Mock

from PIL import Image

from agent.phase10 import capacites_vlm10
from agent.phase12 import (AgentPhase12, ClientQwen12, capacites_acteur12, compiler_plan12, couvrir_vue12, fraction_mouvement12,
                          fusion_playbook12, lire_plan12, oscillation12, pointeurs12,
                          prolongation_courte12, touches_vue12)
from agent.protocole import Observation
from notebooks.generer_phase11 import agent_phase12_code


CONTROLES = "Use WASD to move, mouse to aim, left-click to fire. Hold left mouse button to fire continuously."


class TestPhase12(unittest.TestCase):
    def test_json_grounding_et_fallback(self):
        see, plan = lire_plan12('JSON: {"see":"avatar left, target above, playing","plan":["w+c500,500"]}}')
        self.assertEqual(see, "avatar left, target above, playing")
        self.assertEqual(plan, ["w+c500,500"])
        self.assertEqual(lire_plan12('{"plan":["w"]}'), ("", ["w"]))
        self.assertEqual(len(lire_plan12(json.dumps({"see": "word "*22, "plan": ["w"]}))[0].split()), 14)
        self.assertIsNone(lire_plan12('{"see":23,"plan":["w"]}')[1])
        self.assertIsNone(lire_plan12('{"see":"playing","plan":["w+c5')[1])

    def test_simultaneite_impulsion_unique_et_axes(self):
        cap = capacites_vlm10(CONTROLES, "", [])
        ops = pointeurs12(cap, CONTROLES)
        action, _ = compiler_plan12(["w+d+c 600,400","w+d+c 600 400","d+m700,300"], cap, ops, 1000, 1000, 600)
        self.assertIsNotNone(action)
        pas = action.params["steps"]
        clics = [e for e in pas if e["buttons"]]
        self.assertEqual(clics, [{"keys":["w","d"], "buttons":["left"],"x":600,"y":400,"duration_ms":80}])
        self.assertEqual(pas[1]["keys"], ["w","d"])
        self.assertEqual((pas[-2]["keys"], pas[-2]["x"], pas[-2]["y"]), (["d"],700,300))
        self.assertEqual(sum(e["duration_ms"] for e in pas), 600)
        self.assertIsNone(compiler_plan12(["q+c600,400"], cap, ops, 1000, 1000, 600)[0])
        self.assertIsNone(compiler_plan12(["r600,400"], cap, ops, 1000, 1000, 600)[0])
        tenue, _ = compiler_plan12(["w+h600,400"], cap, ops, 1000, 1000, 600)
        self.assertEqual(tenue.params["steps"][0]["duration_ms"], 600)
        separes, _ = compiler_plan12(["m350,400 -> c450,400"], cap, ops, 1000, 1000, 600)
        self.assertEqual(separes.params["steps"][0]["x"], 350)
        self.assertEqual(separes.params["steps"][1]["buttons"], ["left"])
        transitions, _ = compiler_plan12(["h500,400 -> w", "h500,400 -> s", "d+d+d"], cap, ops,
                                           1000, 1000, 600)
        self.assertEqual(transitions.params["steps"][0]["buttons"], ["left"])
        self.assertEqual(transitions.params["steps"][1]["keys"], ["w"])
        self.assertEqual(transitions.params["steps"][-2]["keys"], ["d"])
        self.assertIsNone(compiler_plan12(["h500,400 -> Delete"], cap, ops, 1000, 1000, 600)[0])
        fusion, _ = compiler_plan12(["m500,400+c500,400"], cap, ops, 1000, 1000, 600)
        self.assertEqual(fusion.params["steps"][0]["buttons"], ["left"])
        self.assertIsNone(compiler_plan12(["m500,400+c600,400"], cap, ops, 1000, 1000, 600)[0])

    def test_reprise_vue_avec_seulement_les_commandes_declarees(self):
        c = "Arrow keys scroll the view. Click on targets."
        cap = capacites_vlm10(c, "", [])
        ops = pointeurs12(cap, c)
        self.assertIn("ArrowLeft", touches_vue12(c, cap.cles.values()))
        self.assertEqual(touches_vue12("Arrow keys move the avatar.", cap.cles.values()), ())
        a, _ = compiler_plan12(["c600,400"], cap, ops, 1000, 1000, 600)
        reprise = couvrir_vue12(a, cap, 1000, 1000, "ArrowLeft", 600, conserver_clic=True)
        self.assertEqual([e["buttons"] for e in reprise.params["steps"]], [["left"], [], []])
        self.assertEqual(reprise.params["steps"][1]["keys"], ["ArrowLeft"])
        self.assertIsNone(couvrir_vue12(a, cap, 1000, 1000, "q", 600, conserver_clic=False))
        touche, _ = compiler_plan12(["Press ArrowLeft to start the game"], cap, ops, 1000, 1000, 600)
        self.assertEqual(touche.params["steps"][0]["keys"], ["ArrowLeft"])
        self.assertIsNone(compiler_plan12(["Press any key to start"], cap, ops, 1000, 1000, 600)[0])
        libre, _ = compiler_plan12(["Press any key to start"], cap, ops, 1000, 1000, 600, demarrage_libre=True)
        self.assertIn(libre.params["steps"][0]["keys"][0], cap.cles.values())
        programme, _ = compiler_plan12(["ArrowLeft>100ms","ArrowRight>200ms"], cap, ops, 1000, 1000, 600)
        self.assertEqual([p["duration_ms"] for p in programme.params["steps"]], [200,400,0])

    def test_transition_prolonge_le_maintien_sans_repeter_le_clic(self):
        cap = capacites_vlm10(CONTROLES, "", [])
        ops = pointeurs12(cap, CONTROLES)
        clic, sig = compiler_plan12(["w+c600,400"], cap, ops, 1000, 1000, 600)
        passage = prolongation_courte12(clic, sig, cap, 1000, 1000)
        self.assertEqual(passage.params["steps"][0], {"keys":["w"], "buttons":[], "duration_ms":200})
        maintien, sig = compiler_plan12(["w+h600,400"], cap, ops, 1000, 1000, 600)
        passage = prolongation_courte12(maintien, sig, cap, 1000, 1000)
        self.assertEqual(passage.params["steps"][0]["buttons"], ["left"])
        self.assertEqual(passage.params["steps"][-1]["duration_ms"], 0)
        clic, sig = compiler_plan12(["c400,400"], cap, ops, 1000, 1000, 600)
        self.assertIsNone(prolongation_courte12(clic, sig, cap, 1000, 1000))

    def test_presser_une_touche_explicite_du_brief(self):
        cap = capacites_acteur12("Arrow keys to steer. After game over, press 'R' to restart.", "", [])
        action, _ = compiler_plan12(["Press R to restart"], cap, {}, 1000, 1000, 1000)
        self.assertEqual(action.params["steps"][0]["keys"], ["r"])
        self.assertIsNone(compiler_plan12(["Press P to restart"], cap, {}, 1000, 1000, 1000)[0])

    def test_oscillation_conditionnee_a_un_retour_visuel(self):
        noire = Image.new("L", (64,40))
        mobile = noire.copy()
        mobile.paste(255, (0,0,16,40))
        self.assertAlmostEqual(fraction_mouvement12(noire,mobile), .25)
        plans = [("gauche",), ("droite",)]*2
        self.assertTrue(oscillation12(plans, [(0,noire),(3,noire)]))
        self.assertTrue(oscillation12(plans[:1]*4, [(0,noire),(3,noire)]))
        self.assertFalse(oscillation12(plans, [(0,noire),(3,mobile)]))
        self.assertFalse(oscillation12(plans, [(1,noire),(3,noire)]))

    def test_coach_cumule_ses_constats_et_peut_les_corriger(self):
        a = fusion_playbook12({}, "STATE: PLAYING\nMECHANICS: doors need power\nAVOID: pits")
        b = fusion_playbook12(a, "STATE: PLAYING\nMECHANICS: switches give power\nSTRATEGY: try the east hall")
        self.assertEqual(b["MECHANICS"], "doors need power / switches give power")
        self.assertEqual(b["AVOID"], "pits")
        c = fusion_playbook12(b, "STATE: MENU\nMECHANICS: corrected: doors need a key")
        self.assertEqual(c["MECHANICS"], "doors need a key")

    def test_prompt_fixe_pendant_partie_et_96_tokens(self):
        img = Image.new("RGB", (32,20))
        f = io.BytesIO()
        img.save(f, format="JPEG")
        agent = AgentPhase12(lambda *args, **kwargs: None)
        executor = Mock()
        executor.submit.side_effect = lambda *args, **kwargs: Future()
        agent.executant = executor
        info = {"description":"Reach the exit","controls":CONTROLES,"width":32,"height":20}
        agent._step10(Observation(f.getvalue(), 0., info=info), [], 0.)
        args1 = executor.submit.call_args.args
        agent.a_venir = None
        agent.playbook = "Explore toward the exit"
        agent._step10(Observation(f.getvalue(), .2, info=info), [], .2)
        args2 = executor.submit.call_args.args
        self.assertEqual(args1[3], args2[3])
        self.assertNotEqual(args1[2], args2[2])
        self.assertIn("Reach the exit", args1[3])
        self.assertNotIn("Reach the exit", args1[2])
        client = ClientQwen12()
        client.opener = Mock()
        client.opener.open.return_value = io.StringIO(
            '{"choices":[{"message":{"content":"ok"}}]}')
        client(img, args2[2], systeme=args2[3])
        requete = json.loads(client.opener.open.call_args.args[0].data)
        self.assertEqual(requete["max_tokens"], 96)
        self.assertEqual(requete["messages"][0]["content"], args1[3])
        code = agent_phase12_code()
        self.assertTrue(code.rstrip().endswith("Agent = AgentPhase12"))
