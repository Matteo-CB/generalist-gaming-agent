"""Régressions de l'acteur double et de son contrat d'action."""
import io
import unittest
from concurrent.futures import Future
from time import perf_counter

from PIL import Image

from agent.phase10 import capacites_vlm10, compiler_macro10
from agent.phase11 import AgentPhase11, lire_coach11, lire_macro11, vision_acteur11
from agent.protocole import Observation
from evaluation.phase11_gpu_cellule import seuil_envoi11
from notebooks.generer_phase11 import agent_phase11_code


DEF="Only legal actions:\nArrowLeft: move left\nArrowRight: move right\nEnter: start\nr: restart"
INFO={"description":"Reach the exit","controls":DEF,"width":100,"height":80}


def photo():
    b=io.BytesIO()
    Image.new("RGB",(100,80),"black").save(b,format="JPEG")
    return b.getvalue()


class TestPhase11(unittest.TestCase):
    def test_seuil_envoi_requiert_chaque_jeu_et_delai_strict(self):
        jeux = {"a", "b", "c", "d"}
        episodes = [dict(jeu=jeu, taux_macros_valides=.90, taux_actif=.66, refus_sdk=0)
                    for jeu in sorted(jeux)]
        bilan = dict(episodes=episodes, diagnostic_sans_graph=False, demarrage_notebook_gpu_s=659.9)
        self.assertTrue(seuil_envoi11(bilan, jeux))
        self.assertFalse(seuil_envoi11(dict(bilan, demarrage_notebook_gpu_s=660), jeux))
        self.assertFalse(seuil_envoi11(dict(bilan, diagnostic_sans_graph=True), jeux))
        self.assertFalse(seuil_envoi11(dict(bilan, episodes=episodes[:3] + episodes[:1]), jeux))
        for champ, valeur in (("taux_macros_valides", .899), ("taux_actif", .65), ("refus_sdk", 1),
                              ("compteurs", {"refus": 1})):
            malade = [dict(episodes[0], **{champ: valeur}), *episodes[1:]]
            self.assertFalse(seuil_envoi11(dict(bilan, episodes=malade), jeux))

    def test_json_trailing_and_strict_action_filter(self):
        reponse='JSON: {"plan":["ArrowLeft","ArrowRight","ArrowLeft","ArrowRight"]}}\n'
        self.assertEqual(lire_macro11(reponse),["ArrowLeft","ArrowRight"]*2)
        self.assertEqual(lire_macro11('["w","d"]}'),["w","d"])
        self.assertIsNone(lire_macro11('{"plan":[42]}'))
        self.assertIsNone(lire_macro11('{"plan":["w"],"extra":true}'))
        cap=capacites_vlm10(DEF,"",[])
        action,strict=compiler_macro10(reponse,cap,100,80,DEF,lire=lire_macro11,
                                       duree_defaut=2,minimum=400,maximum=600,max_pas=6)
        self.assertTrue(strict)
        self.assertEqual(sum(e["duration_ms"] for e in action.params["steps"]),400)

    def test_redemarrage_continue_apres_trois_episodes_bloques(self):
        agent=AgentPhase11()
        agent.immo=10
        cap=capacites_vlm10(DEF,INFO["description"],[])
        essais=[agent._degager11(t,100,80,cap,DEF,INFO["description"]) for t in (0,1,3.5,7,10.5,14)]
        self.assertIsNone(essais[1])
        self.assertEqual(agent.degagements,5)
        self.assertEqual(essais[0].params["steps"][0]["keys"],["Enter"])
        self.assertEqual(essais[2].params["steps"][0]["keys"],["r"])

    def test_reset_ecarte_un_playbook_termine_tard(self):
        agent=AgentPhase11()
        agent.index_partie=1
        agent.dernier_temps=10.
        agent.playbook="ancien"
        futur=Future()
        futur.set_result(("STATE: GAME_OVER\nGOAL: old game",0,10.))
        agent.coach_venir=(1,perf_counter(),futur)
        self.assertEqual(agent.step(Observation(photo(),0.,info=INFO),[]).tool,"skip")
        self.assertEqual(agent.index_partie,2)
        self.assertEqual(agent.playbook,"")

    def test_format_coach_et_curseur(self):
        self.assertEqual(lire_coach11("STATE: MENU\nGOAL: start")[0],"MENU")
        self.assertIsNone(lire_coach11("STATE: WAIT"))
        pixel=vision_acteur11(photo(),photo(),{"move"},(50,40),100,80)
        self.assertEqual(pixel.size,(576,461))
        self.assertNotEqual(pixel.getpixel((290,233)),(0,0,0))

    def test_notebook_autonome(self):
        code=agent_phase11_code()
        self.assertNotIn("from agent.",code)
        self.assertTrue(code.rstrip().endswith("Agent = AgentPhase11"))
