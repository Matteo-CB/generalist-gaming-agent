"""Régressions de l'acteur double et de son contrat d'action."""
import io
import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from PIL import Image

from agent.phase10 import capacites_vlm10, compiler_macro10
from agent.phase11 import AgentPhase11, lire_coach11, lire_intentions11, lire_macro11, vision_acteur11
from agent.protocole import Observation
from evaluation.phase11_gpu_cellule import seuil_envoi11
from notebooks.generer_phase11 import agent_phase11_code
from outils.sglang_phase11 import SGLangLocal11


DEF="Only legal actions:\nArrowLeft: move left\nArrowRight: move right\nEnter: start\nr: restart"
INFO={"description":"Reach the exit","controls":DEF,"width":100,"height":80}


def photo():
    b=io.BytesIO()
    Image.new("RGB",(100,80),"black").save(b,format="JPEG")
    return b.getvalue()


class TestPhase11(unittest.TestCase):
    def test_demarrage_garde_la_prelecture_pendant_le_serveur_et_expire_sans_repli(self):
        with TemporaryDirectory() as rep:
            cible, drafter = Path(rep)/"cible", Path(rep)/"drafter"
            with patch("outils.sglang_phase10.tempfile.mkdtemp", return_value=rep):
                lanceur = SGLangLocal11(poids_locaux=False, fp8ple=True)
            t = lanceur.origine
            appels = []
            sources = []
            def servir(args, env, fin, mode):
                nonlocal t
                appels.append(mode)
                self.assertFalse(lanceur.arret_prefetch.is_set())
                self.assertEqual(args[args.index("--weight-loader-prefetch-num-threads")+1], "12")
                self.assertEqual(args[args.index("--cuda-graph-bs-decode")+1:][:2],
                                 ["1", "--mamba-ssm-dtype"])
                t = fin
                raise TimeoutError("serveur")

            with (patch("outils.sglang_phase11.socket.socket") as socket,
                  patch("outils.sglang_phase11.time.monotonic", side_effect=lambda: t),
                  patch.object(lanceur, "_modeles", side_effect=[(cible, None), (cible, drafter)]),
                  patch.object(lanceur, "_prechauffer", side_effect=lambda s, _: sources.extend(s)),
                  patch.object(lanceur, "_paquets", return_value=Path(rep)),
                  patch.object(lanceur, "_cuda"), patch.object(lanceur, "_trace"),
                  patch.object(lanceur, "_serveur", side_effect=servir)):
                socket.return_value.__enter__.return_value.connect_ex.return_value = 1
                with self.assertRaises(TimeoutError):
                    lanceur.demarrer()
            self.assertEqual(appels, ["mtp"])
            self.assertEqual(sources, [cible, drafter])
            self.assertTrue(lanceur.arret_prefetch.is_set())

    def test_seuil_envoi_requiert_chaque_jeu_et_delai_strict(self):
        jeux = {"a", "b", "c", "d"}
        episodes = [dict(jeu=jeu, taux_macros_valides=.90, taux_actif=.66, refus_sdk=0)
                    for jeu in sorted(jeux)]
        bilan = dict(episodes=episodes, mode="mtp", http_health=200,
                     diagnostic_sans_graph=False, demarrage_notebook_gpu_s=779.9)
        self.assertTrue(seuil_envoi11(bilan, jeux))
        self.assertFalse(seuil_envoi11(dict(bilan, demarrage_notebook_gpu_s=780), jeux))
        self.assertFalse(seuil_envoi11(dict(bilan, mode="sans-mtp"), jeux))
        self.assertFalse(seuil_envoi11(dict(bilan, http_health=503), jeux))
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

    def test_intentions_souris_courtes_et_actions_toujours_validees(self):
        self.assertEqual(lire_intentions11('{"plan":["m 300, 800","c 302 ,800"]}', 5),
                         ["m300,800"]*3 + ["c302,800"]*2)
        self.assertEqual(lire_intentions11('{"plan":["m 300 800","c 300 800","ArrowLeft"]}', 5, fusion_clic=True),
                         ["c300,800"]*3 + ["ArrowLeft"]*2)
        self.assertEqual(lire_intentions11('{"plan":["m 300 800 @ 2","c 300 800"]}', 5, fusion_clic=True),
                         ["m300,800@2"]*3 + ["c300,800"]*2)
        self.assertIsNone(lire_intentions11('{"plan":["m300,800","c3', 5))
        self.assertEqual(lire_intentions11('{"plan":["c 500,350 click"]}', 4),
                         ["c 500,350 click"]*4)
        controles = "Use the mouse to left-click targets."
        cap = capacites_vlm10(controles, "", [])
        action, strict = compiler_macro10('{"plan":["c300,800"]}', cap, 100, 80, controles,
                                         lire=lambda texte: lire_intentions11(texte, 5), clic_ms=160)
        self.assertTrue(strict)
        self.assertEqual(action.params["steps"][0]["buttons"], ["left"])
        self.assertEqual(action.params["steps"][0]["duration_ms"], 160)
        self.assertEqual(action.params["steps"][1]["buttons"], [])
        self.assertFalse(compiler_macro10('{"plan":["r 300,800"]}', cap, 100, 80, controles,
                                          lire=lambda texte: lire_intentions11(texte, 5))[1])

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
