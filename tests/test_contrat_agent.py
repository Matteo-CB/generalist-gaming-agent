"""Tests du contrat Agent API 1.3, normalisation, notebook et miroir."""

from __future__ import annotations

import io
import json
import unittest
from concurrent.futures import Future

from PIL import Image, ImageDraw

from agent import Agent
from agent.candidat import AgentCandidat, lire_plan
from agent.protocole import (
    OUTILS_VALIDES,
    Action,
    Observation,
    ToolSpec,
    grille_vers_pixels,
    securiser_action,
    verifier_cles_chaine,
)
from agent.vision_locale import cible_saillante
from evaluation.banc_local import executer_banc_hors_ligne
from harnais_local.chargeur import (
    DOSSIER_DONNEES_DEFAUT,
    normaliser_score,
    plancher_effectif,
    resoudre_donnees,
)
from notebooks.generer_notebook import construire_notebook
from outils.synchroniser import autorise
from outils.validation import executer_validation


class TestContratAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.outils = [
            ToolSpec(name=n, description=n, parameters={"type": "object"})
            for n in sorted(OUTILS_VALIDES)
        ]

    def test_cles_chaine_strictes(self) -> None:
        verifier_cles_chaine({"a": [1, {"b": "ok"}]}, "test")
        with self.assertRaises(TypeError):
            verifier_cles_chaine({1: "x"}, "params")
        with self.assertRaises(TypeError):
            verifier_cles_chaine({"steps": [{2: 3}]}, "params")

    def test_securiser_action_repli(self) -> None:
        mauvaise = Action("click", {1: 100}, {"meta": 1})
        repli = securiser_action(mauvaise)
        self.assertEqual(repli.tool, "skip")
        inconnue = Action("teleporter", {})
        self.assertEqual(securiser_action(inconnue).tool, "skip")

    def test_grille_vers_pixels_sans_mutation(self) -> None:
        entree = {
            "x": 500,
            "y": 999,
            "steps": [{"keys": ["w"], "x": 0, "y": 999, "duration_ms": 100}],
        }
        sortie = grille_vers_pixels(entree, 1600, 1000)
        self.assertEqual(entree["x"], 500)
        self.assertEqual(sortie["y"], 999)
        self.assertEqual(sortie["steps"][0]["x"], 0)
        self.assertEqual(sortie["steps"][0]["y"], 999)

        sortie_cave = grille_vers_pixels({"x": 999, "y": 999}, 1600, 900)
        self.assertEqual(sortie_cave["x"], 1599)
        self.assertEqual(sortie_cave["y"], 899)

        clamped = grille_vers_pixels({"x": -25, "y": 1400}, 640, 640)
        self.assertEqual(clamped["x"], 0)
        self.assertEqual(clamped["y"], 639)

    def test_reinitialisation_inter_jeux_et_reload(self) -> None:
        agent = Agent()
        info_pub = {
            "game_id": "off_line",
            "title": "Off Line",
            "genre": "Racing",
            "controls": "Press Space to start; use arrow keys.",
            "width": 640,
            "height": 640,
        }
        info_cache = {
            "description": "Hidden evaluation task.",
            "controls": "Click Play to start.",
            "width": 1600,
            "height": 1000,
        }
        a1 = agent.step(Observation(image=b"x", elapsed_s=0.0, info=info_pub, last_action={}), self.outils)
        self.assertEqual(agent.index_partie, 1)
        self.assertEqual(a1.tool, "press_key")

        # Meme elapsed_s mais last_action vide -> nouveau jeu
        a2 = agent.step(Observation(image=b"x", elapsed_s=0.0, info=info_cache, last_action={}), self.outils)
        self.assertEqual(agent.index_partie, 2)
        self.assertEqual(agent.tour, 1)
        self.assertEqual(a2.tool, "click")

        # Chute par reload -> redemarrage propre sans changer index_partie
        agent.step(
            Observation(
                image=b"x",
                elapsed_s=5.4,
                info=info_cache,
                last_action={"dropped": [{"code": "reload"}]},
            ),
            self.outils,
        )
        self.assertEqual(agent.index_partie, 2)
        self.assertEqual(agent.tour, 2)

    def test_normalisation_score(self) -> None:
        self.assertAlmostEqual(normaliser_score(2880.0, 5760.0, "maximize"), 0.5)
        self.assertAlmostEqual(normaliser_score(1.0, 902.0, "maximize", plancher=1.0), 0.0)
        self.assertAlmostEqual(normaliser_score(600.0, 600.0, "maximize"), 1.0)
        self.assertAlmostEqual(normaliser_score(50.0, 25.0, "minimize"), 0.5)
        self.assertEqual(plancher_effectif({"floor": 1, "idle": 12}), 12.0)

    def test_verification_officielle_si_presente(self) -> None:
        if (DOSSIER_DONNEES_DEFAUT / "gga" / "protocol.py").is_file():
            resoudre_donnees()
            from gga.protocol import check_action  # type: ignore[import-not-found]
            from gga.scoring import normalize as gga_normalize  # type: ignore[import-not-found]

            banc = executer_banc_hors_ligne(tours_par_jeu=4)
            self.assertEqual(banc["actions_refusees"], 0)
            self.assertAlmostEqual(
                normaliser_score(451.5, 902.0, "maximize", 1.0),
                gga_normalize(451.5, 902.0, "maximize", 1.0),
            )
            action = Agent().step(
                Observation(
                    image=b"x",
                    elapsed_s=0.0,
                    info={"controls": "Click Play.", "width": 1600, "height": 1000},
                    last_action={},
                ),
                self.outils,
            )
            verifie = check_action(action.tool, action.params, 1600, 1000)
            self.assertIsInstance(verifie, dict)

    def test_notebook_et_validation(self) -> None:
        nb = construire_notebook()
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"]["kaggle"]["accelerator"], "nvidiaRtxPro6000")
        self.assertFalse(nb["metadata"]["kaggle"]["isInternetEnabled"])
        texte = json.dumps(nb)
        self.assertIn("GGAInferenceServer()", texte)
        self.assertIn("serveur.run()", texte)
        namespace = {}
        exec(nb["cells"][1]["source"], namespace)
        compile(namespace["AGENT_CODE"], "agent.py", "exec")
        candidat = construire_notebook(candidat=True, modele_kaggle="/kaggle/input/models/poids-test")
        exec(candidat["cells"][2]["source"], namespace)
        compile(namespace["AGENT_CODE"], "agent.py", "exec")
        reactif = construire_notebook(candidat=True, vision_reactive=True)
        exec(reactif["cells"][1]["source"], namespace)
        self.assertIn("super().__init__(vision_reactive=True)", namespace["AGENT_CODE"])
        navigation = construire_notebook(candidat=True, vision_reactive=True, navigation_visuelle=True)
        exec(navigation["cells"][1]["source"], namespace)
        self.assertIn("super().__init__(vision_reactive=True, navigation_visuelle=True)", namespace["AGENT_CODE"])
        with self.assertRaises(ValueError):
            construire_notebook(vision_reactive=True)

        bilan = executer_validation()
        self.assertTrue(bilan["ok"])

    def test_candidat_relance_sur_image_immobile(self) -> None:
        tampon = io.BytesIO()
        Image.new("RGB", (64, 64), "teal").save(tampon, format="JPEG")
        agent = AgentCandidat()
        info = {"controls": "Click PLAY. Use arrow keys.", "width": 64, "height": 64}
        for temps in (0.0, 0.4, 0.8, 1.2):
            action = agent.step(
                Observation(image=tampon.getvalue(), elapsed_s=temps, info=info, last_action={"ok": True}),
                self.outils,
            )
        self.assertEqual(action.tool, "click")
        self.assertEqual(action.meta["phase"], "relance")
        self.assertEqual(lire_plan('[{"x":500,"y":500,"buttons":["left"],"duration_ms":100}]')[-1],
                         {"duration_ms": 0})
        self.assertEqual(lire_plan('[{"x":500,"duration_ms":100}]'), [])
        self.assertEqual(lire_plan('[{"keys":["Control"],"duration_ms":100}]'), [])

    def test_pointage_reactif_sur_cible_unique(self) -> None:
        image = Image.new("RGB", (480, 320), "#152132")
        dessin = ImageDraw.Draw(image)
        dessin.rectangle((30, 46, 38, 235), fill="#eeeecc")
        dessin.ellipse((312, 166, 376, 230), fill="#c663f4")
        tampon = io.BytesIO()
        image.save(tampon, format="JPEG")
        jpeg = tampon.getvalue()
        info = {
            "controls": "Click PLAY to start. Hold the left mouse button over a target.",
            "width": 480,
            "height": 320,
        }
        agents = (AgentCandidat(), AgentCandidat(vision_reactive=True))
        for agent in agents:
            agent.step(Observation(image=jpeg, elapsed_s=0.0, info=info), self.outils)
        obs = Observation(image=jpeg, elapsed_s=0.2, info=info, last_action={"ok": True})
        self.assertEqual(agents[0].step(obs, self.outils).meta["phase"], "tir_continu")
        action = agents[1].step(obs, self.outils)
        self.assertEqual(action.tool, "sequence")
        self.assertEqual(action.meta["phase"], "pointage_visuel")
        etape, = action.params["steps"]
        self.assertEqual(etape["buttons"], ["left"])
        self.assertEqual(etape["duration_ms"], 0)
        self.assertAlmostEqual(etape["x"], 344, delta=5)
        self.assertAlmostEqual(etape["y"], 198, delta=5)

        dessin.ellipse((88, 166, 152, 230), fill="#c663f4")
        tampon = io.BytesIO()
        image.save(tampon, format="JPEG")
        self.assertIsNone(cible_saillante(tampon.getvalue(), 480, 320))
        ambigu = Observation(image=tampon.getvalue(), elapsed_s=0.4, info=info, last_action={"ok": True})
        self.assertEqual(agents[1].step(ambigu, self.outils).meta["phase"], "tir_continu")

    def test_navigation_visuelle_evite_un_passage_bloque(self) -> None:
        def capture(y: int, compteur: str) -> bytes:
            image = Image.new("RGB", (480, 320), "#182535")
            dessin = ImageDraw.Draw(image)
            dessin.rectangle((180, y, 211, y + 31), fill="#65d8ff")
            dessin.text((20, 304), compteur, fill="white")
            tampon = io.BytesIO()
            image.save(tampon, format="JPEG")
            return tampon.getvalue()

        agent = AgentCandidat(navigation_visuelle=True)
        info = {"controls": "Press Space to start. Tap an arrow key for one grid step.", "width": 480, "height": 320}
        touches = []
        for i, (y, compteur) in enumerate(((90, "0"), (90, "1"), (90, "2"), (130, "3"))):
            obs = Observation(image=capture(y, compteur), elapsed_s=i * .2, info=info, last_action={"ok": True})
            touches.append(agent.step(obs, self.outils).params["key"])
        self.assertEqual(touches, ["Space", "ArrowRight", "ArrowDown", "ArrowDown"])
        self.assertEqual(agent.navigation.position, (0, 1))

        nouveau = Observation(image=capture(90, "0"), elapsed_s=0.0, info=info)
        agent.step(nouveau, self.outils)
        self.assertEqual(agent.navigation.position, (0, 0))
        self.assertFalse(agent.navigation.obstacles)

    def test_candidat_ignore_un_plan_de_la_partie_precedente(self) -> None:
        agent = AgentCandidat(coach=lambda *_: [])
        self.addCleanup(agent.executant.shutdown)
        info = {"controls": "Use arrow keys.", "width": 64, "height": 64}
        agent.step(Observation(image=b"", elapsed_s=10, info=info), self.outils)
        ancien_plan = Future()
        ancien_plan.set_result([{"keys": ["Enter"], "duration_ms": 100}])
        agent.demande = (agent.generation_vision, 0.0, ancien_plan)

        agent.step(Observation(image=b"", elapsed_s=0, info=info), self.outils)
        action = agent.step(
            Observation(image=b"", elapsed_s=0.2, info=info, last_action={"ok": True}), self.outils,
        )
        self.assertEqual(agent.index_partie, 2)
        self.assertEqual(action.tool, "press_key")
        self.assertIsNone(agent.demande)

    def test_candidat_termine_le_programme_avant_le_prochain_plan(self) -> None:
        agent = AgentCandidat(coach=lambda *_: [])
        self.addCleanup(agent.executant.shutdown)
        info = {"controls": "Use arrow keys.", "width": 64, "height": 64}
        agent.step(Observation(image=b"", elapsed_s=0, info=info), self.outils)
        plan = Future()
        plan.set_result([{"keys": ["Enter"], "duration_ms": 100}, {"duration_ms": 0}])
        agent.demande = (agent.generation_vision, 0.2, plan)

        for temps, reste in ((0.4, 0.4), (0.6, 0.05)):
            action = agent.step(
                Observation(image=b"", elapsed_s=temps, info=info, program_left_s=reste,
                            last_action={"tool": "sequence", "ok": True}),
                self.outils,
            )
            self.assertEqual(action.tool, "skip")
            self.assertIs(agent.demande[2], plan)

        action = agent.step(
            Observation(image=b"", elapsed_s=0.8, info=info, last_action={"tool": "skip", "ok": True}),
            self.outils,
        )
        self.assertEqual(action.tool, "sequence")
        self.assertEqual(action.params["steps"][0]["keys"], ["Enter"])
        self.assertIsNone(agent.demande)

        plan_perime = Future()
        plan_perime.set_result([{"keys": ["Escape"], "duration_ms": 100}])
        agent.demande = (agent.generation_vision, 0.8, plan_perime)
        action = agent.step(
            Observation(image=b"", elapsed_s=5.0, info=info, program_left_s=0.1,
                        last_action={"tool": "skip", "ok": True}),
            self.outils,
        )
        self.assertEqual(action.tool, "skip")
        self.assertIsNone(agent.demande)

    def test_synchroniser_autorise(self) -> None:
        self.assertTrue(autorise(".gitignore"))
        self.assertTrue(autorise(".gitattributes"))
        self.assertTrue(autorise("requirements.txt"))
        self.assertTrue(autorise("requirements-recherche.txt"))
        self.assertTrue(autorise("agent/agent.py"))
        self.assertFalse(autorise("README.md"))
        self.assertFalse(autorise("gga/protocol.py"))
        self.assertFalse(autorise("assets/Action/x.html"))
        self.assertFalse(autorise("kaggle_evaluation/gga_gateway.py"))
        self.assertFalse(autorise("../secret.py"))


if __name__ == "__main__":
    unittest.main()
