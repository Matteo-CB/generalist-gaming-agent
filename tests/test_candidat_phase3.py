import io
import unittest

from PIL import Image, ImageDraw

from agent.candidat_phase3 import AgentPhase3
from agent.protocole import Observation
from notebooks.generer_notebook import assembler_code_agent


class CandidatPhase3Test(unittest.TestCase):
    @staticmethod
    def observation(t, *, description="Drive the dark cart to reach the yellow flag.", couleur="yellow"):
        image = Image.new("RGB", (160, 100), "white")
        dessin = ImageDraw.Draw(image)
        dessin.rectangle((20, 65, 47, 83), fill="black")
        dessin.rectangle((110, 40, 129, 52), fill=couleur)
        flot = io.BytesIO()
        image.save(flot, "JPEG")
        return Observation(
            image=flot.getvalue(), elapsed_s=t,
            info={"controls": "Left and right arrow keys", "description": description},
            last_action={"ok": True},
        )

    def test_integration_et_reinitialisation(self):
        espace = {"__name__": __name__}
        exec(assembler_code_agent(candidat=True, phase3=True), espace)
        for classe in (AgentPhase3, espace["Agent"]):
            with self.subTest(classe=classe):
                agent = classe()
                self.assertNotEqual(agent.step(self.observation(0), []).meta["phase"], "planification_temporelle")
                self.assertEqual(agent.step(self.observation(.2), []).meta["phase"], "planification_temporelle")
                for tour in range(2, 45):
                    agent.step(self.observation(tour / 5), [])
                self.assertGreater(agent.planificateur.transitions, 0)
                self.assertNotEqual(
                    agent.step(self.observation(0), []).meta["phase"], "planification_temporelle",
                )
                self.assertIsNone(agent.planificateur)

    def test_signal_visuel_et_bref_tous_deux_necessaires(self):
        agent = AgentPhase3()
        agent.step(self.observation(0), [])
        for obs in (
            self.observation(.2, description="Explore the level."),
            self.observation(.4, couleur="blue"),
        ):
            self.assertNotEqual(agent.step(obs, []).meta["phase"], "planification_temporelle")
        self.assertIsNone(agent.planificateur)
