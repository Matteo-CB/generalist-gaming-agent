import io
import unittest

import numpy as np
from PIL import Image, ImageDraw

from agent.interception_visuelle import SuiviInterception
from agent.protocole import Observation
from notebooks.generer_notebook import assembler_code_agent


def capture(ball_x, ball_y, paddle_x=80):
    image = Image.new("RGB", (160, 120), (20, 22, 29))
    dessin = ImageDraw.Draw(image)
    dessin.rectangle((paddle_x - 12, 106, paddle_x + 12, 110), fill="white")
    dessin.ellipse((ball_x - 3, ball_y - 3, ball_x + 3, ball_y + 3), fill="yellow")
    return image


class TestCandidatPhase4(unittest.TestCase):
    def test_prevision_depasse_la_position_courante(self):
        suivi = SuiviInterception()
        reflexe = SuiviInterception(anticiper=False)
        for i in range(3):
            image = np.asarray(capture(35 + i * 10, 59 + i * 8, 80 + i * 5), dtype=np.int16)
            avance = suivi.observer(image, i * .2, 1)
            instant = reflexe.observer(image, i * .2, 1)
        self.assertEqual(instant.direction, -1)
        self.assertGreater(avance.cible_x, instant.cible_x)
        self.assertIsNotNone(avance.impact_s)
        self.assertLess(suivi.impulsion, .08)
        self.assertIsNone(suivi.observer(image, 1.5).impact_s)

    def test_agent_autonome_et_reset(self):
        espace = {"__name__": __name__}
        exec(assembler_code_agent(candidat=True, phase4=True), espace)
        agent = espace["Agent"]()

        def obs(t, brief, x):
            image = io.BytesIO()
            capture(x, 64).save(image, "JPEG")
            return Observation(image=image.getvalue(), elapsed_s=t, last_action={"ok": True}, info={
                "description": brief, "controls": "Use left and right arrow keys",
            })

        bref = "Move the paddle to bounce the ball."
        agent.step(obs(0, bref, 70), [])
        agent.step(obs(.2, bref, 60), [])
        action = agent.step(obs(.4, bref, 50), [])
        self.assertEqual(action.meta["phase"], "interception_reflexe")
        self.assertEqual(action.params["key"], "ArrowLeft")
        self.assertNotIn("interception", agent.step(obs(0, "Explore the level.", 70), []).meta["phase"])
        self.assertIsNone(agent.interception.balle)
