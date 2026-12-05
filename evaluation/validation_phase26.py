"""Measure the exact standalone Phase 26A sources with the official SDK relay and the 125B tokenizer."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from PIL import Image, ImageDraw

from evaluation.bench_hf_rtx6000 import write_json
from evaluation.validation_phase24 import mesurer_jetons, verifier_relais
from notebooks.generer_phase26 import BRAS26, code_bras26
from notebooks.generer_phase26b import code_bras26b


def _image():
    """A busy 1600x1000 frame: a HUD, a dozen objects, a few panels."""
    image = Image.new("RGB", (1600, 1000), (18, 24, 40))
    dessin = ImageDraw.Draw(image)
    for i in range(12):
        x, y = 90+118*i, 180+((i*193) % 600)
        dessin.ellipse((x, y, x+52, y+52), fill=(200, 110+8*i, 60))
    for i in range(4):
        dessin.rectangle((80+360*i, 860, 380+360*i, 960), fill=(70, 80, 170))
    dessin.text((24, 20), "SCORE 12500   LIVES 3   LEVEL 4", fill=(255, 255, 255))
    tampon = BytesIO()
    image.save(tampon, "JPEG", quality=80)
    return tampon.getvalue()


def requetes26(source):
    """The largest requests the agent can send: a full log, a full playbook, eight entities, twelve marks."""
    module = ModuleType("validation_assemblee26")
    sys.modules[module.__name__] = module
    exec(compile(source, "phase26-agent.py", "exec"), module.__dict__)
    agent = module.Agent(SimpleNamespace(demander=lambda *a, **k: ("", False)))
    jpeg = _image()
    info = {"width": 1600, "height": 1000, "fps": 20, "grid_frames": 4,
            "controls": ("Click START. Use the arrow keys or WASD to walk and the mouse to aim; hold the left button "
                         "to fire. Press 1, 2 or 3 to use an item, Space to jump and Enter to confirm. "*3)[:1100],
            "description": ("Explore the visible terrain, collect the resources, bring them back and use the exit. "
                            "Score is the value of what was delivered; maximize it. "*5)[:1100]}
    obs = SimpleNamespace(image=jpeg, elapsed_s=0., info=info, frames=[(0., jpeg)], held={}, program_left_s=0.,
                          last_action={}, frame=0)
    for i in range(5):
        obs.elapsed_s, obs.frames, obs.frame = .2*i, [(.2*i, jpeg)], 4*i
        agent.step(obs, [])
    agent.job.oublier()
    agent.memoire.integrer({"PLAN": "Reach the next area and collect the missing tools first, then verify the counter. "*3,
                            "PHASE": "Gather the remaining resources before the gate. "*4,
                            "SCORING": "Completing a visible objective adds to the score shown top left. "*3,
                            "HUD": "score=12500 lives=3 level=4", "NEVER_DO": "Do not touch the moving hazards. "*6}, 1.)
    agent.playbook = agent.memoire.playbook()
    agent.journal = [f"hold ArrowRight+ArrowUp+Mouse 512 384 {300+i}; clicks 480 520 15; tap Space -> "
                     f"+SCORE score 12500->12600; -LIFE lives 3->2; YOU moved +128,-64\n" for i in range(24)]
    agent.evenements.extend(((39.6, "+SCORE score 12500->12600"), (39.8, "-LIFE lives 3->2")))
    for cle, valeur in (("score", 12600.), ("lives", 2.), ("level", 4.), ("backpack wood", 2.), ("ore", 1.)):
        agent.hud.compteurs[cle] = SimpleNamespace(valeur=valeur, maximum=3. if "o" in cle[:2] else None, horloge=False,
                                                   t_vu=39.)
    pistes = [p for p in agent.vision.suivi.pistes if not p.texte and not p.decor]
    for p in pistes:
        p.vx, p.vy, p.age = 40., -30., 30
    if pistes:
        agent.causal.avatar = agent.vision.avatar = pistes[0].id
    agent.causal.preuves = {"ArrowLeft": (1, 0), "ArrowRight": (-1, 0), "ArrowUp": (0, 1), "ArrowDown": (0, -1)}
    agent.clics_morts.extend(((480, 520), (500, 620), (300, 700), (700, 300)))
    agent.repete = 4
    jetons = 24 if agent.macros26 else 48
    agent.etat = "menu"
    yield "actor", False, jetons, agent._messages(jpeg, 40.)[0]
    agent.etat = "playing"
    agent.autonome_jusque = 600.
    yield "actor ", False, jetons, agent._messages(jpeg, 40.)[0]
    agent.autonome_jusque = agent.continu_jusque = -1.
    yield " actor", False, jetons, agent._messages(jpeg, 40.)[0]
    agent.vues_coach.append((20., jpeg))
    agent.autopsie = (jpeg, jpeg, jpeg)
    for raison, reflexion in (("demarrage", True), ("stagnation", True), ("mort", True), ("veille", False)):
        yield "coach "+raison, reflexion, 420 if reflexion else 200, agent._messages_stratege(jpeg, 40., raison)


def jetons26(source, tokenizer):
    return mesurer_jetons(source, tokenizer, requetes=requetes26)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sorties", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--bras", nargs="*", default=[*BRAS26, "26a-final"])
    args = parser.parse_args()
    args.sorties.mkdir(parents=True, exist_ok=True)
    for nom in args.bras:
        source = code_bras26b(nom) if nom.startswith("26b") else code_bras26(nom)
        jetons = jetons26(source, args.tokenizer)
        relais = verifier_relais(source)
        assert jetons["marge_a20_min"] >= 4500, jetons["marge_a20_min"]
        assert relais["ok"] and relais["parties_reconnues"] == 32 and relais["tours"] == 768
        assert relais["actions_refusees"] == 0
        write_json(args.sorties/f"{nom}-validation.json", {
            "source_sha256": sha256(source.encode()).hexdigest(), "jetons": jetons, "relais": relais})
        print(nom, jetons["marge_a20_min"], relais["parties_reconnues"], relais["tours"], relais["actions_refusees"],
              flush=True)


if __name__ == "__main__":
    main()
