"""Campagne GameWorld Fine-Control sur deux familles et des graines confirmées."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from agent.explorateur_ecran import ExplorateurEcran


CAS = (
    ("01_2048", "01_01", 8171, ("ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft")),
    ("05_breakout", "05_01", 8173, ("ArrowRight", "ArrowLeft", "Space", "pause")),
)
GRAINES = (821, 823, 827)
BUDGET = 96


async def famille(spec):
    from catalog.games import load_game
    from catalog.tasks import load_task
    from env import build_task_evaluator
    from env.browser_manager import BrowserConfig, BrowserGameManager
    from env.game_launcher import GameLauncher, append_url_suffix
    from env.game_state_tracker import build_game_state_tracker

    nom, task_id, port, actions = spec
    game = load_game(nom)
    task = load_task(nom, task_id)
    inst = GameLauncher(game_name=nom, port=port)
    url = append_url_suffix(inst.start(), task.game_url_suffix)
    resultats = {}
    try:
        for politique in ("hasard", "memoire", "experts"):
            mesures = []
            for graine in GRAINES:
                config = BrowserConfig(
                    game_url=url, width=game.width, height=game.height, random_seed=graine,
                    headless=True, speed_multiplier=game.speed_multiplier,
                )
                rng = random.Random(graine)
                a = ExplorateurEcran(actions, graine, experts=politique == "experts")
                tracker = build_game_state_tracker()
                evaluer = build_task_evaluator(evaluator_config=task.evaluator_config)
                metriques, simulations = {}, []
                diagnostic = "plafond"
                async with BrowserGameManager(config) as manager:
                    if not await manager.wait_until_actionable(stage="phase3", timeout_s=28):
                        raise RuntimeError(f"Le cas {nom} reste indisponible.")
                    reset = await manager.page.evaluate("(seed) => window.gameAPI.reset({seed})", graine)
                    if not isinstance(reset, dict) or not reset.get("ok"):
                        raise RuntimeError(f"La réinitialisation native de {nom} a échoué.")
                    await manager.pause_game()
                    debut = await tracker.snapshot(manager.page)
                    effective = debut.state.get("seed")
                    if effective != graine:
                        raise RuntimeError(f"La graine native de {nom} est {effective}, attendue {graine}.")
                    for i in range(BUDGET):
                        if politique == "hasard":
                            action = rng.choice(actions)
                        else:
                            raw = await manager.page.screenshot(type="png", timeout=6000)
                            with Image.open(io.BytesIO(raw)) as image:
                                action = a.step(np.asarray(image.convert("RGB")))
                        await manager.resume_game()
                        if action != "pause":
                            await manager.page.keyboard.down(action)
                        try:
                            await asyncio.sleep(.12)
                        finally:
                            if action != "pause":
                                await manager.page.keyboard.up(action)
                            await manager.pause_game()
                        etat = await tracker.snapshot(manager.page)
                        verdict = await evaluer(state=etat.state, step_index=i + 1, metrics=metriques)
                        metriques = dict(verdict.metrics or {})
                        simulations.append(metriques.get("score"))
                        if verdict.should_stop or verdict.should_reset:
                            diagnostic = str(verdict.status)
                            break
                mesures.append({
                    "graine": graine, "graine_native": effective, "score": metriques.get("score"),
                    "progression": metriques.get("progress"), "decisions": len(simulations),
                    "trace_score": simulations, "diagnostic": diagnostic,
                    "experts": dict(a.arbitre.selections), "images_recurrentes": a.recurrences,
                })
                print(nom, politique, graine, len(simulations), metriques.get("score"), flush=True)
            resultats[politique] = mesures
    finally:
        inst.stop()
    return nom, {"tache": task_id, "politiques": resultats}


async def mesurer():
    return dict(await asyncio.gather(*(famille(case) for case in CAS)))


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    a = p.parse_args()
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    os.chdir(source)
    sys.path.insert(0, str(source))
    d = {"budget_decisions": BUDGET, "fenetre_action_s": .12, "jeux": asyncio.run(mesurer())}
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
