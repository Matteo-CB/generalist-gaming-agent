"""Exerce une boucle d'action et le score officiel de GameWorld sur son cas public."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path


async def mesurer():
    from catalog.games import load_game
    from catalog.tasks import load_task
    from env import build_task_evaluator
    from env.browser_manager import BrowserConfig, BrowserGameManager
    from env.game_launcher import GameLauncher, append_url_suffix
    from env.game_state_tracker import build_game_state_tracker

    game = load_game("10_doodle-jump")
    task = load_task(game.game_id, "10_01")
    lanceur = GameLauncher(game_name=game.game_id, port=GameLauncher.DEFAULT_PORT)
    url = append_url_suffix(lanceur.start(), task.game_url_suffix)
    resultats = {}
    try:
        for nom in ("immobile", "aleatoire"):
            config = BrowserConfig(
                game_url=url, width=game.width, height=game.height,
                headless=True, speed_multiplier=game.speed_multiplier,
            )
            traces, metriques = [], {}
            rng = random.Random(3221)
            tracker = build_game_state_tracker()
            evaluer = build_task_evaluator(evaluator_config=task.evaluator_config)
            async with BrowserGameManager(config) as manager:
                pret = await manager.wait_until_actionable(stage="phase2")
                if not pret:
                    raise RuntimeError("Le jeu n'est pas prêt.")
                await manager.pause_game()
                initial = await tracker.snapshot(manager.page)
                for i in range(18):
                    k = "" if nom == "immobile" else rng.choice(("", "ArrowLeft", "ArrowRight"))
                    await manager.resume_game()
                    if k:
                        await manager.page.keyboard.down(k)
                    try:
                        await asyncio.sleep(.2)
                    finally:
                        if k:
                            await manager.page.keyboard.up(k)
                        await manager.pause_game()
                    state = await tracker.snapshot(manager.page)
                    verdict = await evaluer(state=state.state, step_index=i + 1, metrics=metriques)
                    metriques = dict(verdict.metrics or {})
                    traces.append({"action": k or "pause", "score": metriques.get("score"), "statut": verdict.status})
                    if verdict.should_stop or verdict.should_reset:
                        break
                resultats[nom] = {
                    "graine_natif": initial.state.get("seed"), "decisions": len(traces), "score": metriques.get("score"),
                    "progression": metriques.get("progress"), "traces": traces,
                }
    finally:
        lanceur.stop()
    return {"framework": "GameWorld", "tache": task.task_id, "budget_decisions": 18, "resultats": resultats}


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    args = p.parse_args()
    dossier, sortie = args.gameworld.resolve(strict=True), args.sortie.resolve()
    os.chdir(dossier)
    sys.path.insert(0, str(dossier))
    resultat = asyncio.run(mesurer())
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(resultat, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for nom, valeur in resultat["resultats"].items():
        print(nom, valeur["score"], valeur["decisions"])


if __name__ == "__main__":
    principal()
