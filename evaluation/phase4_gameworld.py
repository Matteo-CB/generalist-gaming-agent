"""Comparaison d'acteurs par captures sur des épisodes natifs GameWorld."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from agent.candidat_phase4 import AgentPhase4
from agent.candidat_phase5 import AgentPhase5
from agent.candidat_phase6 import AgentPhase6
from agent.candidat_phase3 import AgentPhase3
from agent.candidat_phase7 import AgentPhase7
from agent.protocole import Action, Observation
from evaluation.leaderboard_local import charger_acteur_077
from evaluation.navigateur import quantiles_ms
from evaluation.horloge_phase8 import SCRIPT_HORLOGE, ancrage, decrire_horloge


CADENCE_S = .12
JEUX = {
    "05_breakout": (
        ("ArrowLeft", "ArrowRight", "Space", None), "Use the paddle to bounce the ball and break the bricks.",
        "Press Space to start or relaunch. Use the left and right arrow keys.",
    ),
    "01_2048": (
        ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", None), "Merge matching tiles to maximize the score.",
        "Use the arrow keys for one grid step per press. The game is turn-based.",
    ),
    "10_doodle-jump": (
        ("ArrowLeft", "ArrowRight", None), "Keep jumping upward across platforms as high as possible.",
        "Use the left and right arrow keys to move horizontally.",
    ),
}
JEUX_CATALOGUE = ("07_chrome-dino", "08_core-ball", "09_cubefield", "13_flappy-bird",
                  "15_google-snake", "16_hextris", "19_minesweeper", "29_tetris", "33_worlds-hardest-game")


def adapter_souris(action, largeur, hauteur):
    """Translate pixel coordinates to the Playwright viewport once."""
    if action.tool not in {"click", "move"}:
        return None
    x, y = (action.params.get(c) for c in ("x","y"))
    if type(x) is not int or type(y) is not int or not (0 <= x < largeur and 0 <= y < hauteur):
        return None
    if action.tool == "move":
        return "move", {"x":x,"y":y}
    bouton = action.params.get("button","left")
    if bouton not in {"left","middle","right"}:
        return None
    return "click", {"x":x,"y":y,"button":bouton}


def jouer_hasard(graine, commandes):
    rng = random.Random(graine)
    return lambda obs, outils: Action(
        "press_key", {"key": touche, "hold_ms": 120},
    ) if (touche := rng.choice(commandes)) else Action("wait")


async def mesurer(source, nom, graines, budget, taches, variantes, port, temps_reel=False, durees=False,
                  politiques_externes=None, lecture=None, *, horloge=False, discipline=False, bande=None, souris=False, cadence_s=None, objectif_public=False):
    from catalog.games import load_game
    from catalog.tasks import load_task
    from env import build_task_evaluator
    from env.browser_manager import BrowserConfig, BrowserGameManager
    from env.game_launcher import GameLauncher, append_url_suffix
    from env.game_state_tracker import build_game_state_tracker

    agent077, empreinte = charger_acteur_077()
    cadence = cadence_s if cadence_s is not None else (.2 if temps_reel else CADENCE_S)
    jeu = load_game(nom)
    role = jeu.game_roles[0]
    if nom in JEUX:
        commandes, description, controles = JEUX[nom]
    else:
        commandes = (*sorted(role.controls.allowed_keys), None)
        description = jeu.game_rules
        controles = role.prompt.computer_use_controls_section
    politiques = {
        "hasard": lambda graine: jouer_hasard(graine, commandes),
        "12de028": lambda _: agent077().step,
        "phase3": lambda _: AgentPhase3().step,
        "reflexe": lambda _: AgentPhase4(anticiper=False).step,
        "sans_apprentissage": lambda _: AgentPhase4(anticiper=True, apprendre=False, interrompre=True).step,
        "phase4": lambda _: AgentPhase4(anticiper=True, interrompre=True).step,
        "candidat": lambda _: AgentPhase4().step,
        "acgx": lambda _: AgentPhase5().step,
        "acgx2": lambda _: AgentPhase6().step,
        "acgx3": lambda _: AgentPhase7().step,
        "sans_appuis": lambda _: AgentPhase6(appuis=False).step,
    }
    politiques.update(politiques_externes or {})
    lanceur = GameLauncher(game_name=nom, port=port)
    adresse = lanceur.start()
    episodes = []
    try:
        for identifiant in taches:
            tache = load_task(nom, identifiant)
            url = append_url_suffix(adresse, tache.game_url_suffix)
            brief = description
            if objectif_public and tache.task_prompt:
                brief += "\nPublic task objective: " + tache.task_prompt
            for graine in graines:
                for politique in variantes:
                    config = BrowserConfig(game_url=url, width=jeu.width, height=jeu.height,
                                           random_seed=graine, headless=True, speed_multiplier=jeu.speed_multiplier)
                    choisir = politiques[politique](graine)
                    tracker = build_game_state_tracker()
                    evaluer = build_task_evaluator(evaluator_config=tache.evaluator_config)
                    metriques, latences, phases, refus = {}, [], Counter(), 0
                    appliques = Counter()
                    capture_action, ages_conseils, points_sautes = [], [], 0
                    issue = "plafond"
                    derniere = {}
                    traces = []
                    async with BrowserGameManager(config) as navigateur:
                        if not await navigateur.wait_until_actionable(stage="phase4", timeout_s=28):
                            raise RuntimeError("Jeu natif indisponible.")
                        reset = await navigateur.page.evaluate("(seed) => window.gameAPI.reset({seed})", graine)
                        if not isinstance(reset, dict) or not reset.get("ok"):
                            raise RuntimeError("Réinitialisation native non confirmée.")
                        try:
                            await navigateur.pause_game()
                        except RuntimeError as e:
                            if "Execution context was destroyed" not in str(e) or not await navigateur.wait_until_actionable(
                                    stage="stabilisation_apres_reset", timeout_s=12):
                                raise
                            await navigateur.pause_game()
                        initial = await tracker.snapshot(navigateur.page)
                        if initial.state.get("seed") != graine:
                            raise RuntimeError("Graine de l'épisode non confirmée.")
                        if horloge:
                            await navigateur.page.evaluate(SCRIPT_HORLOGE)
                            synchronisation = await ancrage(navigateur.page)
                        if temps_reel:
                            await navigateur.resume_game()
                        origine = perf_counter()
                        for tour in range(budget):
                            debut_creneau = origine + tour * cadence
                            limite_creneau = debut_creneau + cadence
                            arrivee = perf_counter()
                            trace = {"tour": tour, "retard_creneau_ms": 1000 * (arrivee - debut_creneau)}
                            if horloge:
                                traces.append(trace)
                            if temps_reel and arrivee >= limite_creneau:
                                points_sautes += 1
                                trace["saute"] = True
                                continue
                            capture_t0 = perf_counter()
                            capture = await navigateur.page.screenshot(type="jpeg", quality=85, timeout=6000)
                            capture_t1 = perf_counter()
                            temps_obs = capture_t0 - origine if temps_reel else tour * cadence
                            obs = Observation(image=capture, elapsed_s=temps_obs, last_action=derniere, info={
                                "width": jeu.width, "height": jeu.height,
                                "description": brief, "controls": controles,
                            })
                            debut = perf_counter()
                            action = bande(nom, tour, politique) if bande else choisir(obs, [])
                            fin_calcul = perf_counter()
                            if lecture is not None:
                                lecture(nom, identifiant, graine, politique, tour, obs, action)
                            if "age_conseil_ms" in action.meta:
                                ages_conseils.append(action.meta["age_conseil_ms"])
                            latences.append(((fin_calcul if horloge else perf_counter()) - debut) * 1000)
                            touche = action.params.get("key") if action.tool == "press_key" else None
                            touche_proposee = touche
                            valide = action.tool in {"wait", "skip"} or (
                                action.tool == "press_key" and touche is not None and touche in commandes
                            )
                            pointeur = (adapter_souris(action, jeu.width, jeu.height)
                                        if souris and role.controls.allow_clicks else None)
                            valide = valide or pointeur is not None
                            if not valide:
                                refus += 1
                                touche = None
                            retardee = bool(discipline and temps_reel and touche and perf_counter() + .025 >= limite_creneau)
                            if retardee:
                                touche = None
                            derniere = {"ok": valide and not retardee, "tool": action.tool}
                            if horloge:
                                trace.update(capture_debut_ms=1000*capture_t0, capture_fin_ms=1000*capture_t1,
                                             calcul_fin_ms=1000*fin_calcul, touche=touche, touche_proposee=touche_proposee,
                                             maintien_demande_ms=action.params.get("hold_ms", 160),
                                             action=action.tool, phase=action.meta.get("phase",action.tool),
                                             ignore_retard=retardee, entree_ok=valide and not retardee,
                                             conseil=action.meta.get("statut_conseil"), age_conseil_ms=action.meta.get("age_conseil_ms"))
                                derniere.update(appliquee=touche, retard=retardee)
                            phases[action.meta.get("phase", action.tool)] += 1
                            if not temps_reel:
                                await navigateur.resume_game()
                            if pointeur:
                                outil, args = pointeur
                                trace["souris_debut_ms"] = 1000*perf_counter()
                                await getattr(navigateur.page.mouse,outil)(**args)
                                trace.update(souris_acquit_ms=1000*perf_counter(), pointeur=args)
                                appliques[outil] += 1
                            if touche:
                                appliques["press_key"] += 1
                                trace["down_debut_ms"] = 1000*perf_counter()
                                await navigateur.page.keyboard.down(touche)
                                trace["down_acquit_ms"] = 1000*perf_counter()
                            capture_action.append((perf_counter() - capture_t0) * 1000)
                            try:
                                attente = max(0., limite_creneau - perf_counter()) if temps_reel else cadence
                                if touche and durees:
                                    tenue = min(attente, action.params.get("hold_ms", 160) / 1000)
                                    if discipline:
                                        limite_appui = trace["down_debut_ms"]/1000 + action.params.get("hold_ms", 160)/1000
                                        tenue = max(0., min(limite_creneau, limite_appui)-perf_counter())
                                    await asyncio.sleep(tenue)
                                    trace["up_debut_ms"] = 1000*perf_counter()
                                    await navigateur.page.keyboard.up(touche)
                                    trace["up_acquit_ms"] = 1000*perf_counter()
                                    touche = None
                                    await asyncio.sleep(max(0., limite_creneau-perf_counter()) if discipline else max(0., attente-tenue))
                                else:
                                    await asyncio.sleep(attente)
                            finally:
                                if touche:
                                    await navigateur.page.keyboard.up(touche)
                                if not temps_reel:
                                    await navigateur.pause_game()
                            etat = await tracker.snapshot(navigateur.page)
                            verdict = await evaluer(state=etat.state, step_index=tour + 1, metrics=metriques)
                            if horloge:
                                trace["juge_fin_ms"] = 1000*perf_counter()
                            metriques = dict(verdict.metrics or {})
                            if verdict.should_stop or verdict.should_reset:
                                issue = str(verdict.status)
                                break
                        if horloge:
                            synchronisation_fin = await ancrage(navigateur.page)
                            temps_page = await navigateur.page.evaluate("window.__ggaHorlogePhase8?.vider() ?? null")
                    episode = {"tache": identifiant, "graine": graine, "politique": politique, "score": metriques.get("score"),
                               "progression": metriques.get("progress"), "decisions": len(latences), "issue": issue,
                               "latence_ms": quantiles_ms(latences), "phases": dict(phases), "refus": refus,
                               "capture_vers_entree_ms": quantiles_ms(capture_action), "points_sautes": points_sautes,
                               "age_conseils_ms": quantiles_ms(ages_conseils)}
                    if souris:
                        episode["entrees_appliquees"] = dict(appliques)
                    if horloge:
                        episode["horloge"] = (decrire_horloge(traces, temps_page, [synchronisation,synchronisation_fin])
                                              if temps_page else {"erreur":"contexte navigateur remplacé"})
                        episode["trace"] = traces
                        episode["discipline"] = discipline
                    episodes.append(episode)
                    print(identifiant, graine, politique, episode["score"], dict(phases), flush=True)
    finally:
        lanceur.stop()
    return {"jeu": nom, "source_gameworld": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
            "sha_code_reference": empreinte, "gel_pendant_decision": not temps_reel, "cadence_s": cadence,
            "budget_decisions": budget, "respect_durees": durees, "episodes": episodes}


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--graines", nargs="+", type=int, default=(853, 857, 859))
    p.add_argument("--jeu", choices=(*JEUX, *JEUX_CATALOGUE), default="05_breakout")
    p.add_argument("--taches", nargs="+")
    p.add_argument("--budget", type=int, default=180)
    p.add_argument("--port", type=int, default=8273)
    p.add_argument("--temps-reel", action="store_true", help="Laisse le jeu avancer pendant la capture et la décision.")
    p.add_argument("--respecter-durees", action="store_true", help="Applique la durée de touche demandée à chaque acteur.")
    p.add_argument("--souris", action="store_true", help="Applique les commandes souris autorisées par le catalogue.")
    p.add_argument("--objectif-public", action="store_true", help="Ajoute au brief l'objectif public de la tâche.")
    p.add_argument("--variantes", nargs="+",
                   choices=("hasard", "12de028", "phase3", "reflexe", "sans_apprentissage", "phase4", "candidat",
                            "acgx", "acgx2", "acgx3", "sans_appuis"),
                   default=("hasard", "12de028", "reflexe", "sans_apprentissage", "phase4"))
    a = p.parse_args()
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    os.chdir(source)
    sys.path.insert(0, str(source))
    taches = a.taches or [a.jeu.split("_", 1)[0] + "_01"]
    rapport = asyncio.run(mesurer(source, a.jeu, a.graines, a.budget, taches, a.variantes, a.port,
                                 a.temps_reel, a.respecter_durees, souris=a.souris, objectif_public=a.objectif_public))
    sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
