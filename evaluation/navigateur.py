"""Mesure un agent sur les episodes publics du harnais officiel."""

from __future__ import annotations

import json
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from agent import VERSION_AGENT, Agent
from agent.protocole import verifier_cles_chaine
from harnais_local.chargeur import resoudre_donnees


def executer_banc_navigateur(
    minutes: float | None = None,
    *,
    construire_agent: Callable[[], Any] = Agent,
    version: str = VERSION_AGENT,
) -> dict[str, Any]:
    """Joue chaque episode public avec une seule instance, au rythme de Game."""
    resoudre_donnees()
    from gga.browser import page_seed
    from gga.game import Game
    from gga.scoring import aggregate
    from gga.spec import load_games

    specifications = [spec for spec in load_games().values() if spec.published]
    if not specifications:
        raise RuntimeError("Aucun jeu public dans le registre officiel.")
    if minutes is not None and not 0 < minutes <= min(spec.minutes for spec in specifications):
        raise ValueError("La duree doit etre positive et ne pas depasser la duree officielle.")

    debut = time.perf_counter()
    agent = construire_agent()
    demarrage_s = time.perf_counter() - debut
    resultats = {}
    latences: list[float] = []
    refus_total = 0
    configurer_headless = "GGA_HEADLESS" not in os.environ
    os.environ.setdefault("GGA_HEADLESS", "1")
    try:
        for spec in specifications:
            jeu = Game(spec.id)
            duree = spec.minutes if minutes is None else minutes
            print(f"{spec.id}: lancement ({duree:g} min)", flush=True)
            bilan, mesures = jouer_episode(agent, jeu, duree)
            resultats[spec.id] = bilan
            latences.extend(mesures)
            refus_total += bilan["actions_refusees"]
            print(f"{spec.id}: {bilan['statut']}, score={bilan['score_normalise']}, tours={bilan['tours']}", flush=True)
    finally:
        if configurer_headless:
            os.environ.pop("GGA_HEADLESS", None)

    scores = {gid: jeu["score_normalise"] for gid, jeu in resultats.items()}
    tous_scores = all(score is not None for score in scores.values())
    ok_technique = demarrage_s < 900 and refus_total == 0 and all(
        jeu["statut"] != "erreur" for jeu in resultats.values()
    )
    return {
        "version": version,
        "mode": "navigateur_officiel",
        "seed": page_seed(),
        "duree_agent_init_s": round(demarrage_s, 4),
        "duree_totale_s": round(time.perf_counter() - debut, 3),
        "nb_jeux": len(resultats),
        "nb_tours_total": len(latences),
        "actions_refusees": refus_total,
        "latence_mediane_ms": round(statistics.median(latences), 4) if latences else None,
        "latence_max_ms": round(max(latences), 4) if latences else None,
        "moyenne_normalisee": aggregate(scores) if tous_scores else None,
        "ok_technique": ok_technique,
        "ok": ok_technique and tous_scores,
        "jeux": resultats,
    }


def jouer_episode(agent: Any, jeu: Any, minutes: float) -> tuple[dict[str, Any], list[float]]:
    debut_episode = time.perf_counter()
    latences: list[float] = []
    latences_transport: list[float] = []
    ages_image: list[float] = []
    frame_precedente = None
    erreurs: Counter[str] = Counter()
    phases_acceptees: Counter[str] = Counter()
    refus = 0
    try:
        outils = jeu.tools()
        jeu.initialize({"minutes": minutes})
        while not jeu.is_terminal():
            obs = jeu.get_observation()
            if obs.info["remaining_s"] == 0:
                break
            retour = obs.last_action
            temps_reponse = retour.get("wall_latency_s")
            frame_action = retour.get("frame")
            if retour.get("ok"):
                if isinstance(temps_reponse, (int, float)) and temps_reponse >= 0:
                    latences_transport.append(1000 * temps_reponse)
                if isinstance(frame_action, int) and frame_precedente is not None and frame_action >= frame_precedente:
                    ages_image.append(1000 * (frame_action - frame_precedente) / obs.info["fps"])
            frame_precedente = obs.frame
            debut = time.perf_counter()
            try:
                action = agent.step(obs, outils)
            except Exception as exc:
                action = None
                erreurs[f"step: {type(exc).__name__}"] += 1
            else:
                if action is None:
                    erreurs["action manquante"] += 1
                    refus += 1
            latence = time.perf_counter() - debut
            latences.append(latence * 1000)
            if latence >= 90:
                erreurs["limite step de 90 s atteinte"] += 1
                break

            nom, params, phase = "skip", {}, "repli_harnais"
            if action is not None:
                try:
                    if not isinstance(action.tool, str) or not isinstance(action.params, dict) or not isinstance(action.meta, dict):
                        raise TypeError("Action doit contenir un nom str et deux dictionnaires JSON")
                    verifier_cles_chaine(action.params, "params")
                    verifier_cles_chaine(action.meta, "meta")
                    json.dumps({"tool": action.tool, "params": action.params, "meta": action.meta}, allow_nan=False)
                    nom, params = action.tool, action.params
                    phase = action.meta.get("phase", nom)
                    if not isinstance(phase, str):
                        phase = nom
                except (AttributeError, TypeError, ValueError) as exc:
                    erreurs[f"action: {exc}"] += 1
                    refus += 1
            verdict = jeu.handle_tool(nom, params)
            if verdict["ok"]:
                phases_acceptees[phase] += 1
            elif verdict.get("error") != "episode is stopped":
                refus += 1
    except Exception as exc:
        erreurs[f"harnais: {type(exc).__name__}: {exc}"] += 1
    finally:
        jeu.stop()

    score = jeu.get_score()
    if hasattr(os, "getloadavg"):
        rendu = jeu.render_stats
    else:
        # render_stats appelle os.getloadavg, indisponible sous Windows.
        rendu = {
            "load_s": round(jeu.load_s, 3),
            "game_s": jeu.elapsed_s,
            "wall_capped_s": jeu.wall_capped,
            "wall_total_s": round(time.perf_counter() - debut_episode, 3),
        }
    if jeu.driver_error:
        erreurs[jeu.driver_error] += 1
    if rendu and rendu["wall_capped_s"] is not None:
        erreurs["budget mural du harnais atteint"] += 1
    if score is None and jeu.reader is not None:
        erreurs["aucune lecture de score officielle"] += 1
    if not latences:
        erreurs["aucune decision mesuree"] += 1
    return {
        "statut": "erreur" if erreurs or refus else ("sans_lecteur" if jeu.reader is None else "ok"),
        "minutes": minutes,
        "tours": len(latences),
        "lecteur_officiel": jeu.reader is not None,
        "score_brut": jeu.best_value,
        "score_normalise": score,
        "actions_refusees": refus,
        "phases_acceptees": dict(phases_acceptees),
        "latence_mediane_ms": round(statistics.median(latences), 4) if latences else None,
        "latence_max_ms": round(max(latences), 4) if latences else None,
        "latence_step_ms": quantiles_ms(latences),
        "latence_remise_reponse_ms": quantiles_ms(latences_transport),
        "age_image_a_application_ms": quantiles_ms(ages_image),
        "erreurs": dict(erreurs),
        "cadence": jeu.cadence_stats,
        "rendu": rendu,
    }, latences


def quantiles_ms(valeurs: list[float]) -> dict[str, float | int | None]:
    valeurs = sorted(valeurs)
    return {
        "n": len(valeurs), **{
            f"p{p}": round(valeurs[(p * len(valeurs) + 99) // 100 - 1], 4) if valeurs else None
            for p in (50, 95, 99)
        },
    }
