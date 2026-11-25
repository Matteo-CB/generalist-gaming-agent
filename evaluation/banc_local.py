"""Banc d'evaluation local multi-jeux pour agents API 1.3."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from agent import VERSION_AGENT, Agent
from agent.protocole import Observation, ToolSpec, verifier_cles_chaine
from harnais_local.chargeur import (
    RACINE,
    charger_registre_jeux,
    moyenne_classement,
    normaliser_score,
    plancher_effectif,
    resoudre_donnees,
)

# Descripteurs de repli identiques a games.json pour le mode hors ligne sans donnees
SCENARIOS_REPLI: dict[str, dict[str, Any]] = {
    "asteroid_capitalist": {
        "viewport": [1600, 1000],
        "description": "Destroy rival ships and earn dollars.",
        "controls": "Click Play to start. Use WASD or arrow keys, move pointer and click to fire.",
        "published": True,
        "scoring": {"metric": "dollars", "direction": "maximize", "reference": 5760},
    },
    "blarglike": {
        "viewport": [1600, 1000],
        "description": "Traverse a turn-based dungeon and take the stairs down.",
        "controls": "Press any key to begin; use the arrow keys; press R to play again.",
        "published": True,
        "scoring": {"metric": "score", "direction": "maximize", "reference": 902, "floor": 1},
    },
    "cavebots": {
        "viewport": [1600, 900],
        "description": "Dig tunnels, build turrets, defend the Core.",
        "controls": "Click PLAY. Left-click to dig; press Q, W, E, R to build.",
        "published": True,
        "scoring": {"metric": "survival_seconds", "direction": "maximize", "reference": 600},
    },
    "off_line": {
        "viewport": [640, 640],
        "description": "Stay on the green line and collect blue squares.",
        "controls": "Press Space to start, and again after dying; use the arrow keys to steer.",
        "published": True,
        "scoring": {"metric": "score", "direction": "maximize", "reference": 781},
    },
}


def charger_scenarios() -> dict[str, dict[str, Any]]:
    """Charge les 4 jeux publics depuis games.json si disponible, sinon repli."""
    try:
        registre = charger_registre_jeux()
        def_vp = registre.get("default_viewport", [1600, 1000])
        scenarios: dict[str, dict[str, Any]] = {}
        for gid, row in registre["games"].items():
            scenarios[gid] = {
                "viewport": list(row.get("viewport", def_vp)),
                "description": row["description"],
                "controls": row["controls"],
                "published": bool(row.get("published", False)),
                "scoring": row.get("scoring"),
            }
        return scenarios
    except FileNotFoundError:
        return dict(SCENARIOS_REPLI)


def construire_outils(largeur: int, hauteur: int) -> list[ToolSpec]:
    """Construit la liste minimale de ToolSpec API 1.3 pour le banc local."""
    try:
        resoudre_donnees()
        from gga.protocol import tools as gga_tools  # type: ignore[import-not-found]

        return gga_tools(largeur, hauteur)
    except FileNotFoundError:
        noms = (
            "click",
            "move",
            "drag",
            "scroll",
            "press_key",
            "hold_keys",
            "key_down",
            "key_up",
            "wait",
            "sequence",
            "skip",
        )
        return [ToolSpec(name=n, description=n, parameters={"type": "object"}) for n in noms]


def executer_banc_hors_ligne(tours_par_jeu: int = 8) -> dict[str, Any]:
    """Mesure la conformite et la latence d'une instance unique d'Agent sur 5 episodes."""
    scenarios = charger_scenarios()
    scenarios["jeu_cache_anonyme"] = {
        "viewport": [1280, 720],
        "description": "Navigate hazards and maximize survival score.",
        "controls": "Press Space to begin, then use arrow keys or click obstacles.",
        "published": False,
        "scoring": {"metric": "score", "direction": "maximize", "reference": 100, "floor": 0},
    }

    agent = Agent()
    verifier_officiel = None
    try:
        resoudre_donnees()
        from gga.protocol import check_action  # type: ignore[import-not-found]

        verifier_officiel = check_action
    except FileNotFoundError:
        verifier_officiel = None

    resultats_jeux: dict[str, Any] = {}
    latences_ms: list[float] = []
    actions_refusees = 0

    for idx_jeu, (gid, spec) in enumerate(scenarios.items(), start=1):
        largeur, hauteur = int(spec["viewport"][0]), int(spec["viewport"][1])
        outils = construire_outils(largeur, hauteur)
        outils_utilisees: list[str] = []

        for tour in range(tours_par_jeu):
            info: dict[str, Any] = {
                "description": spec["description"],
                "controls": spec["controls"],
                "remaining_s": max(0.0, 600.0 - tour * 0.2),
                "width": largeur,
                "height": hauteur,
                "fps": 20,
                "grid_frames": 4,
                "watchdog_frames": 200,
                "max_keys": 8,
                "max_steps": 200,
            }
            if spec.get("published"):
                info["game_id"] = gid
                info["title"] = gid
            obs = Observation(
                image=b"\xff\xd8\xff\xd9",
                elapsed_s=round(tour * 0.2, 3),
                info=info,
                held={"keys": [], "buttons": [], "pointer": None},
                last_action={} if tour == 0 else {"tool": outils_utilisees[-1], "ok": True},
                frame=tour * 4,
            )
            t0 = time.perf_counter()
            action = agent.step(obs, outils)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latences_ms.append(dt_ms)

            verifier_cles_chaine(action.params, f"{gid}.params")
            verifier_cles_chaine(action.meta, f"{gid}.meta")
            json.dumps({"tool": action.tool, "params": action.params, "meta": action.meta}, allow_nan=False)
            if verifier_officiel is not None:
                try:
                    verifier_officiel(action.tool, action.params, largeur, hauteur)
                except ValueError:
                    actions_refusees += 1
            outils_utilisees.append(action.tool)

        sc = spec.get("scoring") or {"direction": "maximize", "reference": 1.0}
        plancher = plancher_effectif(sc)
        score_plancher = normaliser_score(
            float(plancher or 0.0),
            float(sc["reference"]),
            str(sc.get("direction", "maximize")),
            plancher,
        )
        resultats_jeux[gid] = {
            "index_episode": idx_jeu,
            "viewport": [largeur, hauteur],
            "tours": tours_par_jeu,
            "outils": outils_utilisees,
            "verification_officielle": verifier_officiel is not None,
            "score_plancher_normalise": score_plancher,
        }

    scores_normalises = {k: v["score_plancher_normalise"] for k, v in resultats_jeux.items()}
    return {
        "version": VERSION_AGENT,
        "mode": "hors_ligne_contrat",
        "verification_officielle_active": verifier_officiel is not None,
        "nb_jeux": len(resultats_jeux),
        "nb_tours_total": len(latences_ms),
        "actions_refusees": actions_refusees,
        "latence_mediane_ms": round(statistics.median(latences_ms), 4),
        "latence_max_ms": round(max(latences_ms), 4),
        "moyenne_plancher": moyenne_classement(scores_normalises),
        "jeux": resultats_jeux,
    }


def comparer_rapports(nouveau: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Compare deux rapports de banc local selon la regle monotone."""
    ref_ok = int(reference.get("actions_refusees", 0))
    new_ok = int(nouveau.get("actions_refusees", 0))
    return {
        "nouvelle_version": nouveau.get("version"),
        "reference_version": reference.get("version"),
        "delta_actions_refusees": new_ok - ref_ok,
        "delta_latence_max_ms": round(
            float(nouveau.get("latence_max_ms", 0.0)) - float(reference.get("latence_max_ms", 0.0)), 4
        ),
        "delta_moyenne": round(
            float(nouveau.get("moyenne_plancher", 0.0)) - float(reference.get("moyenne_plancher", 0.0)), 6
        ),
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hors-ligne", action="store_true", help="Execute le banc hors ligne rapide")
    parser.add_argument("--tours", type=int, default=8, help="Tours simules par jeu")
    parser.add_argument("--sortie", type=Path, default=RACINE / "build" / "eval-v0-hors-ligne.json")
    parser.add_argument("--contre", type=Path, default=None, help="Rapport JSON de reference")
    args = parser.parse_args()

    rapport = executer_banc_hors_ligne(tours_par_jeu=args.tours)
    if args.contre is not None and args.contre.is_file():
        ref = json.loads(args.contre.read_text(encoding="utf-8"))
        rapport["comparaison"] = comparer_rapports(rapport, ref)

    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Banc local {rapport['version']}: {rapport['nb_jeux']} jeux, "
        f"{rapport['nb_tours_total']} tours, refusees={rapport['actions_refusees']}, "
        f"latence max={rapport['latence_max_ms']:.3f} ms"
    )


if __name__ == "__main__":
    principal()
