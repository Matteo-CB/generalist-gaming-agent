"""Evaluate isolated Phase 8 skills on new public benchmark episodes."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from agent.candidat_phase8 import AgentPhase8
from evaluation import leaderboard_local
from evaluation.phase4_gameworld import mesurer
from evaluation.phase8_combat_mural import jouer
from evaluation.revisions_phase8 import revision_phase8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--gamedojo", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    a = p.parse_args()
    cfg = json.loads(Path(__file__).with_name("protocole_pilotes_phase8.json").read_bytes())
    source, dojo, sortie = a.gameworld.resolve(strict=True), a.gamedojo.resolve(strict=True), a.sortie.resolve()
    leaderboard_local.RACINE = Path(os.environ.get("GGA_REPO_SOURCE", leaderboard_local.RACINE))
    champion, sha = revision_phase8("champion")
    rapport = {"protocole": cfg, "champion_sha256": sha, "gameworld": [], "gamedojo": []}

    def sauvegarder():
        sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False) + "\n", encoding="utf8")

    os.chdir(source)
    sys.path.insert(0, str(source))
    for j, (jeu, tache, ablation) in enumerate(cfg["jeux"]):
        variantes = {
            "champion": lambda _: champion().step,
            ablation: lambda _: AgentPhase8(dosage=ablation == "dosage",
                                             trajectoire=ablation == "voie_libre").step,
        }
        for i, graine in enumerate(cfg["graines"]):
            ordre = list(variantes)[::(-1 if (i+j) % 2 else 1)]
            banc = asyncio.run(mesurer(source, jeu, [graine], cfg["budget"], [tache], ordre, a.port,
                                        True, True, variantes, horloge=True))
            rapport["gameworld"].append(banc)
            sauvegarder()

    sys.path.insert(0, str(dojo / "environments/games/prototype"))
    import bossbench

    conf = cfg["combat"]
    for j, cas in enumerate(conf["cas"]):
        for i, graine in enumerate(conf["graines"]):
            modes = conf["modes"][::(-1 if (i+j) % 2 else 1)]
            for mode in modes:
                env = bossbench.make_policy_env(cas, time_mode="wallclock_rt")
                acteur = (champion() if mode == "champion" else
                          AgentPhase8(strategie="impulsion", dosage=False, trajectoire=False) if mode == "impulsion"
                          else None)
                try:
                    resultat = jouer(env, bossbench, acteur, mode, graine, conf["budget"])
                finally:
                    env.close()
                rapport["gamedojo"].append({"cas": cas, "mode": mode, **resultat})
                sauvegarder()
                print(cas, graine, mode, resultat["degats"], resultat["victoire"], flush=True)


if __name__ == "__main__":
    main()
