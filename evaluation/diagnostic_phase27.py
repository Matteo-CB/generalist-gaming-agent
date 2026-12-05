"""Read-only diagnostic of Phase 27: the four official examples for their full ten minutes, played locally
through the official SDK against a temporary private HF Job that only serves the model.

The agent is the exact source bundled in the job; nothing is tuned on what this reports. Every model call
crosses this machine's network link: the player answers later here than it would next to the model.
"""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import fmean
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from evaluation.bench_hf_rtx6000 import Log, LocalInference, PORT_DIAGNOSTIC24, digest, load_agent, write_json
from harnais_local.chargeur import resoudre_donnees

BRAS = "27-final"


def memoire_mo():
    """Resident memory of this process (the agent runs in it), in megabytes; None where it cannot be read."""
    try:
        import psutil
        return psutil.Process().memory_info().rss/1e6
    except Exception:
        return None


def pente_mo_h(releves):
    """Least-squares slope of (seconds, megabytes) readings, in megabytes per hour; the first minute is left
    out (the agent is still filling its buffers)."""
    points = [(t, m) for t, m in releves if t >= 60. and m is not None]
    if len(points) < 4:
        return None
    mt, mm = sum(t for t, _ in points)/len(points), sum(m for _, m in points)/len(points)
    variance = sum((t-mt)**2 for t, _ in points)
    return 3600.*sum((t-mt)*(m-mm) for t, m in points)/variance if variance else None


def connexion27(billet):
    info = json.loads(billet.read_bytes())
    ident = re.search(r"\bid=([0-9a-f]{24})\b", info["launch_output"])
    if not ident or not info.get("port_prive") or not info["run_id"].startswith("27-public-"):
        raise ValueError("An authenticated diagnostic job is required")
    racine = f"https://{ident[1]}--{PORT_DIAGNOSTIC24}.hf.jobs"
    token = os.environ["HF_TOKEN"]
    opener = build_opener(ProxyHandler({}))

    def envoyer(chemin, data=None, timeout=12.):
        req = Request(racine+chemin, data=data, headers={"Authorization": f"Bearer {token}",
                                                         "Content-Type": "application/json"})
        return opener.open(req, timeout=timeout)

    return envoyer, info


def diagnostic27(billet, sorties, *, graine=40510, minutes=10., jeux=None, attente=780.):
    donnees = resoudre_donnees()
    from gga.game import Game
    from evaluation.score_public_phase13 import JEUX_SCORE13, ScoreCave13, hud_cave13, installer_lecteurs13, score_jeu13
    from notebooks.generer_phase27 import code_bras27

    envoyer, info = connexion27(billet)
    del os.environ["HF_TOKEN"]                                # the browser subprocess never needs this credential
    sorties.mkdir(parents=True, exist_ok=True)
    source = code_bras27(BRAS).encode()
    empreinte = digest(source)
    if empreinte != info["sources_sha256"][BRAS]:
        raise ValueError("The diagnostic must use the exact bundled candidate")
    (sorties/f"{BRAS}.py").write_bytes(source)
    secondes = int(minutes*60)
    fin = time.monotonic()+attente
    while True:
        try:
            with envoyer("/health", timeout=8.) as res:
                if res.status == 200:
                    break
        except (URLError, TimeoutError):
            pass
        if time.monotonic() >= fin:
            raise TimeoutError("The private diagnostic model did not start")
        time.sleep(8.)
    installer_lecteurs13(donnees, lire_etages=True)
    os.environ["GGA_SEED"] = str(graine)
    rapport = {"revision": info["revision"], "sha256_agent": empreinte, "graine": graine, "duree_s": secondes,
               "transport": "HTTP privé, partie SDK locale, latence réseau incluse", "episodes": []}
    actions = Log(sorties/"ticks.jsonl")
    try:
        for jeu in sorted(jeux or JEUX_SCORE13):
            ident = f"{BRAS}/{jeu}/{graine}"
            transport = LocalInference(ident, Log(sorties/"calls.jsonl"))
            transport.open = lambda req, timeout: envoyer("/v1/chat/completions", req.data, timeout)
            agent = load_agent(sorties, BRAS, empreinte, transport)
            instance = Game(jeu)
            cave = ScoreCave13() if jeu == "cavebots" else None
            episode = {"jeu": jeu, "id": ident, "decisions": 0, "refus_sdk": 0, "exceptions": 0}
            releves, releve_t = [], -30.
            try:
                instance.initialize({"minutes": minutes, "wall_s": secondes+150})
                outils = instance.tools()
                while not instance.is_terminal():
                    obs = instance.get_observation()
                    if instance.is_terminal() or not obs.info.get("remaining_s"):
                        break
                    transport.t = obs.elapsed_s
                    if obs.elapsed_s-releve_t >= 30.:
                        releve_t = obs.elapsed_s
                        releves.append((obs.elapsed_s, memoire_mo()))
                    if cave and obs.image:
                        cave.observer(obs.elapsed_s, hud_cave13(obs.image))
                    temps = time.monotonic()
                    action = agent.step(obs, outils)
                    duree = (time.monotonic()-temps)*1000
                    retour = instance.handle_tool(action.tool, action.params)
                    refuse = (retour.get("accepted") is False or retour.get("ok") is False) and not instance.is_terminal()
                    episode["decisions"] += 1
                    episode["exceptions"] += action.meta.get("phase21") == "erreur"
                    episode["refus_sdk"] += refuse
                    actions.add({"episode": ident, "t": transport.t, "tool": action.tool, "params": action.params,
                                 "meta": action.meta, "refused": refuse, "step_ms": duree,
                                 "images": len(obs.frames or ())})
                episode.update(score=score_jeu13(instance, cave, secondes), t_s=transport.t, stats=agent.bilan27(),
                               memoire={"releves_mo": [None if m is None else round(m, 1) for _, m in releves],
                                        "pente_mo_h": pente_mo_h(releves)})
            finally:
                instance.stop()
                if agent.coach.fil is not None:
                    agent.coach.fil.join(150)
                agent.fermer(5)
            rapport["episodes"].append(episode)
            write_json(sorties/"diagnostic-public.json", rapport)
        bornes = [e["score"].get("normalized_bounds") for e in rapport["episodes"]]
        if all(bornes):
            rapport[f"P_{secondes}s"] = [fmean(b[i] for b in bornes) for i in (0, 1)]
        write_json(sorties/"diagnostic-public.json", rapport)
    finally:
        try:
            with envoyer("/finish", b""):
                pass
        except URLError:
            pass                                             # the HF hard timeout also terminates this job
    return rapport


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("billet", type=Path)
    parser.add_argument("sorties", type=Path)
    parser.add_argument("--minutes", type=float, default=10.)
    parser.add_argument("--jeux", nargs="*")
    args = parser.parse_args()
    print(json.dumps(diagnostic27(args.billet, args.sorties, minutes=args.minutes, jeux=args.jeux), ensure_ascii=False))
