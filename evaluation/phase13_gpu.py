"""Paired, live 90-second benchmark for the three exact agent sources."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path
from statistics import fmean

import numpy as np

from evaluation.score_public_phase13 import JEUX_SCORE13, ScoreCave13, hud_cave13, installer_lecteurs13, score_jeu13
from outils.sglang_phase13 import memoire13
from gga.agent_worker import AgentWorker
from gga.game import Game
from gga.spec import REPO, load_games

SECONDES13 = 90
GRAINES13 = (18997, 61073)
BRAS13 = ("11c", "12", "13")
DELTA_CLAIR13 = .02
MARGE_JEU13 = .03


def score_ep13(game_id, seed, agent_path, logs, *, secondes=SECONDES13, observateur=None):
    os.environ["GGA_SEED"] = str(seed)
    cave = ScoreCave13() if game_id == "cavebots" else None
    observations = refus = actives = 0
    phases = {}
    dernier_ptr = None
    last = 0.
    snapshot = {}
    d0 = time.perf_counter()
    with closing(AgentWorker(str(agent_path), log_path=str(logs))) as agent:
        jeu = Game(game_id)
        try:
            jeu.initialize({"minutes":secondes/60,"wall_s":secondes+85})
            outils = jeu.tools()
            while not jeu.is_terminal():
                o = jeu.get_observation()
                if jeu.is_terminal() or o.info.get("remaining_s")==0:
                    break
                last = o.elapsed_s
                held=o.held or {}
                ptr=held.get("pointer")
                actives += bool(held.get("keys") or held.get("buttons") or ptr is not None and dernier_ptr not in (None,ptr))
                dernier_ptr=ptr
                observations += 1
                a=agent.step(o,outils)
                phases[a.meta.get("phase","autre")]=phases.get(a.meta.get("phase","autre"),0)+1
                snapshot=a.meta.get("banc_phase13",snapshot)
                # The local score is read only here, in the benchmark process.
                if cave and o.image:
                    cave.observer(o.elapsed_s,hud_cave13(o.image))
                recette=jeu.handle_tool(a.tool,a.params)
                refus += recette.get("ok") is False or recette.get("accepted") is False
                if observateur is not None:
                    mesure=score_jeu13(jeu,cave,last) if cave else jeu.best_value
                    observateur(o,a,recette,mesure,snapshot)
        finally:
            jeu.stop()
        score=score_jeu13(jeu,cave,secondes)
    return {"jeu":game_id,"graine":seed,"budget_s":secondes,"dernier_t_s":last,
            "duree_murale_s":time.perf_counter()-d0,"observations":observations,
            "taux_actif":actives/max(1,observations),"refus_sdk":refus,"phases":phases,
            "stats":snapshot,"score_local":score}


def comparer13(episodes, seeds=GRAINES13, bras=BRAS13):
    par={(e["bras"],e["jeu"],e["graine"]):e for e in episodes}
    grille = {(b,j,s) for b in bras for j in JEUX_SCORE13 for s in seeds}
    if len(par)!=len(episodes) or par.keys()!=grille:
        return {"complet":False,"raison":"grille A/B/C incomplète"}
    if any(len(e.get("score_local",{}).get("normalized_bounds",[]))!=2 or e["dernier_t_s"]<SECONDES13-2
           for e in episodes):
        return {"complet":False,"raison":"lecture manquante ou durée écourtée"}
    agregats={}
    for b in bras:
        bloc=[par[b,j,s]["score_local"]["normalized_bounds"] for j in sorted(JEUX_SCORE13) for s in seeds]
        agregats[b]=[fmean(d[i] for d in bloc) for i in (0,1)]
    differences={}
    candidat = bras[-1]
    for b in bras[:-1]:
        gains = {j: fmean(par[candidat,j,s]["score_local"]["normalized_bounds"][0]
                         -par[b,j,s]["score_local"]["normalized_bounds"][1] for s in seeds)
                 for j in sorted(JEUX_SCORE13)}
        repetitions = [fmean(par[candidat,j,s]["score_local"]["normalized_bounds"][0]
                              -par[b,j,s]["score_local"]["normalized_bounds"][1] for j in sorted(JEUX_SCORE13))
                       for s in seeds]
        global_ = fmean(gains.values())
        differences[b]={"gain_min":global_,"par_jeu":gains,"par_graine":repetitions,
                        "gain_clair":global_>=DELTA_CLAIR13 and min(repetitions)>0 and min(gains.values())>=-MARGE_JEU13}
    return {"complet":True,"moyennes_bornees":agregats,"differences":differences,
            "superieur_aux_deux":all(x["gain_clair"] for x in differences.values())}


def seuils13(r):
    candidat=[e for e in r["episodes"] if e["bras"]=="13"]
    stats=[e.get("stats",{}).get("compteurs",{}) for e in candidat]
    prompt=sum(s.get("acteur_tokens_prompt",0) for s in stats)
    caches=sum(s.get("acteur_tokens_cache",0) for s in stats)
    cache=caches/max(1,prompt)
    strict=min((s.get("macros_strictes",0)/max(1,s.get("reponses",0)) for s in stats),default=0.)
    ref=r["comparaison"]
    ram=r["ram_apres"].get("memory.current",float("inf"))
    technique=(len(candidat)==4*len(r["graines"]) and r["demarrage_notebook_s"]<560
               and r["mode"]=="mtp" and r["http_health"]==200 and ram<110 and cache>.50 and strict>=.95
               and all(e.get("refus_sdk")==0 and s.get("refus",0)==0 for e,s in zip(candidat,stats)))
    return {"technique":technique,"cache_fraction":cache,"minimum_macros_strictes":strict,
            "competitive":ref.get("superieur_aux_deux",False),
            "seuil_envoi":technique and ref.get("superieur_aux_deux",False)}


def percentiles13(values):
    return dict(zip(("p50","p95","p99"),map(float,np.quantile(values,(.5,.95,.99))))) if values else {}


def banc13(codes, sources, serveur, debut, sortie, seeds=GRAINES13, *, bras=BRAS13,
           seuils=seuils13, fichier="phase13-gpu.json", lire_etages=False):
    assert {s.id for s in load_games().values() if s.published}==JEUX_SCORE13
    installer_lecteurs13(REPO, lire_etages=lire_etages)
    sortie=Path(sortie)
    agents=sortie/"agents-banc"
    agents.mkdir(exist_ok=True)
    if set(bras) != set(codes) or len(bras) != len(codes):
        raise ValueError("Les bras et les sources du banc doivent correspondre exactement.")
    for identifiant,code in codes.items():
        (agents/f"{identifiant}.py").write_text(code+INSTRUMENTATION13,encoding="utf-8")
    rapport={"source":sources,"mode":serveur.mode_actif,"http_health":200,"ram":serveur.ram13,
              "ram_apres":serveur.ram13["apres"],"demarrage_sglang_s":serveur.demarrage_s,
              "demarrage_notebook_s":time.perf_counter()-debut,"graines":seeds,"episodes":[]}
    dest=sortie/fichier
    arret, vram = threading.Event(), []

    def observer_vram():
        while not arret.is_set():
            try:
                mesure=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                                                text=True,timeout=5)
                vram.append(int(mesure.splitlines()[0])/1024.)
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            arret.wait(1)

    thread=threading.Thread(target=observer_vram,daemon=True)
    thread.start()
    try:
        for i,seed in enumerate(seeds):
            for j,jeu in enumerate(sorted(JEUX_SCORE13)):
                cycle=(i+j)%len(bras)
                for b in bras[cycle:]+bras[:cycle]:
                    print(f"Benchmark {jeu} / {b} / {seed}",flush=True)
                    try:
                        ep=score_ep13(jeu,seed,agents/f"{b}.py",sortie/f"phase13-agent-{b}-{jeu}-{seed}.log")
                    except Exception as exc:
                        ep={"jeu":jeu,"graine":seed,"erreur":f"{type(exc).__name__}: {exc}"[:500]}
                    ep.update(bras=b,ram_fin=memoire13())
                    ep["latences"]= {k:percentiles13(v) for k,v in ep.get("stats",{}).items() if k.endswith("_ms")}
                    rapport["episodes"].append(ep)
                    print(json.dumps({k:v for k,v in ep.items() if k!="stats"},ensure_ascii=False),flush=True)
                    dest.write_text(json.dumps(rapport,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    finally:
        arret.set()
        thread.join(timeout=6)
    rapport["pic_vram_gio"]=max(vram) if vram else None
    rapport["comparaison"]=comparer13(rapport["episodes"],seeds,bras)
    rapport["seuils"]=seuils(rapport)
    dest.write_text(json.dumps(rapport,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(rapport["comparaison"],rapport["seuils"],flush=True)


INSTRUMENTATION13 = """

class Agent(Agent):
    def step(self, obs, tools):
        a = super().step(obs, tools)
        if self.statistiques.get("decisions", 0) % 4 == 0 or obs.info.get("remaining_s", 10) < 1.0:
            meta = dict(a.meta)
            meta["banc_phase13"] = {
                "compteurs": dict(self.statistiques),
                "acteur_ms": list(self.latences_inference_ms)[-180:],
                "coach_ms": list(self.latences_coach_ms)[-40:],
                "age_application_ms": list(self.ages_application_ms)[-180:],
                "age_application_sdk_ms": list(getattr(self, "ages_application_sdk_ms", ()))[-180:],
                "see": list(getattr(self, "see_exemples", ())),
                "exemples_valides": list(self.reponses_valides),
                "exemples_rejetes": list(self.reponses_invalides),
                "erreurs": list(self.erreurs_vlm),
                "survival_s": list(self.vies13.survies) if hasattr(self,"vies13") else [],
            }
            return Action(a.tool,a.params,meta)
        return a
"""
