"""Phase 14 paired public practice benchmark. Score and traces stay in the parent process."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image

from evaluation.phase13_gpu import (GRAINES13, INSTRUMENTATION13, JEUX_SCORE13, REPO,
                                    installer_lecteurs13, percentiles13, score_ep13)
from outils.tracer_html import tracer_html, vignette14


DUREES14={jeu:210 if jeu=="cavebots" else 90 for jeu in JEUX_SCORE13}


def comparer14(episodes, *, jeux=tuple(sorted(JEUX_SCORE13)), graines=GRAINES13, bras=("13c","11c")):
    attendu={(b,j,g) for b in bras for j in jeux for g in graines}
    par={(e["bras"],e["jeu"],e["graine"]):e for e in episodes}
    if attendu!=par.keys() or len(par)!=len(episodes):
        return {"complet":False,"raison":"grille incomplète ou doublons"}
    if any(e.get("budget_s")!=DUREES14[j] or e.get("dernier_t_s",0)<DUREES14[j]-2
           or len(e.get("score_local",{}).get("normalized_bounds",[]))!=2 for (_,j,_),e in par.items()):
        return {"complet":False,"raison":"durée ou score manquant"}
    def calculer(ensemble):
        def bornes(b,i):
            return fmean(par[b,j,g]["score_local"]["normalized_bounds"][i]
                         for j in ensemble for g in graines)
        scores={b:[bornes(b,0),bornes(b,1)] for b in bras}
        reference=scores[bras[0]]
        return {"bornes":scores,"deltas_conservateurs_vs_reference":{
            b:r[0]-reference[1] for b,r in scores.items() if b!=bras[0]}}
    resultat={"complet":True,"reference":bras[0],"par_jeu":{j:calculer((j,)) for j in jeux}}
    if set(jeux)==JEUX_SCORE13:
        resultat["moyenne_4_jeux"]=calculer(jeux)
        resultat["moyenne_3_jeux_hors_offline"]=calculer(tuple(j for j in jeux if j!="off_line"))
    else:
        resultat["moyenne_des_jeux_du_pilote"]=calculer(jeux)
    return resultat


class TraceEpisode14:
    def __init__(self, flux, replay=None):
        self.flux=flux
        self.suivante=0.
        self.dernier_hud=None
        self.image_prec=None
        self.replay=replay or {}
        self.indice=0

    def __call__(self, obs, action, retour, score, stats):
        t=obs.elapsed_s
        if not obs.image:
            return
        if self.replay and self.indice<len(self.replay["temps"]) and t>=self.replay["temps"][self.indice]:
            cible=self.replay["dossier"]/f"{self.indice:02d}.jpg"
            cible.write_bytes(obs.image)
            self.replay["captures"].append({"image":str(cible),"t_s":t,"controls":obs.info.get("controls"),
                 "description":obs.info.get("description"),"width":obs.info.get("width"),"height":obs.info.get("height")})
            self.indice+=1
        transition=tuple(score.get("transitions",())[-1]) if isinstance(score,dict) and score.get("transitions") else None
        signal=transition is not None and transition!=self.dernier_hud
        self.dernier_hud=transition
        if t<self.suivante and action.tool=="skip" and not signal:
            return
        suivie=action.meta.get("phase14_trace",{})
        captures=stats.get("see",())
        derniere=captures[-1] if captures else {}
        with Image.open(io.BytesIO(obs.image)) as frame:
            pixels=np.asarray(frame.convert("L").resize((96,64),Image.Resampling.BILINEAR),dtype=np.int16)
        delta=None if self.image_prec is None else float(np.mean(np.abs(pixels-self.image_prec)>18))
        self.image_prec=pixels
        self.suivante=t+.6
        lat=stats.get("acteur_ms",())
        ligne={"t_s":t,"frame":vignette14(obs.image),"plan":suivie.get("plan",derniere.get("plan")),
               "see":suivie.get("see",derniere.get("see")),"action":{"tool":action.tool,"params":action.params,"sdk":retour.get("ok"),
               "held":obs.held,"received_frame":retour.get("received_frame"),"run_frame":retour.get("run_frame")},
               "delta_pixels":delta,"acteur_ms":suivie.get("acteur_ms",lat[-1] if lat else None),
               "score":score.get("raw_bounds") if isinstance(score,dict) else score,"evenement":transition if signal else None}
        self.flux.write(json.dumps(ligne,ensure_ascii=False)+"\n")


def banc14(codes, sortie, *, jeux=tuple(sorted(JEUX_SCORE13)), graines=GRAINES13, bras=("13c","11c"),
           prefixe="phase14-banc", traces=(), captures=(), instrumentation=""):
    installer_lecteurs13(REPO,lire_etages=True)
    sortie=Path(sortie)
    sortie.mkdir(parents=True,exist_ok=True)
    sources=sortie/(prefixe+"-agents")
    sources.mkdir(exist_ok=True)
    if set(codes)!=set(bras):
        raise ValueError("Les bras doivent correspondre aux sources.")
    for b in bras:
        (sources/f"{b}.py").write_text(codes[b]+INSTRUMENTATION13+INSTRUMENTATION14+instrumentation,encoding="utf8")
    r={"jeux":jeux,"graines":graines,"durees_s":{j:DUREES14[j] for j in jeux},"bras":bras,"episodes":[]}
    fichier=sortie/(prefixe+".json")
    for i,graine in enumerate(graines):
        for j,jeu in enumerate(jeux):
            rotation=(i+j)%len(bras)
            for b in bras[rotation:]+bras[:rotation]:
                stem=f"{prefixe}-{b}-{jeu}-{graine}"
                triplet=(b,jeu,graine)
                print(f"Benchmark {jeu} / {b} / {graine}",flush=True)
                trace=sortie/(stem+".jsonl")
                replay={}
                if triplet in captures:
                    dossier=sortie/(stem+"-replay")
                    dossier.mkdir(exist_ok=True)
                    replay={"dossier":dossier,"temps":tuple(range(8,81,8)),"captures":[]}
                params={"secondes":DUREES14[jeu]}
                try:
                    if triplet in traces or replay:
                        with trace.open("w",encoding="utf8") as f:
                            episode=score_ep13(jeu,graine,sources/f"{b}.py",sortie/(stem+".log"),
                                               observateur=TraceEpisode14(f,replay),**params)
                        with trace.open(encoding="utf8") as f:
                            tracer_html((json.loads(l) for l in f),sortie/(stem+".html"),titre=stem)
                        if replay:
                            (replay["dossier"]/"index.json").write_text(json.dumps(replay["captures"],ensure_ascii=False,indent=2),encoding="utf8")
                    else:
                        episode=score_ep13(jeu,graine,sources/f"{b}.py",sortie/(stem+".log"),**params)
                except Exception as e:
                    episode={"jeu":jeu,"graine":graine,"erreur":f"{type(e).__name__}: {e}"}
                episode["bras"]=b
                episode["latences"]={k:percentiles13(v) for k,v in episode.get("stats",{}).items() if k.endswith("_ms")}
                r["episodes"].append(episode)
                print(json.dumps({k:v for k,v in episode.items() if k!="stats"},ensure_ascii=False),flush=True)
                fichier.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf8")
    r["comparaison"]=comparer14(r["episodes"],jeux=jeux,graines=graines,bras=bras)
    fichier.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf8")
    return r

INSTRUMENTATION14 = '''
class Agent(Agent):
    def step(self, obs, tools):
        a = super().step(obs, tools)
        meta=dict(a.meta)
        stats=meta.get("banc_phase13")
        if stats is not None:
            if hasattr(self,"sse14"):
                flux=list(self.sse14)
                stats["sse14"]=flux
                for nom in ("premier_token_ms","plan_ms","complet_ms"):
                    stats["sse_"+nom]=[x[nom] for x in flux if x.get(nom) is not None]
            if hasattr(self,"trail_ms14"):
                stats["trail_cpu_ms"]=list(self.trail_ms14)
        historique=getattr(self,"actions_vlm12",())
        if a.tool!="skip" and historique:
            dernier=(list(self.sse14)[-1] if hasattr(self,"sse14") and self.sse14 else None)
            meta["phase14_trace"]={"plan":historique[-1],
                "see":dernier.get("see") if dernier else self.see_exemples[-1].get("see") if self.see_exemples else None,
                "acteur_ms":self.latences_inference_ms[-1] if self.latences_inference_ms else None}
        return Action(a.tool,a.params,meta)
'''
