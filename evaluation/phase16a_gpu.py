"""Offline RTX PRO 6000 replay, paired benchmark and qualification for 16A."""
from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from gga.protocol import tools

from agent.phase16a import Architecte16, capacites16a, synthese16
from agent.vision16 import direction16
from evaluation.phase14_banc import banc14
from evaluation.phase15a_gpu import runtime15, servir15
from evaluation.phase15b_gpu import chronologie15b, parallele15b, ram15b
from outils.phase14_gpu import inkling14


MTP16 = (("mtp3",3,[1,2,4]),("mtp1",1,[1,2]))


@contextmanager
def acteur16(racine, sortie):
    with tempfile.TemporaryDirectory(prefix="phase16a-vllm-") as temp:
        start=time.monotonic()
        python,env=runtime15(Path(temp),racine,sortie)
        install=time.monotonic()-start
        hinted=[]
        # mmap and load the target and drafter in server order. Do not duplicate the FUSE read.
        if hasattr(os,"POSIX_FADV_SEQUENTIAL"):
            checkpoint=next(racine.rglob("Qwen3.8-27B-NVFP4/model.safetensors"))
            for path in (checkpoint,checkpoint.with_name("model_mtp.safetensors")):
                try:
                    with path.open("rb",buffering=0) as file:
                        os.posix_fadvise(file.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
                    hinted.append(path.name)
                except OSError:
                    pass
        with servir15(python,env,racine,sortie,parallele=True,configurations=MTP16) as engine:
            engine.update(installation_s=install,sequential_hints=hinted)
            yield engine


def replays16(root, *, architect=None, synthesis=None, decode=None):
    architect=architect or Architecte16
    synthesis=synthesis or synthese16
    stems={"asteroid_capitalist":"phase14-pilote-13c-asteroid_capitalist-18997",
           "blarglike":"phase14-trace-13c-blarglike-18997"}
    evidence={}
    for game,stem in stems.items():
        folder=next(root.rglob(stem+"-replay"))
        index=json.loads((folder/"index.json").read_bytes())
        first=index[0]
        viewport=first["width"],first["height"]
        controls=first["controls"] or ""
        brief=first["description"] or ""
        cap,ops=capacites16a(controls,brief,tools(*viewport))
        images=[(folder/Path(x["image"]).name).read_bytes() for x in index]
        fit=(2,5,8)
        held=[x["t_s"] for i,x in enumerate(index) if i not in fit]
        chronology,pairs=chronologie15b(folder.with_name(stem+".jsonl"),held,direction16,decode=decode)
        pilot,trials,ms=synthesis(
            architect(),tuple(images[i] for i in fit),tuple(x for i,x in enumerate(images) if i not in fit),
            chronology,pairs,cap,ops,viewport,brief+"\n"+controls)
        evidence[game]={"essais":trials,"temps_total_ms":ms,"paires":len(pairs),
                        "premier_essai":bool(trials and trials[0].get("valide")),
                        "paires_commandes":sum(d is not None for _,d,_ in pairs),
                        "programme_accepte":pilot is not None}
        print(json.dumps({"jeu":game,"premier_essai":evidence[game]["premier_essai"],
              "essais":[{k:x.get(k) for k in ("valide","ancrages","trajets_bfs","pointeur","diagnostic")} for x in trials]}),flush=True)
    return evidence


def gates16(report, *, phase="16a", actor_limit=190, outside=.175, asteroid=.160, offline=.60, coach_zero=False):
    r=report["live"]
    comp=r["comparaison"]
    eps=[e for e in r["episodes"] if e["bras"]==phase]
    nb=0
    strict=0
    flux=[]
    lat={}
    for game in {e["jeu"] for e in eps}:
        group=[e.get("stats",{}) for e in eps if e["jeu"]==game]
        def p50(key):
            values=[x for run in group for x in run.get(key,())]
            return median(values) if values else None
        lat[game]={"acteur_ms":p50("acteur_ms"),"age_vlm_ms":p50("age_application_sdk_ms"),
                   "age_auto_ms":p50("age_autopilot_sdk_ms"),"cpu_auto_ms":p50("autopilot_cpu_ms")}
    for e in eps:
        stats=e.get("stats",{})
        nb+=stats.get("compteurs",{}).get("reponses",0)
        strict+=stats.get("compteurs",{}).get("macros_strictes",0)
        flux.extend(stats.get("sse14",()))
    frac=min(strict/max(1,nb),sum(bool(f.get("strict_complet")) for f in flux)/max(1,len(flux)))
    acteur=lat.get("asteroid_capitalist",{}).get("acteur_ms")
    complet=bool(comp.get("complet") and len(eps)==8)
    tech={"complet":complet,"boot":report["boot_dual_s"]<240,
          "ram":report["ram_apres_gio"] is not None and report["ram_apres_gio"]<100,
          "vram":report["acteur"]["pic_vram_mio"]/1024<85,
          "sdk":all(e.get("refus_sdk")==0 for e in r["episodes"]),"macros":frac>=.98,
          "acteur_asteroid":acteur is not None and acteur<=actor_limit}
    coach_errors=sum(e.get("stats",{}).get("compteurs",{}).get("coach_erreurs",0) for e in eps)
    if coach_zero:
        tech["coach"]=coach_errors==0
    floor=max((e.get("score_local",{}).get("floor_max") or 0 for e in eps if e["jeu"]=="blarglike"),default=0)
    checks={}
    if complet:
        def lo(j):
            return comp["par_jeu"][j]["bornes"][phase][0]
        checks={
            "moyenne_hors_off_line":comp["moyenne_3_jeux_hors_offline"]["bornes"][phase][0]>=outside,
            "blarglike_ou_asteroid":floor>=2 or lo("asteroid_capitalist")>=asteroid,
            "cavebots":lo("cavebots")>=.34,"off_line":lo("off_line")>=offline,
        }
    return {"technique":tech,"competitif":checks,"strictes":frac,"latences":lat,"etage_max":floor,
            "nombre_reponses":nb,"coach_erreurs":coach_errors,"seuil_envoi":complet and all(tech.values()) and all(checks.values()),
            "reference_11c":{"moyenne_4_jeux":.3644,"moyenne_3_hors_off_line":.1526},
            "reference_14b_27b_15b":{"moyenne_4_jeux":.2728,"moyenne_3_hors_off_line":.1645}}


INSTRUMENTATION16='''
class Agent(Agent):
    def step(self, obs, tools):
        a=super().step(obs,tools)
        stat=a.meta.get("banc_phase13")
        if stat is not None and hasattr(self,"age_auto16"):
            stat.update(age_autopilot_sdk_ms=list(self.age_auto16),autopilot_cpu_ms=list(self.latences15),
                        autopilot_macros=sum(1 for _ in self.age_auto16),architecte16=self.resultats15,
                        reveils16=list(self.raison15),vies16=self.evo16.deaths,
                        syntheses16=self.synth_count16)
        return a
'''


def campagne16(revision, hashes, codes, pins, sortie, nature, origine, *, phase="16a", moteur=None,
               replay=None, gates=None, instrumentation=None):
    sortie=Path(sortie)
    racine=Path("/kaggle/input")
    etat={"revision":revision,"hashes":hashes,"nature":nature}
    fichier=sortie/f"phase{phase}-rapport-final.json"
    moteur=moteur or acteur16
    replay=replay or replays16
    gates=gates or gates16
    def ecrire():
        fichier.write_text(json.dumps(etat,ensure_ascii=False,indent=2),encoding="utf8")
    ecrire()
    try:
        if nature=="replay":
            with inkling14(pins,sortie,raisonner=384) as (_,ink):
                etat["architecte"]=ink
                etat["replay"]=replay(racine)
            return etat
        with parallele15b(inkling14(pins,sortie,raisonner=384),moteur(racine,sortie)) as ((_,ink),acteur):
            etat.update(architecte=ink,acteur=acteur,boot_dual_s=time.monotonic()-origine,
                        ram_apres_gio=ram15b())
            print(json.dumps({"boot_dual_s":etat["boot_dual_s"],"mtp_tokens":acteur["mtp_tokens"],
                              "ram_apres_gio":etat["ram_apres_gio"],"vram":acteur["vram"]}),flush=True)
            ecrire()
            if nature=="qualification":
                from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
                (sortie/"agent.py").write_text(codes[phase],encoding="utf8")
                server=GGAInferenceServer()
                etat["serveur_pret_s"]=time.monotonic()-origine
                server.run()
                etat["parquet"]=(sortie/"submission.parquet").is_file()
            else:
                traces=tuple((arm,game,seed) for arm in ("14b-27b",phase) for seed in (18997,61073)
                             for game in ("asteroid_capitalist","blarglike","cavebots","off_line")
                             if seed==18997 or game=="off_line")
                etat["live"]=banc14(codes,sortie,bras=("14b-27b",phase),prefixe=f"phase{phase}-live",
                                     traces=traces,instrumentation=instrumentation or INSTRUMENTATION16)
                etat["seuils"]=gates(etat)
                print(json.dumps(etat["seuils"],ensure_ascii=False),flush=True)
    except Exception as exc:
        etat["erreur"]=f"{type(exc).__name__}: {exc}"
        print(etat["erreur"],flush=True)
        raise
    finally:
        ecrire()
    return etat
