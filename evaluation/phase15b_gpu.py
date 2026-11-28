"""Phase 15B benchmark and offline replay, kept outside the player."""
from __future__ import annotations

import base64
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import median

from gga.protocol import tools

from agent.autopilot15 import direction_commande15
from agent.phase13b import capacites13b
from agent.phase15a import Architecte15
from agent.phase15b import synthese15b
from evaluation.phase14_banc import banc14
from outils.phase14_gpu import inkling14
from evaluation.phase15a_gpu import runtime15, servir15


@contextmanager
def parallele15b(*contextes):
    """Start both engines independently and close every successfully entered context."""
    with ThreadPoolExecutor(max_workers=len(contextes)) as pool:
        futures=[pool.submit(c.__enter__) for c in contextes]
        try:
            yield tuple(f.result() for f in futures)
        finally:
            for c,f in reversed(tuple(zip(contextes,futures))):
                if not f.cancel() and f.exception() is None:
                    c.__exit__(None,None,None)


@contextmanager
def acteur15b(racine,sortie,*,configurations=None,cache_prefixe=True):
    arret=threading.Event()
    prelecture={"octets":0,"terminee":False}

    def lire():
        debut=time.monotonic()
        try:
            poids=next(racine.rglob("Qwen3.8-27B-NVFP4/model.safetensors"))
            tampon=bytearray(16*2**20)
            for p in (poids,poids.with_name("model_mtp.safetensors")):
                with p.open("rb",buffering=0) as fd:
                    while not arret.is_set():
                        n=fd.readinto(tampon)
                        if not n:
                            break
                        prelecture["octets"]+=n
            prelecture["terminee"]=not arret.is_set()
        except (OSError,StopIteration) as exc:
            prelecture["erreur"]=str(exc)
        finally:
            prelecture["duree_s"]=time.monotonic()-debut

    fil=threading.Thread(target=lire,daemon=True)
    fil.start()
    try:
        with tempfile.TemporaryDirectory(prefix="phase15b-vllm-") as temp:
            debut=time.monotonic()
            venv,env=runtime15(Path(temp),racine,sortie)
            installation=time.monotonic()-debut
            plans=configurations(venv,env) if callable(configurations) else configurations
            with servir15(venv,env,racine,sortie,parallele=True,configurations=plans,cache_prefixe=cache_prefixe) as infos:
                arret.set()
                fil.join(timeout=2)
                infos.update(installation_s=installation,prelecture=prelecture)
                yield infos
    finally:
        arret.set()
        fil.join(timeout=2)


def ram15b():
    try:
        return int(Path("/sys/fs/cgroup/memory.current").read_text())/2**30
    except OSError:
        return None


def chronologie15b(chemin,exclus,direction=None,decode=None):
    direction = direction or direction_commande15
    lignes=[json.loads(ligne) for ligne in chemin.read_text(encoding="utf8").splitlines()]
    images,paires=[],[]
    avant=None
    for item in lignes:
        t=item["t_s"]
        if t>18.:
            break
        if any(abs(t-x)<1e-4 for x in exclus) or not item.get("frame"):
            avant=None
            continue
        i=len(images)
        action=item["action"] or {}
        images.append(base64.b64decode(item["frame"].split(",")[-1]))
        if avant is not None and .15<=t-avant["t_s"]<=.66:
            a=avant["action"]
            etapes=a["params"].get("steps",[])
            cles=[tuple(e.get("keys",[])) for e in etapes if e.get("keys")]
            commandes=cles[0] if cles and len(set(cles))==1 else ()
            if not etapes:
                commandes=tuple(action.get("held",{}).get("keys") or ())
            if decode is not None:
                paires.append((i-1,decode(avant,item),i))
            else:
                d=direction(commandes) if a.get("sdk") else None
                if (commandes and d is not None) or not commandes and not cles:
                    paires.append((i-1,d,i))
        avant=item
    return tuple(images),tuple(paires)


def replays15b(racine):
    r={}
    racines={"asteroid_capitalist":"phase14-pilote-13c-asteroid_capitalist-18997",
             "blarglike":"phase14-trace-13c-blarglike-18997"}
    for jeu,stem in racines.items():
        dossier=next(racine.rglob(stem+"-replay"))
        index=json.loads((dossier/"index.json").read_bytes())
        assert len(index)==10
        premier=index[0]
        w,h=premier["width"],premier["height"]
        cap,ops=capacites13b(premier["controls"] or "",premier["description"] or "",tools(w,h))
        images=[(dossier/Path(x["image"]).name).read_bytes() for x in index]
        fit=(2,5,8)
        exclus=[v["t_s"] for i,v in enumerate(index) if i not in fit]
        continu,paires=chronologie15b(dossier.with_name(stem+".jsonl"),exclus)
        p,c,g,validations,ms=synthese15b(
            Architecte15(),tuple(images[i] for i in fit),tuple(im for i,im in enumerate(images) if i not in fit),
            continu,paires,cap,ops,(w,h),f"{premier['description']}\n{premier['controls']}")
        r[jeu]={"programme":asdict(p) if p else None,"clusters":[asdict(x) for x in c],
                "geometrie":asdict(g) if g else None,"validations":validations,"ms":ms,
                "paires_commandes":sum(d is not None for _,d,_ in paires),"paires_repos":sum(d is None for _,d,_ in paires)}
        print(json.dumps({"jeu":jeu,"programme":r[jeu]["programme"],
                          "paires_commandes":r[jeu]["paires_commandes"],
                          "essais":[{k:x.get(k) for k in ("valide","ancrages","trajets_bfs","diagnostic")} for x in validations]}),flush=True)
    return r


def seuils15b(rapport):
    r=rapport["live"]
    episodes=[e for e in r["episodes"] if e["bras"]=="15b"]
    ref=r["comparaison"]
    stats=[e.get("stats",{}) for e in episodes]
    compteurs=[m.get("compteurs",{}) for m in stats]
    nb=sum(s.get("reponses",0) for s in compteurs)
    flux=[x for m in stats for x in m.get("sse14",())]
    taux=min(sum(s.get("macros_strictes",0) for s in compteurs)/max(1,nb),
             sum(bool(x.get("strict_complet")) for x in flux)/max(1,len(flux)))
    complet=ref.get("complet",False) and len(episodes)==8
    hb=ref.get("moyenne_3_jeux_hors_offline",{}).get("bornes",{}).get("15b",[None])[0]
    all4=ref.get("moyenne_4_jeux",{}).get("bornes",{}).get("15b",[None])[0]
    etage=max((e.get("score_local",{}).get("floor_max") or 0 for e in episodes if e["jeu"]=="blarglike"),default=0)
    vram=rapport["acteur"]["pic_vram_mio"]/1024
    boot=rapport["boot_dual_s"]
    ram=rapport["ram_apres_gio"]
    tech={"complet":complet,"boot":boot<240,"ram":ram is not None and ram<110,"vram":vram<85,
          "refus":all(e.get("refus_sdk")==0 for e in r["episodes"]),"macros":taux>=.98}
    competitif=bool(complet and (hb>=.175 and etage>=2 or all4>.365))
    cibles={"boot_210":boot<210,"boot_banc_220":boot<220,"vram_72":vram<=72}
    lat={}
    for jeu in sorted({e["jeu"] for e in episodes}):
        m=[s for e,s in zip(episodes,stats) if e["jeu"]==jeu]
        def med(nom):
            points=[v for s in m for v in s.get(nom,())]
            return median(points) if points else None
        lat[jeu]={"acteur_ms":med("acteur_ms"),"age_sdk_ms":med("age_application_sdk_ms")}
    return {"technique":tech,"competitif":competitif,"etage":etage,"macros_strictes":taux,
            "latences":lat,"cibles":cibles,"seuil_envoi":all(tech.values()) and competitif,
            "reference_11c":{"moyenne_4_jeux":.3644,"moyenne_3_hors_offline":.1526}}


def campagne15b(revision,hashes,codes,pins,sortie,nature,origine):
    racine=Path("/kaggle/input")
    sortie=Path(sortie)
    etat={"revision":revision,"hashes":hashes,"nature":nature}
    fichier=sortie/"phase15b-rapport-final.json"
    def ecrire():
        fichier.write_text(json.dumps(etat,ensure_ascii=False,indent=2),encoding="utf8")
    ecrire()
    try:
        if nature=="replay":
            with inkling14(pins,sortie,raisonner=384) as (_,ink):
                etat["architecte"]=ink
                etat["replay"]=replays15b(racine)
            return etat
        with parallele15b(inkling14(pins,sortie,raisonner=384),acteur15b(racine,sortie)) as ((_,ink),acteur):
            etat.update(architecte=ink,acteur=acteur,boot_dual_s=time.monotonic()-origine,ram_apres_gio=ram15b())
            print(json.dumps({"boot_dual_s":etat["boot_dual_s"],"ram_apres_gio":etat["ram_apres_gio"],
                             "vram":acteur["vram"],"mode":acteur["mode"]}),flush=True)
            ecrire()
            if nature=="qualification":
                from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
                (sortie/"agent.py").write_text(codes["15b"],encoding="utf8")
                serveur=GGAInferenceServer()
                etat["serveur_pret_s"]=time.monotonic()-origine
                serveur.run()
                etat["parquet"]=(sortie/"submission.parquet").is_file()
            else:
                traces=tuple((b,j,18997) for b in ("14b-27b","15b") for j in
                             ("asteroid_capitalist","blarglike","cavebots","off_line"))
                etat["live"]=banc14(codes,sortie,bras=("14b-27b","15b"),prefixe="phase15b-live",
                                  traces=traces,instrumentation=INSTRUMENTATION15)
                etat["seuils"]=seuils15b(etat)
                print(json.dumps(etat["seuils"]),flush=True)
    except Exception as exc:
        etat["erreur"]=f"{type(exc).__name__}: {exc}"
        print(etat["erreur"],flush=True)
        if nature=="qualification":
            raise
    finally:
        ecrire()
    return etat
