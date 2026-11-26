"""Validation privée Phase 11 sur les seuls jeux publiés par le SDK."""
import json
import threading
import subprocess
import time
from collections import Counter
from pathlib import Path
import numpy as np

from outils.sglang_phase11 import DELAI_PHASE11


def q11(liste):
    return dict(zip(("p50","p95","p99"),map(float,np.quantile(liste,(.5,.95,.99))))) if liste else {}


def vram11():
    sortie=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                                   text=True,timeout=5)
    return int(sortie.splitlines()[0])/1024.


def pratiquer11(spec, secondes=34, *, agent_classe=None):
    from gga.game import Game
    jeu=Game(spec.id)
    agent=(agent_classe or AgentPhase11)()
    observations=actives=refus=0
    pointeur=None
    t0=time.perf_counter()
    try:
        jeu.initialize({"minutes":secondes/60,"wall_s":secondes+90})
        outils=jeu.tools()
        while not jeu.is_terminal():
            o=jeu.get_observation()
            if jeu.is_terminal() or o.info.get("remaining_s")==0:
                break
            held=o.held or {}
            curseur=_curseur11(held.get("pointer"))
            actif=bool(held.get("keys") or held.get("buttons") or
                       (curseur is not None and pointeur is not None and curseur!=pointeur))
            observations+=1
            actives+=actif
            pointeur=curseur
            a=agent.step(o,outils)
            accus=jeu.handle_tool(a.tool,a.params)
            refus+=(accus.get("ok") is False or accus.get("accepted") is False)
        score=jeu.get_score()
    finally:
        jeu.stop()
        agent.fermer11()
    stats = agent.statistiques
    episode = {
        "jeu":spec.id, "budget_s":secondes,"duree_murale_s":time.perf_counter()-t0,
        "score_sdk":score,"observations":observations,"entrees_actives":actives,
        "taux_actif":actives/max(1,observations),"refus_sdk":refus,
        "taux_macros_valides":stats["macros_strictes"]/max(1,stats["reponses"]),
        "compteurs":dict(agent.statistiques),"exemples_rejetes":list(agent.reponses_invalides),
        "exemples_valides":list(agent.reponses_valides),
        "erreurs_acteur":list(agent.erreurs_vlm), "acteur_ms":list(agent.latences_inference_ms),
        "coach_ms":list(agent.latences_coach_ms),"step_ms":list(agent.latences_step_ms),
        "age_application_ms":list(agent.ages_application_ms)
    }
    if agent_classe is not None:
        episode.update(see_exemples=list(agent.see_exemples),
                       age_application_sdk_ms=list(agent.ages_application_sdk_ms),
                       acteur_cache_tokens=list(agent.cache_acteur),
                       changements_visuels=list(agent.mouvements),
                       horizons_ms=list(agent.horizons_ms))
    return episode


def seuil_envoi11(rapport, publies, *, macros_min=.90, actif_min=.65):
    episodes = rapport["episodes"]
    return (
        not rapport["diagnostic_sans_graph"]
        and rapport.get("mode") == "mtp"
        and rapport.get("http_health") == 200
        and rapport["demarrage_notebook_gpu_s"] < DELAI_PHASE11
        and len(episodes) == len(publies) == 4
        and {e["jeu"] for e in episodes} == publies
        and all(e.get("refus_sdk") == 0 and e.get("compteurs", {}).get("refus", 0) == 0
                and e.get("taux_macros_valides", 0.) >= macros_min and e.get("taux_actif", 0.) > actif_min
                for e in episodes)
    )


def banc11(agent_classe=None):
    from gga.spec import load_games
    phase12 = agent_classe is not None
    dest=Path("/kaggle/working/phase12-gpu.json" if phase12 else "/kaggle/working/phase11-gpu.json")
    r={"mode":serveur11.mode_actif,"diagnostic_sans_graph":serveur11.diagnostic_immediat,
       "http_health":200,
       "demarrage_sglang_s":serveur11.demarrage_s,
       "demarrage_notebook_gpu_s":time.perf_counter()-debut_demarrage,"episodes":[]}
    sorties_vram=[vram11()]
    arret=threading.Event()
    def echantillon():
        while not arret.wait(.5):
            try:
                sorties_vram.append(vram11())
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
    fil=threading.Thread(target=echantillon,daemon=True)
    fil.start()
    publies={spec.id:spec for spec in load_games().values() if spec.published}
    try:
        for spec in publies.values():
            try:
                ep=pratiquer11(spec,agent_classe=agent_classe)
            except Exception as e:
                ep={"jeu":spec.id,"erreur":f"{type(e).__name__} {e}"[:420]}
            r["episodes"].append(ep)
            dest.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
            print(json.dumps({k:v for k,v in ep.items()
                              if not k.endswith("_ms") and k not in {"acteur_cache_tokens","changements_visuels"}},
                             ensure_ascii=False),flush=True)
    finally:
        arret.set()
        fil.join(timeout=6)
    totaux=Counter()
    for e in r["episodes"]:
        totaux.update(e.get("compteurs",{}))
    valides=totaux["macros_strictes"]/max(1,totaux["reponses"])
    mesures = ("acteur_ms","coach_ms","step_ms","age_application_ms")
    if phase12:
        mesures += ("age_application_sdk_ms","acteur_cache_tokens")
    r.update(totaux=dict(totaux),pic_vram_gio=max(sorties_vram),taux_macros_valides=valides,
             taux_macros_compilation=totaux["macros_compilees"]/max(1,totaux["reponses"]),
             seuil_envoi_gpu=seuil_envoi11(r,set(publies),macros_min=.95 if phase12 else .90,
                                         actif_min=.70 if phase12 else .65),
             mesures={nom:q11([v for e in r["episodes"] for v in e.get(nom,[])])
                      for nom in mesures})
    if phase12:
        for e in r["episodes"]:
            e["mesures"] = {k:q11(e.get(k,[])) for k in ("acteur_ms","coach_ms","age_application_ms",
                            "age_application_sdk_ms","acteur_cache_tokens","changements_visuels","horizons_ms")}
        r["tokens_cache_moyens"] = totaux["acteur_tokens_cache"]/max(1,totaux["reponses"])
        r["part_prefixe_cache"] = totaux["acteur_tokens_cache"]/max(1,totaux["acteur_tokens_prompt"])
    dest.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="episodes"},ensure_ascii=False),flush=True)


if "serveur11" in globals():
    banc11(globals().get("AgentPhase12"))
