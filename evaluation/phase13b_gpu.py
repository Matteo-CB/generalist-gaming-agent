"""Frozen Phase 13B gates on the existing paired benchmark."""
from __future__ import annotations

from statistics import fmean, median


def seuils13b(r, *, bras="13b", cache_min=.50):
    candidat=[e for e in r["episodes"] if e["bras"]==bras]
    stats=[e.get("stats",{}).get("compteurs",{}) for e in candidat]
    caches=sum(s.get("acteur_tokens_cache",0) for s in stats)
    prompt=sum(s.get("acteur_tokens_prompt",0) for s in stats)
    cache=caches/max(1,prompt)
    cache_ok=caches>0 if cache_min is None else cache>=cache_min
    strict=min((s.get("macros_strictes",0)/max(1,s.get("reponses",0)) for s in stats),default=0.)
    latences=[ms for e in candidat for ms in e.get("stats",{}).get("acteur_ms",())]
    p50=median(latences) if latences else None
    technique=(len(candidat)==4*len(r["graines"]) and r["demarrage_notebook_s"]<560
               and r["mode"]=="mtp" and r["http_health"]==200 and r["ram_apres"].get("memory.current",float("inf"))<110
               and cache_ok and strict>=.98 and p50 is not None and p50<=370
               and all(e.get("refus_sdk")==0 and s.get("refus",0)==0 for e,s in zip(candidat,stats)))
    ref=r["comparaison"]
    deblocage=any(e.get("score_local",{}).get("floor_max",0)>=2
                  for e in candidat if e["jeu"]=="blarglike")
    objectifs={}
    for jeu,plancher in (("off_line",.95),("asteroid_capitalist",.14)):
        mesures=[e.get("score_local",{}).get("normalized_bounds",[None])[0]
                 for e in candidat if e["jeu"]==jeu]
        moyenne=fmean(mesures) if len(mesures)==len(r["graines"]) and all(x is not None for x in mesures) else None
        objectifs[jeu]={"moyenne":moyenne,"seuil":plancher,"atteint":moyenne is not None and moyenne>=plancher}
    score=ref.get("moyennes_bornees",{}).get(bras,[None])[0]
    competitif=(ref.get("superieur_aux_deux",False) and score is not None and score>.311
                and deblocage and all(o["atteint"] for o in objectifs.values()))
    return {"technique":technique,"cache_fraction":cache,"minimum_macros_strictes":strict,"acteur_p50_ms":p50,
            "coach_tokens_cache":sum(s.get("coach_tokens_cache",0) for s in stats),
            "competitive":competitif,"score_global_borne_basse":score,"objectifs":objectifs,
            "blarglike_etage_suivant":deblocage,"seuil_envoi":technique and competitif}
