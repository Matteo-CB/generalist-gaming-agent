"""Frozen Phase 14B promotion criteria for the complete paired scored bench."""
from __future__ import annotations

from statistics import median


def seuils14b(r):
    episodes=[e for e in r["episodes"] if e["bras"]=="14b"]
    mesures=[e.get("stats",{}) for e in episodes]
    def samples(nom):
        return [n for m in mesures for n in m.get(nom,())]
    acteur=samples("acteur_ms")
    age=samples("age_application_sdk_ms")
    format_flux=[x for m in mesures for x in m.get("sse14",())]
    strict_flux=sum(bool(x.get("strict_complet")) for x in format_flux)/max(1,len(format_flux))
    compteurs=[m.get("compteurs",{}) for m in mesures]
    nb_reponses=sum(m.get("reponses",0) for m in compteurs)
    strict_macro=sum(m.get("macros_strictes",0) for m in compteurs)/max(1,nb_reponses)
    strictes=min(strict_flux,strict_macro)
    refus=sum(e.get("refus_sdk",0) for e in episodes)
    p50=median(acteur) if acteur else None
    age50=median(age) if age else None
    comparatif=r["comparaison"]
    tech={
        "grille_complete":comparatif.get("complet",False) and len(episodes)==8,
        "boot":r["demarrage_notebook_s"]<560,"ram":r["ram_apres_gio"]<110,
        "mtp":r["mode"]=="mtp","refus":all(e.get("refus_sdk")==0 for e in r["episodes"])
            and not any(m.get("refus",0) for m in compteurs),
        "macros":strictes>=.98,"acteurs":p50 is not None and p50<=280.,
        "sdk":age50 is not None and age50<=450.}
    choix={"moyenne_4_jeux":(.355,("11c","13c")),
            "moyenne_3_jeux_hors_offline":(.140,("11c",))}
    competitif={}
    for mesure,(seuil,refs) in choix.items():
        bornes=comparatif.get(mesure,{}).get("bornes",{})
        competitif[mesure]=bool(bornes and bornes["14b"][0]>max(seuil,*(bornes[x][0] for x in refs)))
    for jeu,seuil in (("off_line",.95),("asteroid_capitalist",.14),("cavebots",.30)):
        bornes=comparatif.get("par_jeu",{}).get(jeu,{}).get("bornes",{})
        competitif[jeu]=bool(bornes and bornes["14b"][0]>=seuil)
    return {"techniques":tech,"competitifs":competitif,"taux_macros_strictes":strictes,
        "strictes_flux":strict_flux,"strictes_compilees":strict_macro,"reponses":nb_reponses,
        "refus_sdk":refus,"acteur_p50_ms":p50,"age_sdk_p50_ms":age50,
        "seuil_envoi":all(tech.values()) and all(competitif.values())}
