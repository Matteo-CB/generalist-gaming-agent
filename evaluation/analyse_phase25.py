"""Report Phase 25 mechanics, paired results and promotion gates from raw evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, quantiles

from evaluation.analyser22 import jsonl, analyser
from evaluation.banc_elargi22 import comparer22
from evaluation.bench_hf_rtx6000 import write_json

TEMPS_REEL = ("plateforme22", "esquive20", "tir20", "menus20")


def mesures(appels, ticks, episodes):
    roles = {e["bras"] for e in episodes}
    rapport = {}
    for bras in sorted(roles):
        es = [e for e in episodes if e["bras"]==bras]
        ids = {e["id"] for e in es}
        ts = [x for x in ticks if x["episode"] in ids]
        rs = [a for a in appels if a["episode"] in ids]
        stats = Counter()
        for e in es:
            stats.update(e.get("stats",{}).get("statistiques",{}))
        acteurs = [a for a in rs if a.get("phase25_role",a["role"])=="actor"]
        coach = [a for a in rs if a.get("phase25_role",a["role"])=="coach"]
        routes = [a for a in rs if a.get("phase25_role")=="route"]

        def latence(rows):
            ms = [a["latency_ms"] for a in rows if a.get("http_status")==200]
            return {"p50":median(ms) if ms else None,
                    "p95":quantiles(ms,n=20,method="inclusive")[-1] if len(ms)>1 else None}

        def texte(row):
            return "\n".join(p.get("text","") for m in row["messages"] for p in m["content"] if p["type"]=="text")

        def taux(n,d):
            return n/d if d else None

        def cache(row):
            usage=row.get("usage") or {}
            return ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    or usage.get("cached_tokens") or 0)

        a_succes=[a for a in acteurs if a.get("http_status")==200]
        temps_reel=[a for a in a_succes if a["episode"].split("/")[1] in TEMPS_REEL]
        durees=[e["inputs_idle_s"] for e in es if e["jeu"] in TEMPS_REEL and e.get("inputs_idle_s") is not None]
        routes_par_jeu={g:sum(e.get("stats",{}).get("statistiques",{}).get("routes_chargees",0)
                             for e in es if e["jeu"]==g) for g in sorted({e["jeu"] for e in es})}
        retour={"idle_s_par_jeu":{
                    g: median(ds) for g in (*TEMPS_REEL,"atelier22")
                    if (ds:=[e["inputs_idle_s"] for e in es if e["jeu"]==g and e.get("inputs_idle_s") is not None])},
                "idle_s_temps_reel_mediane":median(durees) if durees else None,
                "routes_chargees_par_jeu":routes_par_jeu,
                "deux_vues_sur_jeux_temps_reel":taux(sum(a.get("view_dt_s") is not None for a in temps_reel),len(temps_reel)),
                "commandes_acteur_valides":taux(stats["actor_valides"],stats["actor_valides"]+stats["actor_invalides"]),
                "p50_p95_acteur":latence(acteurs),"p50_p95_coach":latence(coach),"p50_p95_route":latence(routes),
                "deux_vues":taux(sum(a.get("view_dt_s") is not None for a in a_succes),len(a_succes)),
                "cache_acteur":taux(sum(cache(a) for a in a_succes),
                                  sum((a.get("usage") or {}).get("prompt_tokens",0) or 0 for a in a_succes)),
                "substitutions_wait_150":sum("alternative: wait 150" in str(t.get("meta")) for t in ts),
                "assertions_axes_par_jeu":{g:sum(f"/{g}/" in a["episode"] and
                    any(x.startswith("PROVEN_CONTROLS:") and ("[INVERTED]" in x or "[REMAPPED]" in x)
                        for x in texte(a).splitlines()) for a in acteurs) for g in sorted({e["jeu"] for e in es})},
                "sorties_coach_tronquees":sum(a.get("finish_reason")=="length" for a in coach),
                "fuites_think":sum("<think>" in a.get("reply","") for a in rs),
                "refus":sum(e.get("refus_sdk",0) for e in es),
                "exceptions":sum(e.get("exceptions",0) for e in es),
                "local_move":stats["effet_local_move"],"no_effect":stats["effet_no_effect"],
                "hud_only":stats["effet_hud_only"],
                "routes_planifiees":len(routes),"routes_chargees":stats["routes_chargees"],
                "routes_longueur_moyenne":taux(stats["routes_longueur"],stats["routes_chargees"]),
                "routes_pas":stats["routes_pas"],"routes_murs":stats["routes_murs"],
                "comptages":dict(stats)}
        rapport[bras]=retour
    return rapport


def analyser25(dossier, antecedent23=None):
    duel=json.loads((dossier/"duel.json").read_bytes())
    eps=[e for e in duel["episodes"] if not e.get("endurance")]
    appels=list(jsonl(dossier/"calls.jsonl"))
    ticks=list(jsonl(dossier/"ticks.jsonl"))
    local=mesures(appels,ticks,eps)
    if duel["arms"]==["25-full"]:
        m=local["25-full"]
        jeux={e["jeu"]:e for e in eps}
        donjon=jeux.get("donjon20",{}).get("stats",{}).get("statistiques",{})
        atelier=jeux.get("atelier22",{}).get("stats",{}).get("statistiques",{})
        seuils={"complet":len(eps)==3 and all(e["rendu"]["game_s"]==120 for e in eps),
                "plateforme_idle":m["idle_s_par_jeu"].get("plateforme22",120.)<20.,
                "route_donjon":donjon.get("routes_chargees",0)>0 and donjon.get("routes_pas",0)>0,
                "stratege_atelier":atelier.get("plans_stratege",0)>0,
                "actions":not any((m["refus"],m["exceptions"],m["substitutions_wait_150"])),
                "axes_plateforme_atelier":not any(m["assertions_axes_par_jeu"].get(g,0) for g in ("plateforme22","atelier22"))}
        return {"ok":all(seuils.values()),"seuils":seuils,"mesures25":local,"episodes":eps}
    resultat=analyser(dossier)
    resultat["mesures25"]=local
    if "25-final" not in duel["arms"]:
        return resultat
    plan=duel["plan"]
    m=local["25-final"]
    score=resultat["banc"]["agregats"]["25-final"]
    hors=resultat["banc_hors_menus"]["agregats"]["25-final"]
    plan_hors=[p for p in plan if p[0]!="menus20"]
    par_ref={"21-base":eps}
    if antecedent23 is not None:
        historique=json.loads(antecedent23.read_bytes())
        par_ref["23-final"]=eps+[e for e in historique["episodes"] if not e.get("endurance") and e["bras"]=="23-final"]
    apparies={r:comparer22(d,r,"25-final",plan) for r,d in par_ref.items()}
    apparies_hors={r:comparer22(d,r,"25-final",plan_hors) for r,d in par_ref.items()}
    endurance=[e for e in duel["episodes"] if e.get("endurance") and e["bras"]=="25-final"]
    seuils_jeu={"plateforme22":.09,"donjon20":.10,"caisses20":.11,"menus20":.18,
                "tir20":.15,"esquive20":.10,"atelier22":.03,"salles22":.04,"inverse20":.04}
    par_jeu=score["par_jeu"]
    conditions={"plan_complet":len(eps)==72 and len(plan)==36 and score["complet"] and hors["complet"],
                "score_global":(score["M_core"] or 0)>=.10,"score_hors_menus":(hors["M_core"] or 0)>=.09,
                "significatif":len(par_ref)==2 and all(r["ic95"] and r["ic95"][0]>0
                             for r in (*apparies.values(),*apparies_hors.values())),
                "majorite_globale":apparies["21-base"]["gagnees"]>18,
                "majorite_hors_menus":apparies_hors["21-base"]["gagnees"]>16,
                "refus_exceptions":not (m["refus"] or m["exceptions"] or m["substitutions_wait_150"]),
                "latence":(m["p50_p95_acteur"]["p50"] or float("inf"))<=285,
                "cache":(m["cache_acteur"] or 0)>=.35,
                "vues":(m["deux_vues_sur_jeux_temps_reel"] or 0)>.30,
                "idle":m["idle_s_temps_reel_mediane"] is not None and m["idle_s_temps_reel_mediane"]<=18.,
                "axes":not any(n for g,n in m["assertions_axes_par_jeu"].items() if g!="inverse20"),
                "fuites_think":m["fuites_think"]==0,
                "routes":(m["routes_longueur_moyenne"] or 0)>=3 and
                         all(m["routes_chargees_par_jeu"].get(g,0)>0 for g in ("donjon20","caisses20")),
                "genres":all(g in par_jeu and par_jeu[g]["moyenne"] is not None and
                         (par_jeu[g]["moyenne"]>v if g in {"atelier22","salles22","inverse20"} else par_jeu[g]["moyenne"]>=v)
                         for g,v in seuils_jeu.items()),
                "endurance":len(endurance)==4 and all(e["decisions"]>0 and not e["refus_sdk"] and not e["exceptions"]
                             and e["score_progress_30s"].get("4") is not None
                             and e["score_local"]["raw"] is not None
                             and e["score_local"]["raw"]>e["score_progress_30s"]["4"] for e in endurance)}
    resultat["promotion"]={"ok":all(conditions.values()),"conditions":conditions,
                           "apparie":apparies,"apparie_hors_menus":apparies_hors,
                           "reference23": "independent A20 campaign, paired by game and seed" if antecedent23 else None}
    return resultat


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dossier",type=Path)
    p.add_argument("--historique23",type=Path)
    a=p.parse_args()
    rapport=analyser25(a.dossier,a.historique23)
    write_json(a.dossier/"analyse25.json",rapport)
    print(json.dumps(rapport.get("promotion",rapport.get("seuils",rapport.get("banc"))),ensure_ascii=False))
