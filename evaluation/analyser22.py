"""Summarize an HF Phase 22 duel and keep observed failure evidence traceable."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from agent.memoire22 import commande_test22
from agent.phase21 import lire21
from agent.phase22 import extraire_commande22, lire_reflexion22
from evaluation.banc_elargi22 import JEUX_CORE22, bilan22
from evaluation.banc_elargi20 import brut20, normalise20

BRAS = ("22-top","22-plus")
STRICT = re.compile(r"THINK:[ \t]+\S[^\r\n]*\r?\nCMD:[ \t]+\S[^\r\n]*",re.I)


def jsonl(path):
    if path.exists():
        with path.open(encoding="utf-8") as file:
            yield from map(json.loads,file)


def lignes(prompt):
    for message in prompt:
        for part in message["content"]:
            if part["type"]=="text":
                yield from part["text"].splitlines()


def actions(requete):
    brut = (requete.get("reply") or "").strip()
    if requete["calm"]:
        return lire21(lire_reflexion22(brut,requete.get("finish_reason")=="length"))
    return lire21(extraire_commande22(brut,requete.get("finish_reason")=="length"))


def mesure_appel(call):
    lignes_prompt = tuple(lignes(call["messages"]))
    ops = actions(call) if call["role"]=="actor" and call.get("reply") else []
    rendu = call.get("reply") or ""
    essais = [l.partition("=>")[0][6:].strip() for l in lignes_prompt if l.startswith("TEST: ") and "=>" in l]
    preuves = [v.strip() for l in lignes_prompt if l.startswith("PROVEN: ") for v in l[8:].split("|")]
    visee = any(l.startswith("Last pointer target") for l in lignes_prompt)
    n_vues = sum(p["type"]=="image" for m in call["messages"] for p in m["content"])
    strict = (bool(STRICT.fullmatch(rendu.strip())) and 2 <= len(ops) <= 5
              and call.get("finish_reason")!="length")
    commande = extraire_commande22(rendu,call.get("finish_reason")=="length",reflexion=call["calm"])
    signature = commande_test22(commande) if ops else ()
    return {"ops":bool(ops),"strict":strict,"vues":n_vues,
            "test_present":bool(essais),"test_suivi":bool(signature) and any(
                commande_test22(e)==signature for e in essais),
            "proven_present":bool(preuves),"proven_rejoue":bool(signature) and any(
                commande_test22(e)==signature for e in preuves),
            "visee_presente":visee,"pointeur_rejoue":visee and any(o.xy is not None for o in ops),
            "mention_menu":any("menu" in l.lower() for l in lignes_prompt
                               if l.startswith("STATE:"))}


def taux(n, d):
    return n/d if d else None


def metriques(episodes, appels, ticks):
    acteurs = [(a,mesure_appel(a)) for a in appels if a["role"]=="actor"]
    calmes = [(a,m) for a,m in acteurs if a["calm"]]
    succes = [(a,m) for a,m in acteurs if a.get("http_status")==200]
    double = [a for a,m in succes if m["vues"]==2]
    ages = [a["view_dt_s"] for a in double if a.get("view_dt_s") is not None]
    delays = [a["latency_ms"] for a,_ in succes]
    def p95(values):
        return quantiles(values,n=20,method="inclusive")[-1] if len(values)>1 else next(iter(values),None)

    coach = [a for a in appels if a["role"]=="coach" and a.get("http_status")==200]
    times_coach = [a["latency_ms"] for a in coach]
    vide = sum(not (a.get("reply") or "").strip() for a,_ in succes)
    usage = [a.get("usage") or {} for a in [*(a for a,_ in succes),*coach]]
    prompt_total = sum(u.get("prompt_tokens") or 0 for u in usage)
    cached = sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("cached_tokens") or 0
                 for u in usage)
    exps = Counter()
    morts = Counter()
    for episode in episodes:
        stats = episode.get("stats") or {}
        morts.update(stats.get("reprises",{}))
        for resultat,_ in stats.get("experiences",{}).values():
            exps[resultat] += 1
    exps["CONFIRMED"] += exps.pop("SCORE_IMPROVED",0)
    return {
        "acteur_appels":len(acteurs),"acteur_reponses":len(succes),
        "acteur_ms_p50":median(delays) if delays else None,"acteur_ms_p95":p95(delays),
        "reponse_vide":vide,"taux_reponse_vide":taux(vide,len(succes)),
        "died_rejetes22":sum((e.get("stats") or {}).get("died_rejetes22",0) for e in episodes),
        "degel_boucle22":sum((e.get("stats") or {}).get("degel_boucle22",0) for e in episodes),
        "coach_appels":sum(a["role"]=="coach" for a in appels),
        "coach_ms_p50":median(times_coach) if times_coach else None,"coach_ms_p95":p95(times_coach),
        "prefix_cache":{"input":prompt_total,"cached":cached,"fraction":taux(cached,prompt_total),
                        "input_uncached":prompt_total-cached,"request_usage":sum(bool(u) for u in usage)},
        "http":dict(Counter(str(a.get("http_status","transport")) for a in appels)),
        "commandes_valides":taux(sum(m["ops"] for _,m in succes),len(succes)),
        "sdk_refus":sum(bool(t["refused"]) for t in ticks),
        "deux_vues":taux(len(double),len(succes)),"deux_vues_n":len(double),
        "deux_vues_dt_s_p50":median(ages) if ages else None,"deux_vues_dt_n":len(ages),
        "calmes":len(calmes),"think_cmd_strict":taux(sum(m["strict"] for _,m in calmes),len(calmes)),
        "redemarrages":dict(morts),"experiences":dict(exps),
        **{nom: {"occasions":sum(m[champ] for _,m in succes),"suivies":sum(m[suite] for _,m in succes),
                 "taux":taux(sum(m[suite] for _,m in succes),sum(m[champ] for _,m in succes))}
           for nom,champ,suite in (("TEST","test_present","test_suivi"),
                                  ("PROVEN","proven_present","proven_rejoue"),
                                  ("visee","visee_presente","pointeur_rejoue"))},
    }


def autopsie(episodes, appels, ticks, bras=BRAS):
    """Rank observed symptoms by paired score deficit where available.

    The associated deficit is not an estimate of causal points lost by the symptom.
    """
    pairs = {(e["bras"],e["jeu"],e["graine"]):e for e in episodes if e["complet"]}
    scope = {e["id"]:e for e in episodes}
    ev = defaultdict(list)
    by_ep = defaultdict(list)
    for t in ticks:
        by_ep[t["episode"]].append(t)
    for a in appels:
        if a["role"]!="actor" or a["episode"] not in scope:
            continue
        episode = scope[a["episode"]]
        m = mesure_appel(a)
        voisins = [pairs.get((nom,episode["jeu"],episode["graine"])) for nom in bras if nom != episode["bras"]]
        meilleurs = [normalise20(e) for e in voisins if e is not None]
        deficit = max(0,max(meilleurs)-normalise20(episode)) if meilleurs and episode["complet"] else None
        lignes_prompt = list(lignes(a["messages"]))
        signaux = []
        if a.get("http_status")!=200:
            signaux.append("refus_ou_panne_API")
        elif a["calm"] and not m["strict"]:
            signaux.append("format_reflexion_incomplet")
        elif not m["ops"]:
            signaux.append("reponse_sans_commande")
        if a.get("finish_reason")=="length":
            signaux.append("troncature")
        if a.get("latency_ms",0)>=1000:
            signaux.append("reponse_reseau_plus_de_1s")
        if m["mention_menu"] and any("screen has not changed" in l.lower() for l in lignes_prompt):
            signaux.append("menu_immobile")
        proches = [t for t in by_ep[a["episode"]] if 0<=t["t"]-a["t"]<=.5]
        for signe in signaux:
            ev[signe].append({"id":a["id"],"episode":a["episode"],"t":a["t"],
                              "deficit_apparie_associe":deficit,"latence_ms":a.get("latency_ms"),
                              "http":a.get("http_status"),"reply":a.get("reply"),
                              "prompt_extrait":"\n".join(lignes_prompt[-14:]),
                              "feedback_proche":proches[:2]})
    resultat = []
    for signe, cases in ev.items():
        deficits = {c["episode"]:c["deficit_apparie_associe"] for c in cases
                    if c["deficit_apparie_associe"] is not None}
        cases.sort(key=lambda c:(c["deficit_apparie_associe"] or 0,c["latence_ms"] or 0),reverse=True)
        resultat.append({"symptome":signe,"observations":len(cases),"episodes":len({c["episode"] for c in cases}),
                         "deficit_apparie_associe":sum(deficits.values()) if deficits else None,
                         "extraits":cases[:3]})
    return sorted(resultat,key=lambda e:(e["deficit_apparie_associe"] or 0,e["observations"]),reverse=True)[:5]


def analyser(dossier):
    path = dossier if dossier.is_file() else dossier/"duel.json"
    if not path.is_file():
        path = dossier/"phase22-compact-rapport.json"
    duel = json.loads(path.read_bytes())
    dossier = path.parent
    live = duel.get("live") or duel
    bras_run = tuple(duel.get("arms") or BRAS)
    episodes = [e for e in live["episodes"] if e.get("bras") in bras_run]
    for e in episodes:
        termine = (e.get("rendu") or {}).get("game_s") or e.get("dernier_t_s",0)
        e["complet"] = (not (e.get("erreur") or e.get("budget_stop") or e.get("exceptions"))
                        and termine>=e["budget_s"]-2)
    scores_observes = [e for e in episodes if e.get("score_local") is not None
                       and not (e.get("erreur") or e.get("budget_stop") or e.get("exceptions"))]
    appels = list(jsonl(dossier/"calls.jsonl"))
    ticks = list(jsonl(dossier/"ticks.jsonl"))
    complets = [e for e in episodes if e["complet"]]
    plan = duel.get("plan") or [(jeu,graine,120) for graine in duel["graines_prevues"] for jeu in JEUX_CORE22]
    jeux = {}
    mesures = {}
    for bras in bras_run:
        joues = [e for e in episodes if e["bras"]==bras]
        ids = {e["id"] for e in joues}
        mesures[bras] = metriques(joues,[a for a in appels if a["episode"] in ids],
                                  [t for t in ticks if t["episode"] in ids])
    for jeu in JEUX_CORE22:
        jeux[jeu] = {}
        for bras in bras_run:
            s = [e for e in episodes if e["jeu"]==jeu and e["bras"]==bras and e.get("score_local") is not None]
            jeux[jeu][bras] = {"n":len(s),"bruts":[brut20(e) for e in s],"normalises":[normalise20(e) for e in s],
                              "dernier_t_s":[e["dernier_t_s"] for e in s],
                              "complets":[e["complet"] for e in s],
                              "lecteur_disponible":[(e["score_local"] or {}).get("raw") is not None for e in s]}
    return {"modèle":duel.get("model"),"fournisseur":duel.get("provider"),"banc":bilan22(complets,plan,bras_run),
            "traces_requetes_disponibles":bool(appels),
            "scores_observes":bilan22(scores_observes,plan,bras_run),
            "par_jeu":jeux,"mesures":mesures,"causalite":"Symptômes observés. Déficits associés non attribuables.",
            "goulots":autopsie(episodes,appels,ticks,bras_run),
            "medianes_normalisees":{bras:median(v) if (v:=[normalise20(e) for e in scores_observes if e["bras"]==bras])
                                   else None for bras in bras_run},
            "total_reported_or_list_usd":duel.get("total_reported_or_list_usd"),
            "conservative_usd":duel.get("conservative_usd"),"budget_stop":duel.get("budget_stop")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dossier",type=Path)
    args = parser.parse_args()
    rapport = analyser(args.dossier)
    sortie = args.dossier.parent if args.dossier.is_file() else args.dossier
    (sortie/"analyse.json").write_text(json.dumps(rapport,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in rapport.items() if k!="goulots"},ensure_ascii=False))


if __name__=="__main__":
    main()
