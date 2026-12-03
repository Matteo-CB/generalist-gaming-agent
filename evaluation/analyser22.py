"""Summarize an HF Phase 22 duel and keep observed failure evidence traceable."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from agent.memoire22 import commande_test22
from agent.phase21 import ecrire21, lire21
from agent.phase22 import extraire_commande22, lire_reflexion22
from agent.phase23 import CHAMPS23, _pointeur23, lire23
from agent.phase24 import champs24, programme24
from evaluation.banc_elargi22 import JEUX_CORE22, bilan22, comparer22
from evaluation.banc_elargi20 import brut20, normalise20

BRAS = ("22-top","22-plus")
STRICT = re.compile(r"THINK:[ \t]+\S[^\r\n]*\r?\nCMD:[ \t]+\S[^\r\n]*",re.I)
STRICT23 = re.compile(r"WHY:[ \t]+(\S[^\r\n]*)\r?\nCMD:[ \t]+\S[^\r\n]*", re.I)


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
    brut = requete.get("reply") or ""
    coupe = requete.get("finish_reason") == "length"
    if requete.get("episode","").startswith("24-"):
        prompt=tuple(lignes(requete["messages"]))
        return programme24(brut,any("Pointer DSL:" in l for l in prompt),
                           any(l.startswith("Use at most three short steps") for l in prompt),coupe)
    if requete.get("episode", "").startswith("23-"):
        prompt = tuple(lignes(requete["messages"]))
        return lire23(brut, avec_souris=not any(l == "Only keyboard input is available." for l in prompt),
                      calme=any("1 to 3 short commands" in l for l in prompt), coupe=coupe)
    # The historical parser treats a line of separators as a token list with a first element.
    # Keep the original agent intact and count that response as invalid in the report.
    try:
        if requete["calm"]:
            return lire21(lire_reflexion22(brut.strip(),coupe))
        return lire21(extraire_commande22(brut.strip(),coupe))
    except IndexError:
        return []


def mesure_appel(call):
    lignes_prompt = tuple(lignes(call["messages"]))
    ops = actions(call) if call["role"]=="actor" and call.get("reply") else []
    rendu = call.get("reply") or ""
    essais = [l.partition("=>")[0][6:].strip() for l in lignes_prompt if l.startswith("TEST: ") and "=>" in l]
    preuves = [v.strip() for l in lignes_prompt if l.startswith("PROVEN: ") for v in l[8:].split("|")]
    visee = any(l.startswith("Last pointer target") for l in lignes_prompt)
    n_vues = sum(p["type"]=="image" for m in call["messages"] for p in m["content"])
    if call.get("episode", "").startswith("23-"):
        rationale = STRICT23.fullmatch(rendu.strip())
        strict = bool(rationale and len(rationale[1].split()) <= 12 and 1 <= len(ops) <= 3)
        commande = ecrire21(ops)
    else:
        strict = bool(STRICT.fullmatch(rendu.strip())) and 2 <= len(ops) <= 5
        commande = ecrire21(ops)
    strict = strict and call.get("finish_reason") != "length"
    signature = commande_test22(commande) if ops else ()
    return {"ops":bool(ops),"strict":strict,"vues":n_vues,
            "hybride":any(o.touches for o in ops) and any(_pointeur23(o) for o in ops),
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
    profonds=[a for a in coach if a.get("thinking")]
    coach_par_episode=defaultdict(list)
    for a in coach:
        if "start_wall_s" in a:
            coach_par_episode[a["episode"]].append(a)
    chevauchement, seules=[],[]
    for a,_ in succes:
        if "start_wall_s" not in a:
            continue
        cible=chevauchement if any(c["start_wall_s"]<a["end_wall_s"] and
                                  a["start_wall_s"]<c["end_wall_s"]
                                  for c in coach_par_episode[a["episode"]]) else seules
        cible.append(a["latency_ms"])
    signes24=Counter()
    for e in episodes:
        signes24.update(e.get("stats",{}).get("phase24",{}))
    temps_morts=[e["inputs_idle_s"] for e in episodes if e.get("inputs_idle_s") is not None]
    vide = sum(not (a.get("reply") or "").strip() for a,_ in succes)
    def cache(appels):
        usage = [a.get("usage") or {} for a in appels]
        prompt_total = sum(u.get("prompt_tokens") or 0 for u in usage)
        cached = sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("cached_tokens") or 0
                     for u in usage)
        return {"input":prompt_total,"cached":cached,"fraction":taux(cached,prompt_total),
                "input_uncached":prompt_total-cached,"request_usage":sum(bool(u) for u in usage)}

    acteurs_ok = [a for a,_ in succes]
    cpu = [t["cpu_ms"] for t in ticks if t.get("cpu_ms") is not None]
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
        "strategie_profonde":{"appels":len(profonds),
                              "avec_champs":sum(bool(champs24(a.get("reply",""))) for a in profonds),
                              "raisonnement_detecte":sum(a.get("reasoning_present",False) for a in profonds),
                              "fuites_think":sum(bool(re.search(r"<\s*/?\s*think\s*>",a.get("reply",""),re.I))
                                                for a in coach),
                              "latences_ms":[a["latency_ms"] for a in profonds]},
        "acteur_chevauchement_coach":{
            nom:{"n":len(series),"p50":median(series) if series else None,"p95":p95(series)}
            for nom,series in (("avec",chevauchement),("sans",seules))},
        "inputs_idle_s_median":median(temps_morts) if temps_morts else None,
        "phase24":dict(signes24),
        "aim_valides":taux(signes24["aim_valides"],signes24["aim_proposes"]),
        "combos_hybrides_appliques":taux(sum(any(s.get("keys") and s.get("buttons") for s in
                                                t.get("params",{}).get("steps",())) for t in ticks),
                                        sum(t.get("tool") not in (None,"skip","wait") for t in ticks)),
        "prefix_cache":cache([*acteurs_ok,*coach]),"cache_acteur":cache(acteurs_ok),"cache_coach":cache(coach),
        "degel_taux":taux(sum((e.get("stats") or {}).get("degel_boucle22",0) for e in episodes),len(acteurs)),
        "combos_hybrides":taux(sum(m["hybride"] for _,m in succes),len(succes)),
        "cpu_ms_p50":median(cpu) if cpu else None,"cpu_ms_p95":p95(cpu),
        "faux_died":sum(sum(c.lower().startswith(("test:", "plan:", "state:", "score:")) for c in
                            (e.get("stats") or {}).get("morts", {})) for e in episodes),
        "http":dict(Counter(str(a.get("http_status","transport")) for a in appels)),
        "commandes_valides":taux(sum(m["ops"] for _,m in succes),len(succes)),
        "sdk_refus":sum(bool(t["refused"]) for t in ticks),
        "exceptions_recuperees":sum(any(v=="erreur" for k,v in (t.get("meta") or {}).items()
                                       if k in ("phase21","phase22")) for t in ticks),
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
        if any(CHAMPS23.match(l.strip()) and not l.upper().startswith(("WHY:", "THINK:"))
               for l in (a.get("reply") or "").splitlines()):
            signaux.append("echo_playbook")
        if any(l.startswith("FAST HYBRID") for l in lignes_prompt) and not m["hybride"]:
            signaux.append("commande_non_hybride_en_action")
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
    campagne = [e for e in live["episodes"] if e.get("bras") in bras_run]
    for e in campagne:
        termine = (e.get("rendu") or {}).get("game_s") or e.get("dernier_t_s",0)
        e["complet"] = (not (e.get("erreur") or e.get("budget_stop") or e.get("exceptions"))
                        and termine>=e["budget_s"]-2)
    episodes = [e for e in campagne if not e.get("endurance")]
    endurance = [e for e in campagne if e.get("endurance")]
    scores_observes = [e for e in episodes if e.get("score_local") is not None
                       and not (e.get("erreur") or e.get("budget_stop") or e.get("exceptions"))]
    appels = list(jsonl(dossier/"calls.jsonl"))
    ticks = list(jsonl(dossier/"ticks.jsonl"))
    complets = [e for e in episodes if e["complet"]]
    plan = duel.get("plan") or [(jeu,graine,120) for graine in duel["graines_prevues"] for jeu in JEUX_CORE22]
    hors_menus = [item for item in plan if item[0] != "menus20"]
    jeux = {}
    mesures = {}
    par_jeu_mesures = {}
    for bras in bras_run:
        joues = [e for e in episodes if e["bras"]==bras]
        ids = {e["id"] for e in joues}
        mesures[bras] = metriques(joues,[a for a in appels if a["episode"] in ids],
                                  [t for t in ticks if t["episode"] in ids])
    for jeu in JEUX_CORE22:
        jeux[jeu] = {}
        par_jeu_mesures[jeu] = {}
        for bras in bras_run:
            s = [e for e in episodes if e["jeu"]==jeu and e["bras"]==bras and e.get("score_local") is not None]
            jeux[jeu][bras] = {"n":len(s),"bruts":[brut20(e) for e in s],"normalises":[normalise20(e) for e in s],
                              "dernier_t_s":[e["dernier_t_s"] for e in s],
                              "complets":[e["complet"] for e in s],
                              "lecteur_disponible":[(e["score_local"] or {}).get("raw") is not None for e in s]}
            ids = {e["id"] for e in s}
            par_jeu_mesures[jeu][bras] = metriques(s,[a for a in appels if a["episode"] in ids],
                                                  [t for t in ticks if t["episode"] in ids])
    for e in endurance:
        e["mesures"] = metriques([e],[a for a in appels if a["episode"] == e["id"]],
                                  [t for t in ticks if t["episode"] == e["id"]])
    return {"modèle":duel.get("model"),"fournisseur":duel.get("provider"),"banc":bilan22(complets,plan,bras_run),
            "banc_hors_menus":bilan22(complets,hors_menus,bras_run) if hors_menus else None,
            "comparaisons_secondaires": [comparer22(complets,ref,candidat,plan)
                                          for i,ref in enumerate(bras_run[1:]) for candidat in bras_run[i+2:]],
            "endurance":endurance,
            "traces_requetes_disponibles":bool(appels),
            "scores_observes":bilan22(scores_observes,plan,bras_run),
            "par_jeu":jeux,"mesures":mesures,"mesures_par_jeu":par_jeu_mesures,
            "causalite":"Symptômes observés. Déficits associés non attribuables.",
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
