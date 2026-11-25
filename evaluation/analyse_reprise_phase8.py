"""Offline paired analysis of the Phase 8 evaluation repair and isolated pilots."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import fmean, median

from evaluation.promotion_phase8 import Mesure8, bootstrap, iqm


def resume_apparie(groupes):
    """Bootstrap whole paired seed blocks within each game."""
    if not groupes:
        return None
    rng = Random(18013)
    ecarts = [[fmean(b-a for a,b in q) for q in graines.values()] for graines in groupes.values()]
    delta = fmean(fmean(jeu) for jeu in ecarts)
    distribution = sorted(fmean(fmean(rng.choices(jeu,k=len(jeu))) for jeu in ecarts) for _ in range(4000))
    return {"paires":sum(len(v) for jeu in groupes.values() for v in jeu.values()),
            "delta_moyen":delta,"ic95_exploratoire":[distribution[100],distribution[3899]],
            "blocs_par_jeu":{jeu:len(g) for jeu,g in groupes.items()}}


def horaire(o):
    modes, valeur = defaultdict(list), defaultdict(dict)
    for e in o["episodes"]:
        modes[e["mode"]].append(e)
        valeur[e["graine"],e["repetition"]][e["mode"]]=e
    stats = {}
    for mode, episodes in modes.items():
        def p95(cle):
            valeurs = [e["horloge"].get(cle, {}).get("p95") for e in episodes]
            disponibles = [v for v in valeurs if v is not None]
            return median(disponibles) if disponibles else None
        stats[mode] = {
            "episodes":len(episodes), "score_min":min(e["score"] for e in episodes),
            "score_max":max(e["score"] for e in episodes), "score_moyen":fmean(e["score"] for e in episodes),
            "mediane_p95_retard_creneau_ms":p95("retard_arrivee_creneau_ms"),
            "mediane_p95_ecart_duree_appui_ms":p95("ecart_appui_dom_ms"),
            "mediane_p95_capture_vers_dom_ms":p95("capture_vers_dom_ms_estime"),
            "mediane_p95_age_raf_capture_fin_ms":p95("age_raf_capture_fin_ms_estime"),
            "mediane_p95_raf_ms":p95("ecarts_raf_ms"),
            "trames_raf_manquantes_estimees":sum(e["horloge"]["trames_raf_manquantes_estime_60hz"] for e in episodes),
            "appuis_non_observes":sum(e["horloge"]["appuis_sans_paire_dom"] for e in episodes),
            "creneaux_sautes":sum(e["points_sautes"] for e in episodes),
            "appuis_retenus":sum(e["horloge"]["actions_retenues_apres_delai"] for e in episodes),
            "etendues_par_graine": {
                str(g): [min(vals),max(vals)] for g in {e["graine"] for e in episodes}
                if (vals := [e["score"] for e in episodes if e["graine"]==g])
            }
        }
    groupes = defaultdict(list)
    for (g,_), paire in valeur.items():
        if len(paire)==2:
            groupes[g].append((paire["historique"]["score"],paire["discipline"]["score"]))
    return {"modes":stats,"discipline_vs_historique":resume_apparie({o["jeu"]:groupes})}


def resume_agents(bancs):
    brut = defaultdict(lambda: defaultdict(list))
    for b in bancs:
        for e in b.get("episodes", []):
            brut[b["jeu"]][e["politique"]].append(e)
    return {jeu:{mode:{
        "n":len(lot), "scores":[e["score"] for e in lot],
        "progressions":[e["progression"] for e in lot],
        "moyenne_progression":fmean(e["progression"] for e in lot if e["progression"] is not None)
                               if any(e["progression"] is not None for e in lot) else None,
        "refus":sum(e["refus"] for e in lot),
        "actes_neuraux":sum(e["phases"].get("neural_frais",0) for e in lot),
        "conseils":dict(sum((Counter(e.get("conseils",{})) for e in lot),Counter())),
        "substitutions_dom":sum(t.get("conseil")=="applique" and "duree_dom_ms" in t
                                for e in lot for t in e.get("trace", [])),
    } for mode,lot in modes.items()} for jeu,modes in brut.items()}


def appariement_player(bancs):
    mesures = []
    for banc in bancs:
        lot={e["politique"]:e for e in banc.get("episodes", [])}
        if not {"hybride_placebo","hybride_qualifie"} <= lot.keys():
            continue
        b,a = (lot[n] for n in ("hybride_qualifie","hybride_placebo"))
        if a["progression"] is not None and b["progression"] is not None:
            mesures.append(Mesure8(banc["jeu"],banc["jeu"],str(a["graine"]),a["progression"],b["progression"]))
    if not mesures:
        return None
    return {"paires":len(mesures),"delta_moyen":fmean(m.candidat-m.reference for m in mesures),
            "placebo_iqm":iqm([m.reference for m in mesures]),"hybride_iqm":iqm([m.candidat for m in mesures]),
            "ic95_exploratoire":bootstrap(mesures)}


def resume_evitement(bancs):
    groupes = defaultdict(lambda: defaultdict(list))
    couvertures = Counter()
    for banc in bancs:
        lot = {e["politique"]:e for e in banc.get("episodes", [])}
        if not {"champion","voie_libre"} <= lot.keys():
            continue
        ancien, nouveau = (lot[c] for c in ("champion","voie_libre"))
        a,b = ancien["progression"],nouveau["progression"]
        if a is not None and b is not None:
            groupes[banc["jeu"]][ancien["graine"]].append((a,b))
        couvertures[banc["jeu"]] += nouveau["phases"].get("inertie_explicite",0)
    return {"par_jeu":resume_agents(bancs),"activations":dict(couvertures),
            "apparie":{jeu:resume_apparie({jeu:g}) for jeu,g in groupes.items()},
            "incidents":[b for b in bancs if "erreur" in b]}


def historique_player(o):
    mesures = o["mesures"]["cas"]
    donnees = [e for b in mesures for e in b["banc"]["episodes"] if e["politique"]=="modele_acgx"]
    return {"episodes":len(donnees),"conseils_appliques":sum(e["phases"].get("neural_frais",0) for e in donnees),
            "sources":[{"tache":e["tache"],"graine":e["graine"],"score":e["score"],"phases":e["phases"]}
                       for e in donnees]}


def resume_combat(brut):
    groupes=defaultdict(lambda: defaultdict(list))
    for r in brut:
        groupes[r["cas"]][r["mode"]].append(r)
    return {cas:{mode:{"deux_graines_degats":[e["degats"] for e in lot],
                      "degats_moyens":fmean(e["degats"] for e in lot),
                      "victoires":sum(e["victoire"] for e in lot),
                      "refus":sum(e["refus"] for e in lot)} for mode,lot in modes.items()}
            for cas,modes in groupes.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donnees",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    fichiers={}
    def lire(nom):
        chemin=a.donnees/f"phase8c-{nom}.json"
        octets=chemin.read_bytes()
        fichiers[chemin.name]=hashlib.sha256(octets).hexdigest()
        return json.loads(octets)
    joueur=lire("player1")
    pilotes=lire("pilotes")
    dagger=lire("dagger-rgb")
    verdict={
        "statut":"PHASE 8 OUVERTE — NON VALIDÉE",
        "champion":"ee17efc264aadb73717a93617308af862b54ef58",
        "horloge":{n:horaire(lire(f"horloge-{n}")) for n in ("breakout","cubefield")},
        "player1":resume_agents(joueur["bancs"]),
        "player1_apparie":appariement_player(joueur["bancs"]),
        "indisponibilite_player1":[b for b in joueur["bancs"] if "erreur" in b],
        "competences":resume_agents(pilotes["gameworld"]),
        "combat":resume_combat(pilotes["gamedojo"]),
        "dagger_rgb":{"resultats":resume_agents(dagger["jeux"].get("evaluation", [])),
                      "parametres":dagger["parametres"],
                      "etiquettes_par_methode":dagger.get("etiquettes_par_methode"),
                      "nombre_de_bancs":{k:len(v) for k,v in dagger["jeux"].items()}},
        "scores_publics":{"capturés":0,"paires_c08_restantes":8},
        "preuves_sha256":fichiers,
    }
    avant = a.donnees/"phase8-modele-1.json"
    if avant.is_file():
        octets = avant.read_bytes()
        fichiers[avant.name] = hashlib.sha256(octets).hexdigest()
        verdict["player1_audit_historique"] = historique_player(json.loads(octets))
    for nom in ("confirmation-evitement","evitement-champion-exact"):
        if (a.donnees/f"phase8c-{nom}.json").is_file():
            verdict[nom] = resume_evitement(lire(nom)["bancs"])
    for nom in ("commandes","evitement-commandes"):
        if (a.donnees/f"phase8c-{nom}.json").is_file():
            cas = lire(nom)["bancs"]
            refus = Counter(t["touche_proposee"] for b in cas for e in b.get("episodes",[])
                            for t in e.get("trace",[])
                            if t.get("entree_ok") is False and t.get("touche_proposee"))
            verdict[nom] = {"par_jeu":resume_agents(cas),"touches_refusees":dict(refus)}
    for nom in ("audit-ocr","audit-ocr-confirmation","audit-ocr-cave"):
        if (a.donnees/f"phase8c-{nom}.json").is_file():
            hud=lire(nom)
            verdict["scores_publics"][nom]={
                jeu:{"valides":sum(e["valeur_lisible"] is not None for e in hud if e["jeu"]==jeu),
                     "captures":sum(e["jeu"]==jeu for e in hud)}
                for jeu in sorted({e["jeu"] for e in hud})}
            verdict["scores_publics"]["capturés"]+=len(hud)
    if (a.donnees/"phase8c-controle-hud-manuel.json").is_file():
        controle = lire("controle-hud-manuel")
        hebdo = {e["capture"]:e["valeur_lisible"] for e in lire("audit-ocr-confirmation")}
        verdict["scores_publics"]["controle_manuel"] = {
            "cas":len(controle),"accords":sum(hebdo[k]==v for k,v in controle.items()),
            "valeurs_erronees":sum(hebdo[k] is not None and hebdo[k]!=v for k,v in controle.items()),
            "abstentions_sur_valeur":sum(v is not None and hebdo[k] is None for k,v in controle.items()),
        }
    if (a.donnees/"phase8c-audit-ocr-cave.json").is_file():
        cave = lire("audit-ocr-cave")
        verdict["scores_publics"]["cavebots_ecran_final"] = {
            "durees_lisibles":sorted({e["valeur_lisible"] for e in cave if e["valeur_lisible"] is not None}),
            "parties_independantes":1,"population_testee":"défaite",
        }
    a.sortie.write_text(json.dumps(verdict,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
