"""Report Phase 26B solvers, paired results and promotion gates from the raw evidence of a campaign.

Everything is recomputed from duel.json, calls.jsonl and ticks.jsonl. A candidate is compared with the arms
of its own job; the comparison with 26a-final over four seeds pairs it, game by game and seed by seed, with
the episodes that arm played in the Phase 26A confirmation job (same engine, same seeds, another session):
that pairing is flagged as cross-job wherever it is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from evaluation.analyse_phase26 import mesures26
from evaluation.analyser22 import jsonl
from evaluation.banc_elargi22 import bilan22, comparer22
from evaluation.bench_hf_rtx6000 import SMOKE26B, write_json

CIBLES_JEU26B = {"donjon20": .15, "caisses20": .20, "atelier22": .10, "salles22": .10, "plateforme22": .09,
                 "esquive20": .18, "tir20": .20, "inverse20": .28, "menus20": .22}
GRILLES26B = ("donjon20", "caisses20")


def solveurs26b(eps):
    """Per arm: what the tile worlds, the tiers, the transactions, the tools and the telemetry did."""
    rapport = {}
    for bras in sorted({e["bras"] for e in eps if e["bras"].startswith("26b")}):
        es = [e for e in eps if e["bras"] == bras and e.get("stats")]
        grilles = {e["id"]: e["stats"].get("grille26b") or {} for e in es}
        stats = lambda e, cle: (e["stats"].get("statistiques") or {}).get(cle, 0)
        tuiles = [e for e in es if e["jeu"] in GRILLES26B]
        ms = [g["compte"]["sokoban_ms"] for g in grilles.values() if (g.get("compte") or {}).get("sokoban_ms")]
        paliers = {}
        for e in es:
            for k, v in (e["stats"].get("paliers26b") or {}).items():
                paliers[k] = paliers.get(k, 0)+v
        joues = sum(v for k, v in paliers.items() if k != "repos")
        garde, tele = {}, {"lignes": 0, "fenetres_mort": 0, "empreintes_8s": 0, "empreintes_30s": 0, "octets": 0}
        outils = {}
        for e in es:
            for k, v in ((e["stats"].get("transactions26b") or {}).get("garde") or {}).items():
                garde[k] = garde.get(k, 0)+v
            t = e["stats"].get("telemetrie26b") or {}
            tele["lignes"] += t.get("lignes", 0)
            tele["fenetres_mort"] += t.get("fenetres_mort", 0)
            tele["octets"] += t.get("octets_fenetres", 0)
            tele["empreintes_8s"] += int("8" in (t.get("empreintes") or {}) or 8 in (t.get("empreintes") or {}))
            tele["empreintes_30s"] += int("30" in (t.get("empreintes") or {}) or 30 in (t.get("empreintes") or {}))
            for groupe in ("bac", "session", "cwm"):
                for k, v in ((e["stats"].get("outils26b") or {}).get(groupe) or {}).items():
                    outils[f"{groupe}_{k}"] = outils.get(f"{groupe}_{k}", 0)+v
        rapport[bras] = {
            "episodes": len(es),
            "trames": {e["id"]: (grilles[e["id"]].get("trame") or {}).get("source") for e in tuiles},
            "trames_detectees": sum(1 for e in tuiles if grilles[e["id"]].get("trame")),
            "trames_attendues": len(tuiles),
            "joueur_identifie": sum(1 for e in tuiles if (grilles[e["id"]].get("compte") or {}).get(
                "joueur_identifie")),
            "trames_hors_tuiles": sorted(e["id"] for e in es if e["jeu"] not in GRILLES26B
                                         and grilles[e["id"]].get("joueur")),
            "pas_zero_vlm": sum(stats(e, "grille_pas") for e in es),
            "pas_route_total": sum(stats(e, "routes_pas") for e in es),
            "appels_acteur_par_jeu": {jeu: sum(stats(e, "actor_appels") for e in es if e["jeu"] == jeu)
                                      for jeu in sorted({e["jeu"] for e in es})},
            "part_zero_vlm_tuiles": (sum(stats(e, "grille_pas") for e in tuiles)
                                     / max(1, sum(stats(e, "grille_pas")+stats(e, "actor_appels") for e in tuiles))),
            "paliers": paliers, "part_paliers": {k: v/joues for k, v in paliers.items() if k != "repos" and joues},
            "salles": {e["id"]: [grilles[e["id"]].get("salles"), grilles[e["id"]].get("transitions")] for e in es
                       if grilles[e["id"]].get("transitions")},
            "sokoban": {"resolus": sum((g.get("compte") or {}).get("sokoban_resolus", 0) for g in grilles.values()),
                        "sans_plan": sum((g.get("compte") or {}).get("sokoban_sans_plan", 0) for g in grilles.values()),
                        "ms_median": median(ms) if ms else None, "ms_max": max(ms) if ms else None},
            "pas_juges_sur_une_image": sum(stats(e, "grille_vifs") for e in es),
            "relances": {cle: sum(stats(e, cle) for e in es) for cle in (
                "repetitions_refusees", "explorations_grille", "explorations_entite", "explorations_marque",
                "explorations_touche", "cotes_traverses", "salles_libres")},
            "croyances": {cle: sum((g.get("compte") or {}).get(cle, 0) for g in grilles.values()) for cle in (
                "pas_forces", "pas_de_cote", "errances", "looks_oublies", "pousses_revoquees", "joueur_revoque")},
            "pousses": sum((g.get("compte") or {}).get("pousses", 0) for g in grilles.values()),
            "ramasses": sum((g.get("compte") or {}).get("ramasses", 0) for g in grilles.values()),
            "garde": garde, "recettes": sum((e["stats"].get("transactions26b") or {}).get("recettes", 0) for e in es),
            "transactions_rejouees": sum(stats(e, "transactions_rejouees") for e in es),
            "achats_coupes": sum(stats(e, "achats_coupes") for e in es),
            "arcs_proteges": sum(stats(e, "arcs_proteges") for e in es),
            "temps_reel_par_controle": sum(stats(e, "temps_reel_par_controle") for e in es),
            "stratege_retenu": sum(stats(e, "stratege_retenu") for e in es),
            "mandataire": {k: sum((e["stats"].get("mandataire26b") or {}).get(k, 0) for e in es)
                           for k in ("acteur_epargnes", "chevauchements")},
            "outils": outils, "rlimit": sorted({(e["stats"].get("outils26b") or {}).get("rlimit") for e in es
                                                if e["stats"].get("outils26b")}, key=str),
            "telemetrie": tele,
            "idle_s": {jeu: median(e["inputs_idle_s"] for e in es if e["jeu"] == jeu)
                       for jeu in sorted({e["jeu"] for e in es})},
        }
    return rapport


def fumee26b(eps, mesures, solveurs):
    """The gates the micro-smoke must pass before a paid cycle."""
    complet = solveurs.get("26b-full") or {}
    cpu = (mesures.get("26b-full") or {}).get("voie_chaude_cpu_ms") or {}
    refus = sum(e["refus_sdk"] for e in eps)
    exceptions = sum(e["exceptions"] for e in eps)
    score = {(e["bras"], e["jeu"]): e["score_local"]["normalized"] for e in eps}
    return {"complet": len(eps) == len(SMOKE26B) and all(e["rendu"]["game_s"] == 120 for e in eps),
            "trames_tuiles": complet.get("trames_detectees") == complet.get("trames_attendues") == 2,
            "joueur_tuiles": complet.get("joueur_identifie") == 2,
            "zero_vlm": complet.get("pas_zero_vlm", 0) >= 60,
            "garde_active": bool(complet.get("garde")) or (mesures.get("26b-full") or {}).get(
                "marques", {}).get("requetes_avec_marques", 0) > 0,
            "plateforme": max(score.get(("26b-full", "plateforme22")) or 0.,
                              score.get(("26b-grid", "plateforme22")) or 0.)
            >= .03,
            "cpu_p50": cpu.get("p50_max") is not None and cpu["p50_max"] <= 3.5,
            "bac": bool(complet.get("rlimit")) and complet["rlimit"] != [None],
            "actions": not (refus or exceptions)}


def analyser26b(dossier, reference_26a=None):
    duel = json.loads((dossier/"duel.json").read_bytes())
    for e in duel["episodes"]:
        termine = (e.get("rendu") or {}).get("game_s") or e.get("dernier_t_s", 0)
        e["complet"] = not e.get("exceptions") and termine >= e["budget_s"]-2
    eps = [e for e in duel["episodes"] if not e.get("endurance")]
    endurance = [e for e in duel["episodes"] if e.get("endurance")]
    appels, ticks = list(jsonl(dossier/"calls.jsonl")), list(jsonl(dossier/"ticks.jsonl"))
    mesures = mesures26(appels, ticks, eps)
    solveurs = solveurs26b(duel["episodes"])
    bras = list(duel["arms"])
    if len(duel["plan"]) <= len(SMOKE26B):
        seuils = fumee26b(eps, mesures, solveurs)
        return {"ok": all(seuils.values()), "seuils": seuils, "mesures26": mesures, "solveurs26b": solveurs,
                "episodes": [{k: v for k, v in e.items() if k != "stats"} for e in eps]}
    plan = [tuple(p) for p in duel["plan"]]
    plan_hors = [p for p in plan if p[0] != "menus20"]
    reference = "26a-final" if "26a-final" in bras else "21-base"
    resultat = {"revision": duel["revision"], "bras": bras, "episodes": len(eps), "reference": reference,
                "banc": bilan22(eps, plan, bras, reference),
                "banc_hors_menus": bilan22(eps, plan_hors, bras, reference),
                "mesures26": mesures, "solveurs26b": solveurs,
                "scores": {b: {jeu: [e["score_local"]["normalized"] for e in sorted(eps, key=lambda e: e["graine"])
                                     if e["bras"] == b and e["jeu"] == jeu]
                               for jeu in dict.fromkeys(p[0] for p in plan)} for b in bras},
                "apparie": {b: {"global": comparer22(eps, reference, b, plan),
                                "hors_menus": comparer22(eps, reference, b, plan_hors)}
                            for b in bras if b != reference},
                "endurance": [{"id": e["id"], "jeu": e["jeu"], "score": e["score_local"],
                               "progression_30s": e["score_progress_30s"], "decisions": e["decisions"],
                               "refus": e["refus_sdk"], "exceptions": e["exceptions"],
                               "idle_s": e.get("inputs_idle_s")} for e in endurance]}
    if "26b-final" not in bras:
        return resultat
    score = resultat["banc"]["agregats"]["26b-final"]
    hors = resultat["banc_hors_menus"]["agregats"]["26b-final"]
    base = resultat["apparie"]["26b-final"]
    croise = None
    if reference_26a is not None:
        autres = [dict(e, complet=True) for e in json.loads(reference_26a.read_bytes())["episodes"]
                  if e["bras"] == "26a-final" and not e.get("endurance")]
        melange = [e for e in eps if e["bras"] == "26b-final"]+autres
        croise = {"source": str(reference_26a.parent.name), "inter_jobs": True, "episodes_26a": len(autres),
                  "M_core_26a": bilan22(autres, plan, ["26a-final"], "26a-final")["agregats"]["26a-final"]["M_core"],
                  "global": comparer22(melange, "26a-final", "26b-final", plan),
                  "hors_menus": comparer22(melange, "26a-final", "26b-final", plan_hors)}
    m = mesures["26b-final"]
    cpu = m["voie_chaude_cpu_ms"]
    positif = lambda c: bool(c and c.get("ic95")) and c["ic95"][0] > 0
    par_jeu = score["par_jeu"]
    conditions = {
        "plan_complet": len(eps) == 72 and len(plan) == 36 and score["complet"] and hors["complet"],
        "score_global": (score["M_core"] or 0) >= .24,
        "score_hors_menus": (hors["M_core"] or 0) >= .22,
        "ic95_vs_21_base": positif(base["global"]),
        "ic95_vs_21_base_hors_menus": positif(base["hors_menus"]),
        "ic95_vs_26a_final": croise is not None and positif(croise["global"]),
        "ic95_vs_26a_final_hors_menus": croise is not None and positif(croise["hors_menus"]),
        **{f"jeu_{jeu}": jeu in par_jeu and (par_jeu[jeu]["moyenne"] or 0) >= cible
           for jeu, cible in CIBLES_JEU26B.items()},
        "cpu_p50": cpu["p50_max"] is not None and cpu["p50_max"] <= 3.5,
        "refus_exceptions": not (m["refus"] or m["exceptions"]),
        "endurance": len(endurance) == 4 and all(e["decisions"] > 0 and not e["refus_sdk"] and not e["exceptions"]
                                                 for e in endurance),
    }
    resultat["promotion"] = {"ok": all(conditions.values()), "conditions": conditions,
                             "vs_21_base": base, "vs_26a_final_inter_jobs": croise}
    return resultat


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dossier", type=Path)
    p.add_argument("--reference-26a", type=Path, help="duel.json of the Phase 26A confirmation job")
    a = p.parse_args()
    rapport = analyser26b(a.dossier, a.reference_26a)
    write_json(a.dossier/"analyse26b.json", rapport)
    print(json.dumps(rapport.get("promotion", {}).get("conditions") or rapport.get("seuils") or {
        b: v["M_core"] for b, v in rapport.get("banc", {}).get("agregats", {}).items()}, ensure_ascii=False))
