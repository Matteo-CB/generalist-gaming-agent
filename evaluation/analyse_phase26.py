"""Report Phase 26A mechanics, paired results and promotion gates from the raw evidence of a campaign.

Everything is recomputed from duel.json, calls.jsonl and ticks.jsonl: nothing is imputed, a missing episode
makes the plan incomplete and a gate fail.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, quantiles

from evaluation.analyser22 import jsonl
from evaluation.banc_elargi22 import bilan22, comparer22
from evaluation.bench_hf_rtx6000 import SMOKE26, write_json

TEMPS_REEL26 = ("plateforme22", "esquive20", "tir20", "inverse20", "atelier22")
DISCRETS26 = ("donjon20", "caisses20")
SEUILS_JEU26 = {"plateforme22": .14, "menus20": .20, "tir20": .18, "esquive20": .12, "caisses20": .12,
                "donjon20": .08, "atelier22": .05, "inverse20": .06, "salles22": .04}


def centile(valeurs, q):
    valeurs = sorted(valeurs)
    if not valeurs:
        return None
    if len(valeurs) == 1:
        return valeurs[0]
    return quantiles(valeurs, n=100, method="inclusive")[q-1]


def taux(n, d):
    return n/d if d else None


def cache(appel):
    usage = appel.get("usage") or {}
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("cached_tokens") or 0


def texte(appel):
    return "\n".join(p.get("text", "") for m in appel["messages"] for p in m["content"] if p["type"] == "text")


def mesures26(appels, ticks, episodes):
    """Per arm: latency, prefix cache, hot-lane CPU, idle time, verbs, keys, HUD reads, routes."""
    rapport = {}
    for bras in sorted({e["bras"] for e in episodes}):
        es = [e for e in episodes if e["bras"] == bras]
        ids = {e["id"] for e in es}
        ts = [x for x in ticks if x["episode"] in ids]
        rs = [a for a in appels if a["episode"] in ids]
        acteurs = [a for a in rs if a.get("phase25_role", a["role"]) == "actor"]
        coach = [a for a in rs if a.get("phase25_role", a["role"]) == "coach"]
        amorces = [a for a in rs if a.get("phase25_role") == "prime"]
        ok = [a for a in acteurs if a.get("http_status") == 200]
        stats = Counter()
        for e in es:
            stats.update((e.get("stats") or {}).get("statistiques", {}))

        def latence(rows):
            ms = [a["latency_ms"] for a in rows if a.get("http_status") == 200]
            return {"n": len(ms), "p50": median(ms) if ms else None, "p95": centile(ms, 95)}

        def par_jeu(fonction):
            return {jeu: fonction([e for e in es if e["jeu"] == jeu]) for jeu in sorted({e["jeu"] for e in es})}

        retour = {
            "episodes": len(es),
            "p50_p95_acteur": latence(acteurs), "p50_p95_coach": latence(coach), "p50_p95_amorce": latence(amorces),
            "cache_acteur_p50": median([cache(a)/max(1, (a.get("usage") or {}).get("prompt_tokens") or 1)
                                        for a in ok]) if ok else None,
            "acteur_p50_par_jeu": {jeu: latence([a for a in acteurs if f"/{jeu}/" in a["episode"]])["p50"]
                                   for jeu in sorted({e["jeu"] for e in es})},
            "cache_acteur": taux(sum(cache(a) for a in ok), sum((a.get("usage") or {}).get("prompt_tokens") or 0
                                                             for a in ok)),
            "jetons_acteur": {"entree_p50": median([(a.get("usage") or {}).get("prompt_tokens") or 0 for a in ok])
                              if ok else None,
                              "sortie_p50": median([(a.get("usage") or {}).get("completion_tokens") or 0
                                                    for a in ok]) if ok else None},
            "idle_s_par_jeu": par_jeu(lambda xs: median([e["inputs_idle_s"] for e in xs
                                                         if e.get("inputs_idle_s") is not None] or [None])),
            "idle_s_temps_reel_mediane": median([e["inputs_idle_s"] for e in es if e["jeu"] in TEMPS_REEL26
                                                 and e.get("inputs_idle_s") is not None] or [None]),
            "pas_cpu_ms": {"p50": median([t["cpu_ms"] for t in ts if t.get("cpu_ms") is not None] or [None]),
                           "p95": centile([t["cpu_ms"] for t in ts if t.get("cpu_ms") is not None], 95)},
            "refus": sum(e.get("refus_sdk", 0) for e in es), "exceptions": sum(e.get("exceptions", 0) for e in es),
            "fuites_think": sum("<think>" in (a.get("reply") or "") for a in rs),
            "sorties_coach_tronquees": sum(a.get("finish_reason") == "length" for a in coach),
            "sorties_acteur_tronquees": sum(a.get("finish_reason") == "length" for a in acteurs),
            "substitutions_wait_150": sum("wait 150" in str(t.get("meta")) for t in ts),
            "commandes_acteur_valides": taux(stats["actor_valides"], stats["actor_valides"]+stats["actor_invalides"]),
            "comptages": dict(stats),
        }
        if bras.startswith("26"):
            cpu = [(e["stats"]["cpu_ms"], e["jeu"]) for e in es if (e.get("stats") or {}).get("cpu_ms")]
            controles = {e["id"]: e["stats"]["controle"] for e in es if (e.get("stats") or {}).get("controle")}
            ocr = {e["id"]: e["stats"]["ocr"] for e in es if (e.get("stats") or {}).get("ocr")}
            verbes = Counter()
            for c in controles.values():
                verbes.update(c.get("verbes") or {})
            fins = {k[len("verbes_fin_"):]: v for k, v in stats.items() if k.startswith("verbes_fin_")}
            lances = sum(verbes.values())
            retour.update({
                "voie_chaude_cpu_ms": {
                    "p50_median": median([c["p50"] for c, _ in cpu if c.get("p50") is not None] or [None]),
                    "p50_max": max([c["p50"] for c, _ in cpu if c.get("p50") is not None] or [None]),
                    "p95_median": median([c["p95"] for c, _ in cpu if c.get("p95") is not None] or [None]),
                    "p95_max": max([c["p95"] for c, _ in cpu if c.get("p95") is not None] or [None]),
                    "images": sum(c.get("n") or 0 for c, _ in cpu)},
                "verbes": {"lances": dict(verbes), "fins": fins,
                           "part_des_reponses": taux(lances, stats["actor_valides"]),
                           "atteints": taux(fins.get("reached", 0), verbes.get("to", 0)+verbes.get("goto", 0))},
                "joueur_identifie_s": par_jeu(lambda xs: median(
                    [controles[e["id"]]["avatar_t"] for e in xs if e["id"] in controles
                     and controles[e["id"]].get("avatar_t") is not None] or [None])),
                "touches_anormales": {e: c["anormales"] for e, c in controles.items() if c.get("anormales")},
                "assertions_axes_par_jeu": par_jeu(lambda xs: sum(
                    bool(controles.get(e["id"], {}).get("anormales")) for e in xs)),
                "touches_traduites": stats["touches_traduites"],
                "ocr": {"lecteurs": sorted({o.get("lecteur") for o in ocr.values() if o.get("lecteur")}),
                        "lectures": sum(o.get("lectures", 0) for o in ocr.values()),
                        "lignes": sum(o.get("lignes", 0) for o in ocr.values()),
                        "passes_reseau": sum(o.get("lignes_reseau", 0) for o in ocr.values()),
                        "ms_p50_median": median([o["ms_p50"] for o in ocr.values() if o.get("ms_p50")] or [None]),
                        "hud_final": {e: o.get("hud") for e, o in ocr.items()},
                        "gains_lus": stats["gains_lus"], "vies_perdues_lues": stats["vies_perdues_lues"]},
                "marques": {"clics": stats["clics_marques"], "mortes": stats["marques_mortes"],
                            "inconnues": stats["marques_inconnues"],
                            "requetes_avec_marques": sum("\nMARKS: " in texte(a) for a in acteurs)},
                "routes": {"chargees": stats["routes_chargees"], "pas": stats["routes_pas"], "murs": stats["routes_murs"],
                           "longueur_moyenne": taux(stats["routes_longueur"], stats["routes_chargees"]),
                           "reponses_discretes_valides": taux(
                               sum(bool(a.get("reply", "").strip()) and a.get("finish_reason") != "length"
                                   for a in ok if any(f"/{j}/" in a["episode"] for j in DISCRETS26)),
                               sum(any(f"/{j}/" in a["episode"] for j in DISCRETS26) for a in ok))},
                "reponses_perimees": stats["reponses_perimees"], "perimees_contact": stats["perimees_contact"],
                "release_all": stats["release_all"], "rechargements": stats["rechargements"],
                "erreurs": {e["id"]: e["stats"]["erreurs"] for e in es if (e.get("stats") or {}).get("erreurs")},
            })
        rapport[bras] = retour
    return rapport


def fumee26(eps, m):
    """The gates the micro-smoke must pass before a paid cycle."""
    par_jeu = {e["jeu"]: e for e in eps}
    huds = m["ocr"]["hud_final"]

    def lu(jeu):
        return any(any(c.isdigit() for c in (h or "")) for ident, h in huds.items() if f"/{jeu}/" in ident)

    cpu = m["voie_chaude_cpu_ms"]
    return {"complet": len(eps) == len(SMOKE26) and all(e["rendu"]["game_s"] == 120 for e in eps),
            "cpu_p50": cpu["p50_max"] is not None and cpu["p50_max"] <= 3.5,
            "cpu_p95": cpu["p95_max"] is not None and cpu["p95_max"] <= 8.,
            "acteur_p50": (m["p50_p95_acteur"]["p50"] or float("inf")) <= 230.,
            "cache": (m["cache_acteur"] or 0.) >= .65,
            "ocr_lit": all(lu(jeu) for jeu in ("atelier22", "plateforme22", "tir20") if jeu in par_jeu),
            "marques": m["marques"]["requetes_avec_marques"] > 0,
            "axes": not any(m["assertions_axes_par_jeu"].get(j, 0) for j in ("plateforme22", "tir20", "atelier22")),
            "wait_150": m["substitutions_wait_150"] == 0,
            "actions": not (m["refus"] or m["exceptions"])}


def analyser26(dossier):
    duel = json.loads((dossier/"duel.json").read_bytes())
    for e in duel["episodes"]:
        termine = (e.get("rendu") or {}).get("game_s") or e.get("dernier_t_s", 0)
        e["complet"] = not e.get("exceptions") and termine >= e["budget_s"]-2
    eps = [e for e in duel["episodes"] if not e.get("endurance")]
    endurance = [e for e in duel["episodes"] if e.get("endurance")]
    appels, ticks = list(jsonl(dossier/"calls.jsonl")), list(jsonl(dossier/"ticks.jsonl"))
    mesures = mesures26(appels, ticks, eps)
    bras = list(duel["arms"])
    if bras == ["26a-macro"] and len(duel["plan"]) <= len(SMOKE26):
        seuils = fumee26(eps, mesures["26a-macro"])
        return {"ok": all(seuils.values()), "seuils": seuils, "mesures26": mesures,
                "episodes": [{k: v for k, v in e.items() if k != "stats"} for e in eps]}
    plan = [tuple(p) for p in duel["plan"]]
    plan_hors = [p for p in plan if p[0] != "menus20"]
    reference = "21-base"
    resultat = {"revision": duel["revision"], "bras": bras, "episodes": len(eps),
                "banc": bilan22(eps, plan, bras, reference), "banc_hors_menus": bilan22(eps, plan_hors, bras, reference),
                "mesures26": mesures,
                "scores": {b: {jeu: [e["score_local"]["normalized"] for e in sorted(eps, key=lambda e: e["graine"])
                                     if e["bras"] == b and e["jeu"] == jeu]
                               for jeu in dict.fromkeys(p[0] for p in plan)} for b in bras},
                "endurance": [{"id": e["id"], "jeu": e["jeu"], "score": e["score_local"],
                               "progression_30s": e["score_progress_30s"], "decisions": e["decisions"],
                               "refus": e["refus_sdk"], "exceptions": e["exceptions"],
                               "idle_s": e.get("inputs_idle_s")} for e in endurance]}
    if "26a-final" not in bras:
        return resultat
    m = mesures["26a-final"]
    score, hors = resultat["banc"]["agregats"]["26a-final"], resultat["banc_hors_menus"]["agregats"]["26a-final"]
    apparie, apparie_hors = (comparer22(eps, reference, "26a-final", p) for p in (plan, plan_hors))
    par_jeu = score["par_jeu"]
    cpu = m["voie_chaude_cpu_ms"]
    conditions = {
        "plan_complet": len(eps) == 72 and len(plan) == 36 and score["complet"] and hors["complet"],
        "score_global": (score["M_core"] or 0) >= .14,
        "score_hors_menus": (hors["M_core"] or 0) >= .12,
        "significatif_global": bool(apparie["ic95"]) and apparie["ic95"][0] > 0,
        "significatif_hors_menus": bool(apparie_hors["ic95"]) and apparie_hors["ic95"][0] > 0,
        "majorite_globale": apparie["gagnees"] > apparie["perdues"] and apparie["gagnees"] >= 18,
        "majorite_hors_menus": apparie_hors["gagnees"] > apparie_hors["perdues"] and apparie_hors["gagnees"] >= 16,
        "genres": all(g in par_jeu and par_jeu[g]["moyenne"] is not None and par_jeu[g]["moyenne"] >= v
                      for g, v in SEUILS_JEU26.items()),
        "cpu": cpu["p50_max"] is not None and cpu["p50_max"] <= 3.5 and cpu["p95_max"] <= 8.,
        "latence": (m["p50_p95_acteur"]["p50"] or float("inf")) <= 230.,
        "cache": (m["cache_acteur"] or 0.) >= .70,
        "idle": m["idle_s_temps_reel_mediane"] is not None and m["idle_s_temps_reel_mediane"] <= 12.,
        "axes": not any(n for g, n in m["assertions_axes_par_jeu"].items() if g != "inverse20"),
        "fuites_think": m["fuites_think"] == 0,
        "refus_exceptions": not (m["refus"] or m["exceptions"] or m["substitutions_wait_150"]),
        "routes": (m["routes"]["reponses_discretes_valides"] or 0) >= .95,
        "endurance": len(endurance) == 4 and all(e["decisions"] > 0 and not e["refus_sdk"] and not e["exceptions"]
                                                 and e["score_local"]["raw"] is not None for e in endurance),
    }
    resultat["promotion"] = {"ok": all(conditions.values()), "conditions": conditions,
                             "apparie": apparie, "apparie_hors_menus": apparie_hors}
    return resultat


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dossier", type=Path)
    a = p.parse_args()
    rapport = analyser26(a.dossier)
    write_json(a.dossier/"analyse26.json", rapport)
    print(json.dumps(rapport.get("promotion", rapport.get("seuils", {b: v["M_core"] for b, v in rapport.get(
        "banc", {}).get("agregats", {}).items()})), ensure_ascii=False))
