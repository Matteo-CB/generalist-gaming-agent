"""Read one Phase 28 run: scores per arm and per game, paired differences, and what the agent and the engine did.

    python -m evaluation.analyse_phase28 <run folder> [--reference ARM]

Three readings of a raw score, side by side (evaluation.openjam28 says why): the bench's unsaturated score
r / (1 + r), the test set's clipped score where the test set has a reference, and the share of the best arm of
the duel, which exists for every game whose reader gives a number. With one episode per arm and per game, the
intervals say how far twenty games can tell two arms apart, no more.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean, median

from evaluation.openjam27 import normaliser
from evaluation.openjam28 import score28


def centile(valeurs, part):
    valeurs = sorted(valeurs)
    return valeurs[min(len(valeurs)-1, int(part*len(valeurs)))] if valeurs else None


def intervalle(ecarts, tirages=20000, graine=28):
    """Bootstrap 95 % interval of the mean of paired differences."""
    if len(ecarts) < 2:
        return None
    hasard = Random(graine)
    moyennes = sorted(fmean(hasard.choices(ecarts, k=len(ecarts))) for _ in range(tirages))
    return [moyennes[int(.025*tirages)], moyennes[int(.975*tirages)]]


def genre_tour(appel):
    """What kind of coach turn a logged call was, read off its own text."""
    texte = " ".join(p.get("text", "") for m in appel["messages"][-1:] for p in m["content"] if p["type"] == "text")
    if "AUDIT:" in texte:
        return "audit"
    if "ROUTINE CHECK:" in texte:
        return "routine"
    if "MODE turns:" in texte:
        return "tour"
    return "direct" if not appel.get("thinking") else "plein"


def appels(dossier):
    """Per arm: the player's latency alone and with a coach call in flight, the coach's by kind of turn."""
    chemin = Path(dossier)/"calls.jsonl"
    if not chemin.is_file():
        return {}
    episodes = defaultdict(list)
    with chemin.open(encoding="utf-8") as flux:
        for ligne in flux:
            x = json.loads(ligne)
            episodes[x["episode"]].append(x)
    acteurs, coachs = defaultdict(lambda: {"seul": [], "charge": [], "tronques": 0, "entree": [], "cache": []}), defaultdict(
        lambda: defaultdict(list))
    for episode, lignes in episodes.items():
        bras = episode.split("/")[0]
        vols = [(x["start_wall_s"], x["end_wall_s"]) for x in lignes if x["role"] == "coach"]
        for x in lignes:
            if x.get("http_status") != 200:
                continue
            usage = x.get("usage") or {}
            if x["role"] == "actor" and x["max_tokens"] >= 90:           # the player of the loop, not the tile agent's
                dedans = any(d < x["end_wall_s"] and x["start_wall_s"] < f for d, f in vols)
                a = acteurs[bras]
                a["charge" if dedans else "seul"].append(x["latency_ms"])
                a["tronques"] += x.get("finish_reason") == "length"
                a["entree"].append(usage.get("prompt_tokens") or 0)
                a["cache"].append((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            elif x["role"] == "coach" and x["max_tokens"] >= 700:
                coachs[bras][genre_tour(x)].append((x["latency_ms"], usage.get("completion_tokens") or 0,
                                                    usage.get("prompt_tokens") or 0,
                                                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                                                    x.get("finish_reason") == "length"))
    sorties = {}
    for bras in sorted({*acteurs, *coachs}):
        a = acteurs[bras]
        tous = a["seul"]+a["charge"]
        sorties[bras] = {"acteur": {
            "appels": len(tous), "ms_p50": median(tous) if tous else None, "ms_p95": centile(tous, .95),
            "seul_ms_p50": median(a["seul"]) if a["seul"] else None, "seul_ms_p95": centile(a["seul"], .95),
            "avec_coach_ms_p50": median(a["charge"]) if a["charge"] else None,
            "avec_coach_ms_p95": centile(a["charge"], .95), "part_avec_coach": len(a["charge"])/len(tous) if tous else None,
            "tronques": a["tronques"], "entree_p50": median(a["entree"]) if a["entree"] else None,
            "cache": sum(a["cache"])/max(1, sum(a["entree"]))},
            "coach": {genre: {"appels": len(v), "s_p50": median(x[0] for x in v)/1000., "s_p95": centile([x[0] for x in v], .95)/1000.,
                              "sortie_p50": median(x[1] for x in v), "entree_p50": median(x[2] for x in v),
                              "cache": sum(x[3] for x in v)/max(1, sum(x[2] for x in v)), "tronques": sum(x[4] for x in v)}
                      for genre, v in sorted(coachs[bras].items())}}
    return sorties


def activite(episodes, bras):
    compte, decisions, pilotes = defaultdict(float), 0, defaultdict(float)
    joueur = {"episodes": 0, "nomme": 0, "suivi_fin": 0, "parts": [], "temps": [], "cpu_p50": [], "cpu_p95": []}
    etalon, echo, marques = {}, defaultdict(float), {}
    for e in episodes:
        if e["bras"] != bras:
            continue
        stats = e["stats"]
        decisions += e["decisions"]
        for cle, valeur in stats["statistiques"].items():
            if isinstance(valeur, (int, float)):
                compte[cle] += valeur
        pilotage = stats.get("pilotage") or {}
        for cle, valeur in (pilotage.get("compte") or {}).items():
            pilotes[cle] += valeur
        joueur["episodes"] += 1
        p28 = stats.get("phase28")
        if p28 and p28.get("perception"):
            p = p28["perception"]
            joueur["nomme"] += p["joueur_t"] is not None
            joueur["suivi_fin"] += bool(p["joueur_suivi"])
            joueur["parts"].append(p["part_joueur"])
            joueur["cpu_p50"].append(p["cpu_ms_p50"])
            joueur["cpu_p95"].append(p["cpu_ms_p95"])
            if p["joueur_t"] is not None:
                joueur["temps"].append(p["joueur_t"])
            if p28["etalon"].get("familles") or p28["etalon"].get("retraits"):
                etalon[e["jeu"]] = p28["etalon"]
            for cle, valeur in (p28.get("echo") or {}).items():
                echo[cle] += valeur
            if stats["statistiques"].get("marques_montrees28"):
                marques[e["jeu"]] = {k: stats["statistiques"].get(k, 0) for k in (
                    "marques_montrees28", "clics_marques28", "marques_inconnues28", "marques_mortes28")}
        else:
            joueur["suivi_fin"] += bool(pilotage.get("joueur_suivi"))
    if not decisions:
        return None
    perception = None
    if joueur["parts"]:
        perception = {"joueur_nomme": joueur["nomme"], "joueur_suivi_en_fin": joueur["suivi_fin"],
                      "part_des_decisions_avec_joueur": fmean(joueur["parts"]),
                      "joueur_t_median": median(joueur["temps"]) if joueur["temps"] else None,
                      "cpu_ms_par_image_p50": median(joueur["cpu_p50"]), "cpu_ms_par_image_p95": median(joueur["cpu_p95"])}
    return {"episodes": joueur["episodes"], "decisions": decisions,
            "part_pilote": compte["pas_pilote27"]/decisions, "part_delegue": compte["pas_delegue27"]/decisions,
            "joueur_suivi_en_fin": joueur["suivi_fin"], "perception": perception,
            "controleurs": {"recus": compte["pilotes_recus27"], "lances": compte["pilotes_lances27"], **dict(pilotes)},
            "coach": {k: compte[k] for k in ("coach27_reponses", "coach27_erreurs", "coach27_perimes", "coach27_replis",
                                             "coach27_coupes", "coach27_directs", "audits27", "notes_echec27",
                                             "coach28_routines", "coach28_moyens", "coach28_audits", "coach28_reduits",
                                             "coach28_reports")},
            "touches_traduites": compte["touches_traduites28"], "etalon": etalon, "marques": marques,
            "echo": {**dict(echo), "vetos": compte["echo_vetos28"], "substitutions": compte["echo_substitutions28"]},
            "erreurs_perception": compte["erreurs_perception28"],
            "tours": {k: compte[k] for k in ("tours27", "coups_tour27", "tours_refuses27")},
            "conseils_joues": compte["conseils_joues27"],
            "episodes_delegues": [e["jeu"] for e in episodes if e["bras"] == bras
                                  and e["stats"]["statistiques"].get("grille_remises27")]}


def analyser(dossier, reference=None):
    dossier = Path(dossier)
    duel = json.loads((dossier/"duel.json").read_bytes())
    specs = json.loads((dossier/"jeux.json").read_bytes()) if (dossier/"jeux.json").is_file() else {}
    episodes = duel["episodes"]
    bras = list(dict.fromkeys(e["bras"] for e in episodes))
    jeux = list(dict.fromkeys(e["jeu"] for e in episodes))
    reference = reference or bras[0]
    bruts = defaultdict(dict)
    for e in episodes:
        bruts[e["jeu"]][e["bras"]] = e["score_local"]["raw"]
    par_jeu, mesures = {}, {"score28": defaultdict(dict), "score_jeu_de_test": defaultdict(dict), "part": defaultdict(dict)}
    for jeu in jeux:
        spec = specs.get(jeu) or {}
        ligne = {}
        complets = all(bruts[jeu].get(b) is not None for b in bras)
        repos = ((spec.get("scoring28") or spec.get("scoring") or {}).get("idle")) or 0.
        haut = max((bruts[jeu][b]-repos for b in bras), default=0.) if complets else None
        for b in bras:
            brut = bruts[jeu].get(b)
            s28, rapport = score28(brut, spec.get("scoring28"))
            coupe, _ = normaliser(brut, spec.get("scoring"))
            part = None if not complets else (max(0., brut-repos)/haut if haut > 0 else 0.)
            ligne[b] = {"brut": brut, "score28": s28, "rapport": rapport, "score_jeu_de_test": coupe, "part": part}
        par_jeu[jeu] = ligne
        for nom in mesures:
            if all(ligne[b][nom] is not None for b in bras):
                for b in bras:
                    mesures[nom][b][jeu] = ligne[b][nom]
    resume = {b: {"episodes": sum(e["bras"] == b for e in episodes),
                  **{nom: (fmean(v[b].values()) if v[b] else None) for nom, v in mesures.items()},
                  "jeux": {nom: len(v[b]) for nom, v in mesures.items()},
                  "jeux_a_zero": sum((par_jeu[j][b]["brut"] or 0) <= ((specs.get(j, {}).get("scoring28") or {}).get("idle") or 0)
                                     for j in jeux),
                  "refus": sum(e["refus_sdk"] for e in episodes if e["bras"] == b),
                  "exceptions": sum(e["exceptions"] for e in episodes if e["bras"] == b)} for b in bras}
    duels = {}
    for b in bras:
        if b == reference:
            continue
        for autre in (reference, *(x for x in bras if x not in (b, reference) and bras.index(x) < bras.index(b))):
            for nom, valeurs in mesures.items():
                communs = [j for j in jeux if j in valeurs[b] and j in valeurs[autre]]
                ecarts = [valeurs[b][j]-valeurs[autre][j] for j in communs]
                duels[f"{b} vs {autre} ({nom})"] = {"moyenne": fmean(ecarts) if ecarts else None, "ic95": intervalle(ecarts),
                                                    "paires": len(ecarts)}
            paires = [(bruts[j][b], bruts[j][autre]) for j in jeux if bruts[j].get(b) is not None
                      and bruts[j].get(autre) is not None]
            duels[f"{b} vs {autre} (brut)"] = {"gagnes": sum(x > y for x, y in paires), "egaux": sum(x == y for x, y in paires),
                                               "perdus": sum(x < y for x, y in paires), "paires": len(paires)}
    genres = {}
    for nom in ("score28", "part"):
        for b in bras:
            par_genre = defaultdict(list)
            for j, v in mesures[nom][b].items():
                par_genre[(specs.get(j) or {}).get("genre", "?")].append(v)
            genres.setdefault(nom, {})[b] = {g: round(fmean(v), 4) for g, v in sorted(par_genre.items())}
    return {"revision": duel.get("revision"), "bras": bras, "reference": reference, "jeux": jeux, "resume": resume,
            "par_jeu": par_jeu, "par_genre": genres, "duels": duels, "appels": appels(dossier),
            "activite": {b: activite(episodes, b) for b in bras}}


def imprimer(a):
    bras = a["bras"]
    print(f"{'jeu':26}"+"".join(f"{b:>34}" for b in bras))
    for jeu, ligne in a["par_jeu"].items():
        cases = []
        for b in bras:
            x = ligne[b]
            f = lambda v: "  -  " if v is None else f"{v:.3f}"
            cases.append(f"{x['brut']!s:>8} s28 {f(x['score28'])} jt {f(x['score_jeu_de_test'])} p {f(x['part'])}")
        print(f"{jeu:26}"+"".join(f"{c:>34}" for c in cases))
    for b in bras:
        print(b, json.dumps(a["resume"][b], ensure_ascii=False))
    for nom, d in a["duels"].items():
        print(nom, d)
    print("par genre", json.dumps(a["par_genre"], ensure_ascii=False))
    for b, x in a["appels"].items():
        print(f"appels {b}: {json.dumps(x, ensure_ascii=False)}")
    for b, x in a["activite"].items():
        print(f"activite {b}: {json.dumps(x, ensure_ascii=False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--reference")
    args = parser.parse_args()
    analyse = analyser(args.dossier, args.reference)
    (args.dossier/"analyse28.json").write_text(json.dumps(analyse, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    imprimer(analyse)
