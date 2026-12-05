"""Read one Phase 27 run: scores per arm and per game, paired differences, and what the engine did.

    python -m evaluation.analyse_phase27 <run folder> [--reference ARM]

Scores on the jam games are the test set's: (raw - idle) / (reference - idle) clipped to [0, 1], the reference
being a random agent's two minutes; the unclipped ratio is kept beside it (cut at 10) because 1.0 is reached
early. A game without a reference is compared by its raw value. With one episode per arm and per game, the
intervals below say how far thirteen to fifteen games can tell two arms apart, no more.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean, median

RAPPORT_MAX27 = 10.


def centile(valeurs, part):
    valeurs = sorted(valeurs)
    return valeurs[min(len(valeurs)-1, int(part*len(valeurs)))] if valeurs else None


def intervalle(ecarts, tirages=20000, graine=27):
    """Bootstrap 95 % interval of the mean of paired differences."""
    if len(ecarts) < 2:
        return None
    hasard = Random(graine)
    moyennes = sorted(fmean(hasard.choices(ecarts, k=len(ecarts))) for _ in range(tirages))
    return [moyennes[int(.025*tirages)], moyennes[int(.975*tirages)]]


def appels(dossier):
    """Per arm and role: latency, truncations, cache, tokens per second, from the bench's call log."""
    rangs = defaultdict(list)
    chemin = Path(dossier)/"calls.jsonl"
    if not chemin.is_file():
        return {}
    with chemin.open(encoding="utf-8") as flux:
        for ligne in flux:
            x = json.loads(ligne)
            rangs[(x["episode"].split("/")[0], x["role"])].append(x)
    sorties = {}
    for (bras, role), lignes in sorted(rangs.items()):
        bons = [x for x in lignes if x.get("http_status") == 200]
        usages = [x["usage"] for x in bons if x.get("usage")]
        entree = sum(u.get("prompt_tokens") or 0 for u in usages)
        cache = sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usages)
        debits = [1000.*(x["usage"].get("completion_tokens") or 0)/x["latency_ms"] for x in bons
                  if x.get("usage") and x["latency_ms"] > 0 and (x["usage"].get("completion_tokens") or 0) >= 8]
        sorties.setdefault(bras, {})[role] = {
            "appels": len(lignes), "succes": len(bons), "erreurs": len(lignes)-len(bons),
            "ms_p50": median(x["latency_ms"] for x in bons) if bons else None,
            "ms_p95": centile([x["latency_ms"] for x in bons], .95),
            "tronques": sum(x.get("finish_reason") == "length" for x in bons),
            "vides": sum(not (x.get("reply") or "").strip() for x in bons),
            "cache": cache/entree if entree else None,
            "entree_p50": median(u.get("prompt_tokens") or 0 for u in usages) if usages else None,
            "sortie_p50": median(u.get("completion_tokens") or 0 for u in usages) if usages else None,
            "jetons_s_p50": median(debits) if debits else None}
    return sorties


def analyser(dossier, reference=None):
    dossier = Path(dossier)
    duel = json.loads((dossier/"duel.json").read_bytes())
    episodes = duel["episodes"]
    bras = list(dict.fromkeys(e["bras"] for e in episodes))
    jeux = list(dict.fromkeys(e["jeu"] for e in episodes))
    table = {(e["bras"], e["jeu"]): e for e in episodes}
    scores, rapports, bruts = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for (b, jeu), e in table.items():
        note = e["score_local"]
        bruts[b][jeu] = note["raw"]
        if note["normalized"] is not None:
            scores[b][jeu] = note["normalized"]
            rapport = e.get("rapport_reference")
            rapports[b][jeu] = note["normalized"] if rapport is None else max(0., min(RAPPORT_MAX27, rapport))
    communs = [j for j in jeux if all(j in scores[b] for b in bras)]
    resume = {b: {"episodes": sum(e["bras"] == b for e in episodes),
                  "score_moyen": fmean(scores[b][j] for j in communs) if communs else None,
                  "rapport_moyen": fmean(rapports[b][j] for j in communs) if communs else None,
                  "jeux_a_zero": sum(scores[b][j] == 0. for j in communs),
                  "jeux_au_plafond": sum(scores[b][j] >= 1. for j in communs),
                  "refus": sum(e["refus_sdk"] for e in episodes if e["bras"] == b),
                  "exceptions": sum(e["exceptions"] for e in episodes if e["bras"] == b)} for b in bras}
    reference = reference or bras[0]
    duels = {}
    for b in bras:
        if b == reference:
            continue
        for nom, source in (("score", scores), ("rapport", rapports)):
            ecarts = [source[b][j]-source[reference][j] for j in communs]
            duels[f"{b} vs {reference} ({nom})"] = {
                "moyenne": fmean(ecarts) if ecarts else None, "ic95": intervalle(ecarts),
                "gagnes": sum(x > 1e-9 for x in ecarts), "egaux": sum(abs(x) <= 1e-9 for x in ecarts),
                "perdus": sum(x < -1e-9 for x in ecarts), "paires": len(ecarts)}
    activite = {}
    for b in bras:
        if not b.startswith("27"):
            continue
        compte, decisions, pilotes = defaultdict(int), 0, defaultdict(int)
        for e in episodes:
            if e["bras"] != b:
                continue
            decisions += e["decisions"]
            for cle, valeur in e["stats"]["statistiques"].items():
                if isinstance(valeur, (int, float)):
                    compte[cle] += valeur
            for cle, valeur in ((e["stats"].get("pilotage") or {}).get("compte") or {}).items():
                pilotes[cle] += valeur
        activite[b] = {
            "decisions": decisions,
            "part_pilote": compte["pas_pilote27"]/decisions if decisions else None,
            "part_delegue": compte["pas_delegue27"]/decisions if decisions else None,
            "controleurs": {"recus": compte["pilotes_recus27"], "lances": compte["pilotes_lances27"], **dict(pilotes)},
            "bouclier_vetos": compte["bouclier_vetos27"],
            "coach": {k: compte[k] for k in ("coach27_reponses", "coach27_erreurs", "coach27_perimes",
                                             "coach27_replis", "coach27_coupes", "audits27", "notes_echec27")},
            "tours": {k: compte[k] for k in ("tours27", "coups_tour27", "tours_refuses27")},
            "conseils": {"joues": compte["conseils_joues27"]},
            "grille": {k: compte[k] for k in ("grille_essais27", "grille_trames27", "grille_remises27",
                                              "grille_rendues27")},
            "episodes_delegues": [e["jeu"] for e in episodes if e["bras"] == b
                                  and e["stats"]["statistiques"].get("grille_remises27")],
            "episodes_pilotes": [e["jeu"] for e in episodes if e["bras"] == b
                                 and e["stats"]["statistiques"].get("pas_pilote27")]}
    genres = {}
    specs = json.loads((dossier/"jeux.json").read_bytes()) if (dossier/"jeux.json").is_file() else {}
    for b in bras:
        par_genre = defaultdict(list)
        for j in communs:
            par_genre[(specs.get(j) or {}).get("genre", "?")].append(scores[b][j])
        genres[b] = {g: fmean(v) for g, v in sorted(par_genre.items())}
    return {"revision": duel.get("revision"), "bras": bras, "jeux": jeux, "jeux_notes": communs, "resume": resume,
            "par_jeu": {j: {b: {"brut": bruts[b].get(j), "score": scores[b].get(j), "rapport": rapports[b].get(j)}
                            for b in bras} for j in jeux},
            "par_genre": genres, "duels": duels, "appels": appels(dossier), "activite": activite}


def imprimer(a):
    bras = a["bras"]
    print(f"{'jeu':26}"+"".join(f"{b:>30}" for b in bras))
    for jeu, ligne in a["par_jeu"].items():
        cases = []
        for b in bras:
            x = ligne[b]
            score = "   -  " if x["score"] is None else f"{x['score']:.3f}"
            rapport = "" if x["rapport"] is None else f" (x{x['rapport']:.2f})"
            cases.append(f"{x['brut']!s:>10} {score}{rapport:>9}")
        print(f"{jeu:26}"+"".join(f"{c:>30}" for c in cases))
    for b in bras:
        r = a["resume"][b]
        print(f"{b}: score moyen {r['score_moyen']}, rapport moyen {r['rapport_moyen']}, a zero {r['jeux_a_zero']}, "
              f"au plafond {r['jeux_au_plafond']}, refus {r['refus']}, exceptions {r['exceptions']}")
    for nom, d in a["duels"].items():
        print(nom, d)
    print("par genre", json.dumps(a["par_genre"], ensure_ascii=False))
    for b, roles in a["appels"].items():
        for role, x in roles.items():
            print(f"appels {b} {role}: {x}")
    for b, x in a["activite"].items():
        print(f"activite {b}: {json.dumps(x, ensure_ascii=False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--reference")
    args = parser.parse_args()
    analyse = analyser(args.dossier, args.reference)
    (args.dossier/"analyse27.json").write_text(json.dumps(analyse, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    imprimer(analyse)
