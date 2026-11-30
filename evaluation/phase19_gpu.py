"""Phase 19 paired GPU benchmark: the candidate against the frozen 11C witness, with uncapped measures."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from evaluation.phase14_banc import banc14
from evaluation.phase18_gpu import INSTRUMENTATION18, JEUX18, TEMOIN18, mesures18
from evaluation.phase18_sonde import Surveillance18, centiles18
from evaluation.phase19_sonde import SGLangSonde19


GRAINES19 = (18997, 61073)
REFERENCE_11C19 = {"moyenne_4_jeux": .3619, "kaggle_public": .132}
CIBLES19 = {"asteroid_capitalist": .18, "off_line": 1.0}
LIMITES19 = {"boot_s": 540, "ram_gio": 125, "vram_gio": 92}
BLOQUES19 = ("MENU", "GAME_OVER")
COMPTEURS19 = ("syntheses19", "pilotes_valides19", "pilote_decisions19", "rendus19", "retraits19", "vies19",
               "autopsies19", "retour_ouverture19", "depart_sans_mouvement19", "mouvement19", "acteur_abandonne19",
               "synthese_erreurs19", "syntheses_sans_pilote19", "requetes_architecte19", "ecriture_ms19",
               "vies_breves19", "relances_fin19", "reancrages19")
INSTRUMENTATION19 = INSTRUMENTATION18+'''
class Agent(Agent):
    def step(self, obs, tools):
        a = super().step(obs, tools)
        compte = self.__dict__.setdefault("etats_banc19", {})
        etat = str(getattr(self, "etat_semantique", None))
        compte[etat] = compte.get(etat, 0)+1
        stats = a.meta.get("banc_phase13")
        if stats is not None:
            stats["etats_banc19"] = dict(compte)
            if hasattr(self, "bilan19"):
                stats["phase19"] = self.bilan19()
        return a
'''


def bloque19(episode):
    """Share of the decisions taken while the agent itself read a menu or a game-over screen."""
    etats = episode.get("stats", {}).get("etats_banc19") or {}
    total = sum(etats.values())
    return sum(etats.get(e, 0) for e in BLOQUES19)/total if total else None


def bruts19(episodes, bras):
    """Uncapped raw scores and blocked time per game and arm, seed by seed."""
    resultat = {}
    for e in episodes:
        if e.get("bras") != bras:
            continue
        score = e.get("score_local") or {}
        resultat.setdefault(e["jeu"], []).append({
            "graine": e["graine"], "brut": score.get("raw"), "normalise": score.get("normalized"),
            "metrique": score.get("metric"), "bloque": bloque19(e), "erreur": e.get("erreur")})
    return resultat


def mesures19(episodes):
    mesures = mesures18(episodes)
    compteurs = [e.get("stats", {}).get("compteurs", {}) for e in episodes]
    mesures["phase19"] = {nom: sum(c.get(nom, 0) for c in compteurs) for nom in COMPTEURS19}
    details = [e.get("stats", {}).get("phase19", {}) for e in episodes]
    mesures["phase19"]["raisons"] = [r for d in details for r in d.get("raisons", ())][:40]
    mesures["phase19"]["essais"] = [x for d in details for x in d.get("essais", ())][:24]
    mesures["phase19"]["vies_acteur"] = [v for d in details for v in d.get("vies_acteur", ())]
    mesures["phase19"]["vies_pilote"] = [v for d in details for v in d.get("vies_pilote", ())]
    mesures["phase19"]["pilote_ms_p50"] = centiles18([d.get("pilote_ms_p50") for d in details])
    return mesures


def gates19(rapport, *, phase="19"):
    """Technical limits, paired lower bounds against 11C and the evidence of a measured rupture."""
    live = rapport["live"]
    comparaison = live["comparaison"]
    episodes = [e for e in live["episodes"] if e["bras"] == phase]
    attendus = {(jeu, graine) for jeu in JEUX18 for graine in live["graines"]}
    complet = bool(comparaison.get("complet") and {(e["jeu"], e["graine"]) for e in episodes} == attendus)
    mesures = mesures19(episodes)
    moteur = rapport["moteur"]
    technique = {
        "complet": complet, "boot": rapport["boot_s"] < LIMITES19["boot_s"],
        "ram": moteur["pics"]["ram_anon_gio"] < LIMITES19["ram_gio"],
        "vram": moteur["pics"]["vram_gio"] < LIMITES19["vram_gio"],
        "refus": mesures["refus"] == 0, "macros_strictes": mesures["reponses"] > 0 and mesures["fraction_strictes"] >= 1.,
        "coach": mesures["coach_erreurs"] == 0 and mesures["coach_reponses"] > 0,
        "episodes_sans_erreur": not any(e.get("erreur") for e in live["episodes"])}
    p19 = mesures["phase19"]
    age = mesures["age_sdk_ms"]["p50"]
    rupture = {"age_sdk_200ms": age is not None and age <= 200,
               "controleur_joue": p19["pilote_decisions19"] > 0 and p19["pilotes_valides19"] > 0,
               "retour_arriere_sain": p19["rendus19"]+p19["retraits19"] <= 2*max(1, p19["pilotes_valides19"])}
    competitif, gagnes = {}, []
    if complet:
        jeux = comparaison["par_jeu"]

        def bas(cle, bras=phase):
            return comparaison[cle]["bornes"][bras][0]

        gagnes = [jeu for jeu, s in jeux.items() if s["bornes"][phase][0] > s["bornes"][TEMOIN18][0]]
        competitif = {
            "trois_jeux_sur_quatre": len(gagnes) >= 3,
            "bat_temoin_moyenne": bas("moyenne_4_jeux") > bas("moyenne_4_jeux", TEMOIN18),
            "cavebots_ou_blarglike": any(j in gagnes for j in ("cavebots", "blarglike")),
            "asteroid_capitalist": jeux["asteroid_capitalist"]["bornes"][phase][0] >= CIBLES19["asteroid_capitalist"],
            "off_line": jeux["off_line"]["bornes"][phase][0] >= CIBLES19["off_line"]}
    succes = bool(complet and all(technique.values()) and competitif and all(competitif.values())
                  and (rupture["age_sdk_200ms"] or (rupture["controleur_joue"] and rupture["retour_arriere_sain"])))
    return {"technique": technique, "competitif": competitif, "rupture": rupture, "jeux_battus": gagnes,
            "mesures": mesures, "bruts": {b: bruts19(live["episodes"], b) for b in (TEMOIN18, phase)},
            "cibles": CIBLES19, "limites": LIMITES19, "reference_11c": REFERENCE_11C19, "succes": succes,
            "seuil_envoi": False}


def campagne19(revision, hashes, codes, moteur, sortie, nature, origine, graines=GRAINES19, *, phase="19",
               delai_moteur=760):
    """Boot the A19 engine, then play the paired benchmark or serve the qualification gateway."""
    sortie = Path(sortie)
    etat = {"revision": revision, "hashes": hashes, "nature": nature, "graines": list(graines),
            "moteur": {"config": moteur}}
    fichier = sortie/f"phase{phase}-rapport-final.json"

    def ecrire():
        fichier.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf8")

    ecrire()
    serveur = SGLangSonde19(moteur, delai=delai_moteur)
    try:
        with Surveillance18() as suivi:
            serveur.demarrer()
            os.environ["GGA_PHASE11_BACKEND"] = "sglang"
            etat["moteur"].update(demarrage_s=serveur.demarrage_s, mode=serveur.mode_actif, ram=serveur.ram13,
                                  carte_jetons=serveur.jetons19)
            etat.update(boot_s=time.monotonic()-origine,
                        ram_apres_gio=serveur.ram13.get("apres", {}).get("memory.current"))
            print(json.dumps({"boot_s": etat["boot_s"], "mode": serveur.mode_actif}), flush=True)
            ecrire()
            try:
                if nature == "qualification":
                    from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
                    (sortie/"agent.py").write_text(codes[phase], encoding="utf8")
                    passerelle = GGAInferenceServer()
                    etat["serveur_pret_s"] = time.monotonic()-origine
                    passerelle.run()
                    etat["parquet"] = (sortie/"submission.parquet").is_file()
                else:
                    bras = (TEMOIN18, phase)
                    traces = tuple((b, jeu, graine) for b in bras for graine in graines for jeu in JEUX18)
                    etat["live"] = banc14(codes, sortie, graines=tuple(graines), bras=bras, prefixe=f"phase{phase}-live",
                                          traces=traces, instrumentation=INSTRUMENTATION19)
            finally:
                etat["moteur"]["pics"] = dict(suivi.pics)
        if nature != "qualification":
            etat["seuils"] = gates19(etat, phase=phase)
            print(json.dumps({k: v for k, v in etat["seuils"].items() if k not in ("mesures", "bruts")},
                             ensure_ascii=False), flush=True)
    except Exception as exc:
        etat["erreur"] = f"{type(exc).__name__}: {exc}"
        print(etat["erreur"], flush=True)
        raise
    finally:
        serveur.arreter()
        ecrire()
    return etat
