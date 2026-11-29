"""Phase 18 paired GPU benchmark: the single-actor candidate against the frozen 11C witness on one server."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from statistics import median

from evaluation.phase14_banc import banc14
from evaluation.phase18_sonde import SGLangSonde18, Surveillance18, centiles18


GRAINES18 = (18997, 61073)
JEUX18 = ("asteroid_capitalist", "blarglike", "cavebots", "off_line")
TEMOIN18 = "11c"
REFERENCE_11C18 = {"moyenne_4_jeux": .3644, "moyenne_3_hors_off_line": .1526, "kaggle_public": .132}
CIBLES18 = {"moyenne_4_jeux": .42, "moyenne_3_hors_off_line": .20, "off_line": .90, "cavebots": .32,
            "asteroid_capitalist": .18}
LIMITES18 = {"age_sdk_p50_ms": 320, "boot_s": 560, "ram_gio": 125, "vram_gio": 92}
INSTRUMENTATION18 = '''
class Agent(Agent):
    def step(self, obs, tools):
        a = super().step(obs, tools)
        stats = a.meta.get("banc_phase13")
        if stats is not None and hasattr(self, "regime18"):
            regime = self.regime18
            stats["phase18"] = {
                "ages_sdk_ms": list(self.ages_application_sdk_ms), "plan_ms": list(self.latences_inference_ms),
                "cote": regime.cote if regime else None, "bascules": regime.bascules if regime else 0,
                "discret": self.discret18.actif, "etat": self.etat_semantique, "notes": dict(self.notes18),
                "start_macro": list(self.start_macro18 or ()), "journal": self.journal18.texte(),
                "coach": [list(x) for x in self.historique18]}
        return a
'''


def mesures18(episodes):
    """Pooled live measures of the candidate arm, read from the per-episode counters and streams."""
    stats = [e.get("stats", {}) for e in episodes]
    compteurs = [s.get("compteurs", {}) for s in stats]
    flux = [m for s in stats for m in s.get("sse14", ())]
    ages = [v for s in stats for v in s.get("phase18", {}).get("ages_sdk_ms", ())]
    prompt = sum(m.get("tokens_prompt", 0) or 0 for m in flux)

    def somme(nom):
        return sum(c.get(nom, 0) for c in compteurs)

    par_jeu = {}
    for episode, s in zip(episodes, stats):
        detail = s.get("phase18", {})
        par_jeu.setdefault(episode["jeu"], []).append({
            "graine": episode["graine"], "age_sdk_p50_ms": median(detail["ages_sdk_ms"]) if detail.get("ages_sdk_ms") else None,
            "plan_ms": centiles18(detail.get("plan_ms", ())), "cote": detail.get("cote"), "discret": detail.get("discret"),
            "etat": detail.get("etat"), "bascules": detail.get("bascules"),
            "demandes_par_cote": {c: s.get("compteurs", {}).get(f"demandes_{c}", 0) for c in (576, 768, 1024)}})
    return {
        "reponses": somme("reponses"), "macros_strictes": somme("macros_strictes"),
        "fraction_strictes": somme("macros_strictes")/max(1, somme("reponses")),
        "refus": somme("refus")+sum(e.get("refus_sdk", 0) for e in episodes),
        "erreurs_inference": somme("erreurs_inference"), "coach_erreurs": somme("coach_erreurs"),
        "coach_reponses": somme("coach_reponses"), "coach_appliques": somme("coach_appliques"),
        "tronquees": somme("acteur_tronques")+somme("coach_tronques"),
        "attentes_depassees": somme("attentes_depassees18"), "plans_synchrones": somme("plans_synchrones18"),
        "conseils_perimes": somme("conseils_perimes"), "veto_clic": somme("veto_clic18"),
        "zones_bloquees": somme("zones_bloquees18"), "taps": somme("taps18"), "loop_alert": somme("loop_alert18"),
        "start_macro": somme("start_macro18"), "relances": somme("relances_macro18")+somme("relances_brief13b"),
        "unstick": somme("unstick18"), "game_over_local": somme("game_over_local18"),
        "stagnations": somme("stagnations18"),
        "age_sdk_ms": centiles18(ages), "plan_ms": centiles18([m.get("plan_ms") for m in flux]),
        "premier_token_ms": centiles18([m.get("premier_token_ms") for m in flux]),
        "complet_ms": centiles18([m.get("complet_ms") for m in flux]),
        "coach_ms": centiles18([v for s in stats for v in s.get("coach_ms", ())]),
        "fraction_cache": sum(m.get("tokens_cache", 0) or 0 for m in flux)/prompt if prompt else None,
        "erreurs_flux": sum(1 for m in flux if m.get("erreur")), "par_jeu": par_jeu}


def gates18(rapport, *, phase="18"):
    """Technical limits, live counters and the competitive targets against the paired 11C witness."""
    live = rapport["live"]
    comparaison = live["comparaison"]
    episodes = [e for e in live["episodes"] if e["bras"] == phase]
    attendus = {(jeu, graine) for jeu in JEUX18 for graine in live["graines"]}
    complet = bool(comparaison.get("complet") and {(e["jeu"], e["graine"]) for e in episodes} == attendus)
    mesures = mesures18(episodes)
    moteur = rapport["moteur"]
    age = mesures["age_sdk_ms"]["p50"]
    technique = {
        "complet": complet, "boot": rapport["boot_s"] < LIMITES18["boot_s"],
        "ram": moteur["pics"]["ram_anon_gio"] < LIMITES18["ram_gio"] and rapport["ram_apres_gio"] < LIMITES18["ram_gio"],
        "vram": moteur["pics"]["vram_gio"] < LIMITES18["vram_gio"],
        "age_sdk": age is not None and age <= LIMITES18["age_sdk_p50_ms"],
        "refus": mesures["refus"] == 0, "macros_strictes": mesures["reponses"] > 0 and mesures["fraction_strictes"] >= 1.,
        "coach": mesures["coach_erreurs"] == 0 and mesures["coach_reponses"] > 0, "troncatures": mesures["tronquees"] == 0,
        "episodes_sans_erreur": not any(e.get("erreur") for e in live["episodes"])}
    competitif, gagnes = {}, []
    if complet:
        jeux = comparaison["par_jeu"]

        def bas(cle, bras=phase):
            return comparaison[cle]["bornes"][bras][0]

        gagnes = [jeu for jeu, s in jeux.items() if s["bornes"][phase][0] >= s["bornes"][TEMOIN18][0]]
        quatre, trois = bas("moyenne_4_jeux"), bas("moyenne_3_jeux_hors_offline")
        competitif = {
            "moyenne_4_jeux": quatre >= CIBLES18["moyenne_4_jeux"],
            "moyenne_3_hors_off_line": trois >= CIBLES18["moyenne_3_hors_off_line"],
            "bat_temoin_apparie": quatre > bas("moyenne_4_jeux", TEMOIN18),
            "trois_jeux_sur_quatre": len(gagnes) >= 3,
            "off_line": jeux["off_line"]["bornes"][phase][0] >= CIBLES18["off_line"],
            "cavebots": jeux["cavebots"]["bornes"][phase][0] >= CIBLES18["cavebots"],
            "asteroid_capitalist": jeux["asteroid_capitalist"]["bornes"][phase][0] >= CIBLES18["asteroid_capitalist"],
            "blarglike": jeux["blarglike"]["bornes"][phase][0] > 0.}
    return {"technique": technique, "competitif": competitif, "jeux_au_moins_egaux": gagnes, "mesures": mesures,
            "cibles": CIBLES18, "limites": LIMITES18, "reference_11c": REFERENCE_11C18,
            "succes": bool(complet and all(technique.values()) and competitif and all(competitif.values())),
            "seuil_envoi": False}


def campagne18(revision, hashes, codes, moteur, sortie, nature, origine, graines=GRAINES18, *, phase="18",
               delai_moteur=760):
    """Boot the single engine, then play the paired benchmark or serve the qualification gateway."""
    sortie = Path(sortie)
    etat = {"revision": revision, "hashes": hashes, "nature": nature, "graines": list(graines),
            "moteur": {"config": moteur}}
    fichier = sortie/f"phase{phase}-rapport-final.json"

    def ecrire():
        fichier.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf8")

    ecrire()
    serveur = SGLangSonde18(moteur, delai=delai_moteur)
    try:
        with Surveillance18() as suivi:
            serveur.demarrer()
            os.environ["GGA_PHASE11_BACKEND"] = "sglang"
            etat["moteur"].update(demarrage_s=serveur.demarrage_s, mode=serveur.mode_actif, ram=serveur.ram13)
            etat.update(boot_s=time.monotonic()-origine,
                        ram_apres_gio=serveur.ram13.get("apres", {}).get("memory.current"))
            print(json.dumps({"boot_s": etat["boot_s"], "mode": serveur.mode_actif,
                              "ram_apres_gio": etat["ram_apres_gio"]}), flush=True)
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
                                          traces=traces, instrumentation=INSTRUMENTATION18)
            finally:
                etat["moteur"]["pics"] = dict(suivi.pics)
        if nature != "qualification":
            etat["seuils"] = gates18(etat, phase=phase)
            print(json.dumps({k: v for k, v in etat["seuils"].items() if k != "mesures"}, ensure_ascii=False), flush=True)
    except Exception as exc:
        etat["erreur"] = f"{type(exc).__name__}: {exc}"
        print(etat["erreur"], flush=True)
        raise
    finally:
        serveur.arreter()
        ecrire()
    return etat
