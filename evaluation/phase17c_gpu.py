"""Phase 17C paired GPU benchmark: corrected candidate against the frozen 14B-27B witness."""
from __future__ import annotations

import json
import re
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from evaluation.phase14_banc import banc14
from evaluation.phase15b_gpu import acteur15b, parallele15b, ram15b
from evaluation.phase16a_gpu import gates16
from evaluation.phase17_gpu import INSTRUMENTATION17
from outils.phase14_gpu import inkling14


GRAINES17C = (18997, 61073)
JEUX17C = ("asteroid_capitalist", "blarglike", "cavebots", "off_line")
INKLING_HEALTH17C = 360
RAISONNEMENT17C = 256
MTP17C = (("mtp3", 3, [1, 2, 4], ({}, 260)),)
REFERENCE_11C17C = {"moyenne_4_jeux": .3644, "moyenne_3_hors_off_line": .1526}
CIBLES17C = {"moyenne_4_jeux": .42, "moyenne_3_hors_off_line": .20, "cavebots": .320}
CRASH17C = re.compile(r"ListComp|Try|Lambda|Unpacking|Expected one to four|Identity checks|list", re.I)
INSTRUMENTATION17C = INSTRUMENTATION17.replace(
    "evotest17=list(self.revision17.events))",
    "evotest17=list(self.revision17.events),essais17c=list(getattr(self,'essais17c',())))")


@contextmanager
def architecte17c(pins, sortie, moteur=inkling14):
    """Start Inkling with the longer health delay. A failed start leaves a clean VLM-only run."""
    with ExitStack() as pile:
        try:
            valeur = pile.enter_context(moteur(pins, sortie, raisonner=RAISONNEMENT17C, delai=INKLING_HEALTH17C))
        except Exception as exc:
            valeur = (None, {"erreur": f"{type(exc).__name__}: {exc}", "mode": "vlm_seul"})
        yield valeur


@contextmanager
def acteur17c(racine, sortie):
    """Actor engine with prefix caching explicitly disabled. An engine refusing the switch starts without it."""
    with ExitStack() as pile:
        try:
            moteur = pile.enter_context(acteur15b(racine, sortie, configurations=MTP17C, cache_prefixe=False))
            moteur["prefix_switch"] = "--no-enable-prefix-caching"
        except RuntimeError as exc:
            moteur = pile.enter_context(acteur15b(racine, sortie, configurations=MTP17C, cache_prefixe=None))
            moteur["prefix_switch"] = f"refused: {exc}"[:200]
        journal = (Path(sortie)/f"phase15a-vllm-{moteur['mode']}.log").read_text(errors="replace")
        moteur.update(cuda_graph_confirmed="Graph capturing finished" in journal,
                      cuda_graph_sizes=MTP17C[0][2], prefix_caching="enable_prefix_caching=True" in journal)
        yield moteur


def gates17c(rapport, *, phase="17c"):
    """Technical readiness, the zero-defect audit read from live counters, and the competitive targets."""
    base = gates16(rapport, phase=phase, coach_zero=True)
    live = rapport["live"]
    comparaison = live["comparaison"]
    episodes = [e for e in live["episodes"] if e["bras"] == phase]
    graines = tuple(live["graines"])
    attendus = {(jeu, graine) for jeu in JEUX17C for graine in graines}
    complet = bool(comparaison.get("complet") and {(e["jeu"], e["graine"]) for e in episodes} == attendus)
    stats = [e.get("stats", {}) for e in episodes]
    compteurs = [s.get("compteurs", {}) for s in stats]
    essais = [x for s in stats for x in s.get("essais17c", ())]
    macros = {jeu: sum(s.get("autopilot_macros", 0) for e, s in zip(episodes, stats) if e["jeu"] == jeu)
              for jeu in JEUX17C}
    moteur = rapport["acteur"]
    zero = {
        "reveils_budget": sum(r == "budget" for s in stats for r in s.get("reveils16", ())),
        "crashs_syntaxe_ou_contrat": sum(bool(CRASH17C.search(x.get("diagnostic", ""))) for x in essais),
        "veto_clic": sum(c.get("veto_clic14b", 0) for c in compteurs),
        "double_playbook": sum(c.get("prompt_double17c", 0) for c in compteurs),
        "erreurs_coach": base["coach_erreurs"],
        "refus_sdk": sum(e.get("refus_sdk", 0) for e in live["episodes"]) + sum(c.get("refus", 0) for c in compteurs),
        "episodes_en_erreur": sum(bool(e.get("erreur")) for e in live["episodes"]),
    }
    preuves = {
        "macros_strictes": base["strictes"],
        "cuda_graph_1_2_4": bool(moteur.get("cuda_graph_confirmed")) and moteur.get("cuda_graph_sizes") == [1, 2, 4],
        "prefix_caching_retire": not moteur.get("prefix_caching"),
        "inkling_disponible": "erreur" not in (rapport.get("architecte") or {"erreur": "absent"}),
        "autopilot_macros": macros,
        "reveils": sorted({r for s in stats for r in s.get("reveils16", ())}),
        "essais": len(essais), "essais_valides": sum(bool(x.get("valide")) for x in essais),
    }
    technique = {"complet": complet, "boot": rapport["boot_dual_s"] < 420,
                 "ram": rapport["ram_apres_gio"] is not None and rapport["ram_apres_gio"] < 110,
                 "vram": moteur["pic_vram_mio"]/1024 < 88, "zero_defaut": not any(zero.values()),
                 "macros_strictes": base["strictes"] >= 1., "cuda_graph": preuves["cuda_graph_1_2_4"],
                 "inkling": preuves["inkling_disponible"], "autopilot_blarglike": macros["blarglike"] > 0}
    competitif, gagnes = {}, []
    if complet:
        jeux = comparaison["par_jeu"]

        def bas(cle, bras=phase):
            return comparaison[cle]["bornes"][bras][0]

        gagnes = [jeu for jeu, s in jeux.items() if s["bornes"][phase][0] >= s["bornes"]["14b-27b"][0]]
        quatre, trois = bas("moyenne_4_jeux"), bas("moyenne_3_jeux_hors_offline")
        competitif = {
            "moyenne_4_jeux": quatre >= CIBLES17C["moyenne_4_jeux"],
            "moyenne_3_hors_off_line": trois >= CIBLES17C["moyenne_3_hors_off_line"],
            "bat_11c": quatre > REFERENCE_11C17C["moyenne_4_jeux"] and trois > REFERENCE_11C17C["moyenne_3_hors_off_line"],
            "trois_jeux_sur_quatre": len(gagnes) >= 3,
            "cavebots": jeux["cavebots"]["bornes"][phase][0] >= CIBLES17C["cavebots"],
            "blarglike": jeux["blarglike"]["bornes"][phase][0] > 0.,
        }
    return {**base, "technique": technique, "zero_defauts": zero, "preuves": preuves, "competitif": competitif,
            "jeux_au_moins_egaux": gagnes, "cibles": CIBLES17C, "reference_11c": REFERENCE_11C17C,
            "succes": bool(complet and all(technique.values()) and competitif and all(competitif.values())),
            "seuil_envoi": False}


def campagne17c(revision, hashes, codes, pins, sortie, nature, origine, graines=GRAINES17C, *, phase="17c"):
    sortie = Path(sortie)
    racine = Path("/kaggle/input")
    etat = {"revision": revision, "hashes": hashes, "nature": nature, "graines": list(graines),
            "moteur_cible": {"mtp": 3, "cudagraph_capture_sizes": MTP17C[0][2], "delai_acteur_s": MTP17C[0][3][1],
                             "delai_inkling_s": INKLING_HEALTH17C, "reasoning_budget": RAISONNEMENT17C,
                             "prefix_caching": False}}
    fichier = sortie/f"phase{phase}-rapport-final.json"

    def ecrire():
        fichier.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf8")

    ecrire()
    try:
        with parallele15b(architecte17c(pins, sortie), acteur17c(racine, sortie)) as ((_, ink), acteur):
            etat.update(architecte=ink, acteur=acteur, boot_dual_s=time.monotonic()-origine, ram_apres_gio=ram15b())
            print(json.dumps({"boot_dual_s": etat["boot_dual_s"], "ram_apres_gio": etat["ram_apres_gio"],
                              "vram": acteur["vram"], "architecte": {k: v for k, v in ink.items() if k != "fichiers"}},
                             ensure_ascii=False), flush=True)
            ecrire()
            if nature == "qualification":
                from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
                (sortie/"agent.py").write_text(codes[phase], encoding="utf8")
                serveur = GGAInferenceServer()
                etat["serveur_pret_s"] = time.monotonic()-origine
                serveur.run()
                etat["parquet"] = (sortie/"submission.parquet").is_file()
            else:
                bras = ("14b-27b", phase)
                traces = tuple((b, jeu, graine) for b in bras for graine in graines for jeu in JEUX17C)
                etat["live"] = banc14(codes, sortie, graines=tuple(graines), bras=bras, prefixe=f"phase{phase}-live",
                                      traces=traces, instrumentation=INSTRUMENTATION17C)
                etat["seuils"] = gates17c(etat, phase=phase)
                print(json.dumps(etat["seuils"], ensure_ascii=False), flush=True)
    except Exception as exc:
        etat["erreur"] = f"{type(exc).__name__}: {exc}"
        print(etat["erreur"], flush=True)
        raise
    finally:
        ecrire()
    return etat
