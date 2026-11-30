"""Phase 20 GPU campaign: one engine boot, then every arm on one part of the extended benchmark."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from evaluation.banc_elargi20 import RACINE20, banc20, comparer20, mesures20, plan20
from evaluation.phase18_sonde import Surveillance18
from evaluation.phase19_gpu import INSTRUMENTATION19
from evaluation.phase19_sonde import SGLangSonde19


BRAS20 = ("11c", "p19c1", "p19c3")
LIMITES20 = {"boot_s": 540, "boot_dur_s": 900, "ram_gio": 125, "vram_gio": 92}


def bilan20(rapport, bras=BRAS20):
    """Per-arm technical measures and the paired comparison against the first arm."""
    live = rapport["live"]
    episodes = live["episodes"]
    return {"comparaison": live.get("comparaison") or comparer20(episodes, [tuple(p) for p in live["plan"]], bras),
            "mesures": {b: mesures20([e for e in episodes if e["bras"] == b]) for b in bras},
            "technique": {"boot": rapport.get("boot_s", 1e9) < LIMITES20["boot_s"],
                          "boot_dur": rapport.get("boot_s", 1e9) < LIMITES20["boot_dur_s"],
                          "vram": rapport["moteur"].get("pics", {}).get("vram_gio", 1e9) < LIMITES20["vram_gio"],
                          "episodes_sans_erreur": not any(e.get("erreur") for e in episodes)},
            "seuil_envoi": False}


def campagne20(revision, hashes, codes, moteur, sortie, volet, origine, *, bras=BRAS20, racine=RACINE20,
               delai_moteur=900):
    sortie = Path(sortie)
    plan = plan20(volet)
    etat = {"revision": revision, "hashes": hashes, "volet": volet, "plan": [list(p) for p in plan],
            "bras": list(bras), "moteur": {"config": moteur}}
    fichier = sortie/f"phase20-rapport-{volet}.json"

    def ecrire():
        fichier.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf8")

    ecrire()
    serveur = SGLangSonde19(moteur, delai=delai_moteur)
    try:
        with Surveillance18() as suivi:
            serveur.demarrer()
            os.environ["GGA_PHASE11_BACKEND"] = "sglang"
            etat["moteur"].update(demarrage_s=serveur.demarrage_s, mode=serveur.mode_actif, ram=serveur.ram13)
            etat["boot_s"] = time.monotonic()-origine
            print(json.dumps({"boot_s": etat["boot_s"], "mode": serveur.mode_actif}), flush=True)
            ecrire()
            try:
                etat["live"] = banc20(codes, sortie, plan, bras=bras, prefixe=f"phase20-{volet}",
                                      instrumentation=INSTRUMENTATION19, racine=racine)
            finally:
                etat["moteur"]["pics"] = dict(suivi.pics)
        etat["bilan"] = bilan20(etat, bras)
        print(json.dumps({"familles": etat["bilan"]["comparaison"]["familles"],
                          "technique": etat["bilan"]["technique"]}, ensure_ascii=False), flush=True)
    except Exception as exc:
        etat["erreur"] = f"{type(exc).__name__}: {exc}"
        print(etat["erreur"], flush=True)
        raise
    finally:
        serveur.arreter()
        ecrire()
    return etat
