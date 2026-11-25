"""Banc privé GGA sur les jeux publics, sans données cachées."""
import gc
import importlib.util
import subprocess
import time
from statistics import fmean
from threading import Event, Thread

import numpy as np


def quantiles10(v):
    return dict(zip(("p50","p95","p99"), map(float, np.quantile(v,(.50,.95,.99))))) if v else {}


def vram10():
    try:
        o = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
        return int(o.splitlines()[0]) / 1024
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def echantillonner_vram10(arret, mesures):
    while not arret.is_set():
        if (usage := vram10()) is not None:
            mesures.append(usage)
        arret.wait(.5)


def essai_public10(spec, backend, secondes=24):
    from gga.game import Game
    debut = time.perf_counter()
    game = Game(spec.id)
    agent = AgentPhase10(backend)
    refus, frames, activite, pointe = 0, 0, 0, None
    fenetres = 0
    pic = vram10()
    try:
        game.initialize({"minutes": secondes/60, "wall_s": secondes+70})
        outils = game.tools()
        while not game.is_terminal():
            o = game.get_observation()
            if game.is_terminal() or o.info.get("remaining_s") == 0:
                break
            cle = tuple(o.held.get("pointer") or ())
            action_physique = bool(o.held.get("keys") or o.held.get("buttons") or (pointe is not None and cle != pointe))
            pointe = cle
            activite += action_physique
            frames += 1
            if o.last_action.get("ok") is False:
                refus += 1
            a = agent.step(o,outils)
            if o.program_left_s > 0:
                fenetres += 1
            game.handle_tool(a.tool,a.params)
        score=game.get_score()
    finally:
        game.stop()
        agent.executant.shutdown(wait=True,cancel_futures=True)
    if (memoire := vram10()) is not None:
        pic = max(pic or 0, memoire)
    return {"jeu":spec.id,"secondes_budget":secondes,"duree_murale":time.perf_counter()-debut,
            "score_sdk":score,"decisions_observees":frames,"observations_entree_active":activite,
            "fenetres_programme_actif":fenetres,"refus_sdk":refus,"pic_systeme_echantillonne_gio":pic,
            "compteurs":dict(agent.statistiques),"latences_ms":list(agent.latences_inference_ms),
            "step_ms":list(agent.latences_step_ms),"age_ms":list(agent.ages_ms),
            "age_application_ms":list(agent.ages_application_ms),
            "reponses_invalides":list(agent.reponses_invalides),"erreurs_vlm":list(agent.erreurs_vlm)}


def banc_public10():
    import torch
    from gga.spec import load_games
    chemin = Path("/kaggle/working/phase10-gpu.json")
    preuves={"gpu":torch.cuda.get_device_name(0),"kaggle_public":True,
             "runtime_installe":{n:importlib.util.find_spec(n) is not None for n in ("sglang","vllm","transformers")},
             "moteurs":{}}
    def sauvegarder():
        chemin.write_text(json.dumps(preuves,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for nom,variation in MODELES_BANC10:
        t0=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            backend=GemmaVLM10(modele_monte10(variation)) if variation else charger_backend10()
        except (ImportError,RuntimeError,OSError,ValueError,TypeError) as e:
            preuves["moteurs"][nom]={"erreur_charge":str(e)[:600]}
            sauvegarder()
            print(nom,"erreur_charge",str(e)[:600],flush=True)
            continue
        temps = time.perf_counter()-t0
        mesures={"charge_backend_s":temps,"temps_depuis_notebook_s":time.perf_counter()-debut_demarrage,
                 "vram_apres_charge_gio":vram10(), "episodes":[]}
        preuves["moteurs"][nom]=mesures
        arret = Event()
        usages = []
        sonde = Thread(target=echantillonner_vram10, args=(arret, usages), daemon=True)
        sonde.start()
        try:
            for spec in load_games().values():
                if not spec.published:
                    continue
                try:
                    cas=essai_public10(spec,backend)
                except Exception as e:
                    cas={"jeu":spec.id,"erreur":f"{type(e).__name__} {e}"[:500]}
                mesures["episodes"].append(cas)
                print(nom,spec.id,{k:v for k,v in cas.items() if not k.endswith("_ms")},flush=True)
                sauvegarder()
        finally:
            arret.set()
            sonde.join(timeout=2)
        mesures["vram_torch_pic_gio"]=torch.cuda.max_memory_reserved(0)/1024**3
        mesures["vram_systeme_pic_echantillonne_gio"]=max(usages, default=None)
        mesures["latence_inference_ms"]=quantiles10([x for e in mesures["episodes"] for x in e.get("latences_ms",[])])
        mesures["latence_step_ms"]=quantiles10([x for e in mesures["episodes"] for x in e.get("step_ms",[])])
        mesures["ages_ms"]=quantiles10([x for e in mesures["episodes"] for x in e.get("age_ms",[])])
        mesures["ages_application_ms"]=quantiles10([x for e in mesures["episodes"] for x in e.get("age_application_ms",[])])
        comptes=Counter()
        for e in mesures["episodes"]:
            comptes.update(e.get("compteurs",{}))
        mesures["totaux"]=dict(comptes)
        mesures["taux_macros_strictes_par_reponse"]=(
            comptes["macros_strictes"]/comptes["reponses"] if comptes["reponses"] else None)
        mesures["taux_entrees_actives"]=(
            sum(e.get("observations_entree_active",0) for e in mesures["episodes"])
            / max(1,sum(e.get("decisions_observees",0) for e in mesures["episodes"])))
        sauvegarder()
        del backend
        gc.collect()
        torch.cuda.empty_cache()
    print("Phase 10 banc terminé",flush=True)


banc_public10()
