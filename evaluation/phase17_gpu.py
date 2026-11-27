"""Offline Phase 17 replay, benchmark, and technical/calibration gates."""
from __future__ import annotations

import json
from contextlib import contextmanager

from agent.phase17 import Architecte17, executed_direction17, synthese17
from agent.protocole import Action
from evaluation.phase15b_gpu import acteur15b
from evaluation.phase16a_gpu import INSTRUMENTATION16, campagne16, gates16, replays16


MTP17=(("mtp3",3,[1,2,4]),)
DFLASH17="dangkhoa2016/z-lab-qwen3-8-27b-dflash2"


def dflash_config17(root):
    candidates=tuple(path for path in root.rglob("config.json") if "dflash2" in str(path).casefold())
    for path in candidates:
        meta=json.loads(path.read_bytes())
        if "DFlash2DraftModel" not in meta.get("architectures",()):
            continue
        target=next(root.rglob("Qwen3.8-27B-NVFP4/model.safetensors"))
        # Inspect the safetensors header only. The language head must be unquantized.
        with target.open("rb") as file:
            size=int.from_bytes(file.read(8),"little")
            if not 0<size<=32*2**20:
                return None,"Invalid target safetensors header"
            header=json.loads(file.read(size))
        heads=[value for key,value in header.items() if key.endswith("lm_head.weight")]
        if any(x.get("dtype") not in ("BF16","F16","F32") for x in heads):
            return None,"DFlash2 needs an unquantized target language head"
        block=meta.get("dflash_config",{}).get("block_size",meta.get("block_size",8))
        if not isinstance(block,int) or not 2<=block<=32:
            return None,"Unsupported DFlash2 block size"
        tokens=block-1
        return ("dflash2",tokens,[1,2,4,block],
                ({"method":"dflash","model":str(path.parent)},55)),None
    return None,"DFlash2 checkpoint unavailable in mounted Kaggle models"


@contextmanager
def acteur17(root,sortie,*,speculator="auto"):
    exclusion=None
    options=MTP17
    if speculator!="mtp3":
        try:
            alternative,exclusion=dflash_config17(root)
            if alternative is not None:
                options=(alternative,*MTP17)
        except (OSError,ValueError,TypeError,KeyError,StopIteration) as exc:
            exclusion=f"DFlash2 offline preflight: {type(exc).__name__}"
    with acteur15b(root,sortie,configurations=options) as engine:
        if speculator!="auto" and engine["mode"]!=speculator:
            raise RuntimeError("Qualification must use the exact speculator measured in the paired benchmark")
        log=sortie/f"phase15a-vllm-{engine['mode']}.log"
        engine.update(cuda_graph_confirmed="Graph capturing finished" in log.read_text(errors="replace"),
                      dflash2_exclusion=exclusion)
        yield engine


def trace_direction17(prior,current):
    emitted=prior.get("action") or {}
    applied=current.get("action") or {}
    return executed_direction17((applied.get("held") or {}).get("keys"),
        {"ok":applied.get("sdk"),"tool":emitted.get("tool")},
        Action(emitted.get("tool","skip"),emitted.get("params") or {}))


def replays17(root):
    return replays16(root,architect=Architecte17,synthesis=synthese17,decode=trace_direction17)


def gates17(report, *, phase="17", coach_zero=False, global_min=.315, global_matches=0):
    """Preserve conservative score bounds and separate calibration from technical readiness."""
    base=gates16(report,phase=phase,coach_zero=coach_zero)
    comparison=report["live"]["comparaison"]
    episodes=[e for e in report["live"]["episodes"] if e["bras"]==phase]
    matches={(e["jeu"],e["graine"]) for e in episodes}
    expected={(jeu,graine) for jeu in ("asteroid_capitalist","blarglike","cavebots","off_line")
              for graine in (18997,61073)}
    complet=bool(comparison.get("complet") and len(episodes)==8 and matches==expected)
    tech=dict(complet=complet,boot=report["boot_dual_s"]<360,
              ram=report["ram_apres_gio"] is not None and report["ram_apres_gio"]<110,
              vram=report["acteur"]["pic_vram_mio"]/1024<88,sdk=base["technique"]["sdk"],
              macros=base["strictes"]>=.95)
    if coach_zero:
        tech["coach"]=base["coach_erreurs"]==0
    check={}
    equal_or_better=[]
    if complet:
        per_game=comparison["par_jeu"]
        equal_or_better=[game for game,scores in per_game.items()
                         if scores["bornes"][phase][0]>=scores["bornes"]["14b-27b"][0]]
        hors=comparison["moyenne_3_jeux_hors_offline"]["bornes"][phase][0]
        overall=comparison["moyenne_4_jeux"]["bornes"][phase][0]
        offline=per_game["off_line"]["bornes"][phase][0]
        check={"A_hors_off_line":hors>=.153,"B_global":overall>=global_min and len(equal_or_better)>=global_matches,
               "C_etalonnage":len(equal_or_better)>=2 and hors>=.130 and offline>=.50}
    return {**base,"technique":tech,"competitif":check,"jeux_au_moins_egaux":equal_or_better,
            "seuil_envoi":all(tech.values()) and any(check.values())}


INSTRUMENTATION17=INSTRUMENTATION16.replace("syntheses16=self.synth_count16)",
    "syntheses16=self.synth_count16,evotest17=list(self.revision17.events))")


def campagne17(revision,hashes,codes,pins,sortie,nature,origine,speculator="auto"):
    return campagne16(revision,hashes,codes,pins,sortie,nature,origine,phase="17",
        moteur=lambda root,path:acteur17(root,path,speculator=speculator),
        replay=replays17,gates=gates17,instrumentation=INSTRUMENTATION17)

