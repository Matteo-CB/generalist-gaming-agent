"""Assemble the Phase 22 agent and offline notebooks. A20 is the default engine."""
from __future__ import annotations

import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import MOTEUR_A20, cellule_jeux20, preparer_banc20, preparer_qualification_agent20
from notebooks.generer_phase21 import preparer_qualification21


MODULES22 = ("agent/phase21.py", "agent/perception22.py", "agent/memoire22.py", "agent/phase22.py")
# A20 with 16 384 tokens of context instead of 8 192. The key-value cache grows with it: the VRAM peak has to be
# read on the first private run before any submission (92 GiB is the limit the benchmark enforces).
MOTEUR_A22 = {**MOTEUR_A20, "nom": "A22-w4a16-fp8ple-v253-frspec-contexte16k",
              "remplacer": {**MOTEUR_A20["remplacer"], "--context-length": ["16384"]}}
MOTEUR_SUR22 = MOTEUR_A20
VARIANTES22 = {"22": {}, "22-top": {}, "22-plus": {"preset": "22-plus"}, "22-avec-marques": {"marques": True}, "22-sans-marques": {"marques": False},
               "22-sans-sondage": {"sondage": False}, "22-sondage-historique": {"sondage_prudent": False},
               "22-sans-carte": {"carte": False}, "22-secours": {"secours_code": True},
               "22-sans-prefixe": {"prefixe": False}, "22-sans-reprises": {"redemarrages": False},
               "22-une-vue": {"deux_vues": False}, "22-sans-playbook": {"memoire_incrementale": False},
               "22-images-a22": {"images_a20": False}}

GPU_HEBDO22 = 30*3600
RESERVE22 = 6*3600
PHASE_MAX22 = 8640
QUALIF_MAX22 = 1080
BANC_MAX22 = 5400
SOUMISSIONS_MAX22 = 2


def budget_gpu22(restant_s, phase_utilisee_s, *, qualifications=(), bancs=(), soumissions=0,
                 soumissions_phase=0, bancs_phase=0, save_run_vert=False, aujourd_hui_interdit=False):
    """Fail closed on unknown balances or budgets. Does not launch anything."""
    durees = (*qualifications, *bancs)
    nombres = (restant_s, phase_utilisee_s, soumissions, soumissions_phase, bancs_phase, *durees)
    if any(type(x) is not int or x < 0 for x in nombres) or restant_s > GPU_HEBDO22:
        raise ValueError("Mesures de quota invalides ou inconnues")
    if aujourd_hui_interdit and (durees or soumissions):
        raise ValueError("Chantier sans consommation GPU ni soumission")
    if (len(bancs)+bancs_phase>1 or any(not 0<x<=QUALIF_MAX22 for x in qualifications)
            or any(not 0<x<=BANC_MAX22 for x in bancs)):
        raise ValueError("Au plus un banc de 1,5 h et 0,3 h par qualification")
    if phase_utilisee_s+sum(durees)>PHASE_MAX22 or restant_s-sum(durees)<RESERVE22:
        raise ValueError("Budget de phase ou plancher de réserve dépassé")
    if soumissions and (save_run_vert is not True or soumissions+soumissions_phase>SOUMISSIONS_MAX22):
        raise ValueError("Soumission sans Save & Run vert ou plafond de phase dépassé")
    return {"prevision_s":sum(durees),"reserve_apres_s":restant_s-sum(durees),
            "phase_max_s":PHASE_MAX22,"banc_max_s":BANC_MAX22,"qualif_max_s":QUALIF_MAX22,
            "quota_hebdo_s":GPU_HEBDO22,"plancher_reserve_s":RESERVE22,"soumissions_max":SOUMISSIONS_MAX22}


def code22(**options):
    """The Phase 22 agent on the harness's own Action; `options` are those of AgentPhase22."""
    code = "from gga.protocol import Action\n"+"".join(aplatir15b(RACINE11/m, ("agent.",)) for m in MODULES22)
    if options:
        code += (f"\n\nclass Agent(AgentPhase22):\n    def __init__(self, client=None):\n"
                 f"        super().__init__(client, **{dict(sorted(options.items()))!r})\n")
    else:
        code += "\nAgent = AgentPhase22\n"
    compile(code, "phase22-agent.py", "exec")
    return code


def preparer_qualification22(source, destination, revision, *, racine, moteur=MOTEUR_SUR22,
                             slug="gga-phase22-qualification", **options):
    """The private qualification notebook of the Phase 22 agent: the Phase 20 cells (weight prefetch), the
    gateway serving code22()."""
    return preparer_qualification_agent20(source, destination, revision, code22(**options), racine=racine,
                                          moteur=moteur, slug=slug, phase="22")


# This function is flattened into the offline bench. Nothing opens the GPU during generation.
def campagne_compacte22(revision, hashes, codes, moteur, sortie, origine):
    import os
    import time

    plan = [(jeu, graine, 120) for graine in GRAINES_INEDITS20 for jeu in JEUX_CORE22]
    bras = ("22-top", "22-plus")
    rapport = {"revision": revision, "hashes": hashes, "plan": plan, "moteur": moteur}
    chemin = Path(sortie)/"phase22-compact-rapport.json"
    serveur = SGLangSonde19(moteur, delai=760)
    try:
        with Surveillance18() as mesure:
            serveur.demarrer()
            rapport["boot_s"] = time.monotonic()-origine
            os.environ["GGA_PHASE11_BACKEND"] = "sglang"
            rapport["live"] = banc22(codes, sortie, plan, bras=bras, prefixe="phase22-compact",
                                     traces=False, instrumentation=INSTRUMENTATION19)
            rapport["pics"] = dict(mesure.pics)
            rapport["vram_sous_90_gio"] = rapport["pics"].get("vram_gio",float("inf")) < 90
    except Exception as exc:
        rapport["erreur"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        serveur.arreter()
        chemin.write_text(json.dumps(rapport,ensure_ascii=False,indent=2),encoding="utf8")
    return rapport


def preparer_banc_compact22(source, destination, revision, *, moteur=MOTEUR_SUR22, slug=None):
    """Generate an offline notebook with 36 paired episodes, restricted to M_core."""
    import ast
    import inspect

    slug = slug or f"gga-phase22-compact-{revision[:7]}"
    result = preparer_banc20(source,destination,revision,"inedits",{"22-top":code22(),"22-plus":code22(preset="22-plus")},
                             moteur=moteur,slug=slug)
    path = destination/(slug+".ipynb")
    nb = json.loads(path.read_bytes())
    cellule = nb["cells"][-1]
    avant,suffixe,appel = cellule["source"].rpartition("etat20 = campagne20(")
    assert suffixe
    call = ast.parse("campagne20("+appel).body[0].value
    args = ", ".join(ast.get_source_segment("campagne20("+appel,x) for x in
                     [*call.args[:5],call.args[6]])
    cellule["source"] = (avant+aplatir15b(RACINE11/"evaluation/banc_elargi22.py",("evaluation.",))
                        +"\n"+inspect.getsource(campagne_compacte22)
                        +f"\netat22 = campagne_compacte22({args})\n")
    compile(cellule["source"],slug,"exec")
    jeux, empreintes = cellule_jeux20(RACINE11/"evaluation/jeux_banc22")
    jeux["id"] = "phase22-jeux"
    jeux["source"] = jeux["source"].replace("/kaggle/working/jeux_banc20","/kaggle/working/jeux_banc22")
    nb["cells"].insert(-1,jeux)
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    result.update(volet="M_core",jeux_banc22=empreintes,timeout_gpu_s=BANC_MAX22)
    (destination/"empreintes.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return result


def preparer_livraison22(source, racine, destination, revision, revision21="2cf5d7d"):
    """Build the four local artifacts. A20 is the safe default until an independent VRAM measurement."""
    destination = Path(destination)
    courte = revision[:7]
    temoin = f"gga-phase21-qualif-{revision21}"
    candidat = f"gga-phase22-qualif-{courte}"
    preparer_qualification21(source,destination/temoin,revision21,racine=racine,slug=temoin)
    plus = f"gga-phase22-plus-qualif-{courte}"
    preparer_qualification22(source,destination/candidat,revision,racine=racine,slug=candidat)
    preparer_qualification22(source,destination/plus,revision,racine=racine,slug=plus,preset="22-plus")
    slug = f"gga-phase22-compact-{courte}"
    preparer_banc_compact22(source,destination/slug,revision,slug=slug)
    plan = budget_gpu22(GPU_HEBDO22,0,qualifications=(QUALIF_MAX22,)*3,bancs=(BANC_MAX22,))
    plan.update(disponible_a_partir="2026-12-05T01:00:00+01:00", qualification_temoin=temoin,
                qualification_candidat=candidat, qualification_plus=plus, banc=slug,
                bras_banc=["22-top","22-plus"], condition_plus="Banc complet, 22-plus supérieur à 22-top sur M_core",
                selection_envoi=["21-base qualifié","Gagnant 22-top ou 22-plus qualifié"],
                phases={"contexte_defaut":8192,"a22_experimental":16384}, garde_avant_envoi="C07 + Save & Run vert",
                timeout_cli_s={temoin:QUALIF_MAX22, candidat:QUALIF_MAX22, plus:QUALIF_MAX22,
                               slug:BANC_MAX22}, consommation_kaggle_chantier_s=0)
    (destination/"plan-gpu.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return plan
