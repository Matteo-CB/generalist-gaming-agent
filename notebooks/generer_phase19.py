"""Build the private offline Phase 19 probe notebook from a frozen reference notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.phase18_gpu import TEMOIN18
from evaluation.phase19_gpu import GRAINES19
from notebooks.generer_phase10 import MODELES10
from notebooks.generer_phase11 import FP8PLE11, RACINE11, agent_phase11_code
from notebooks.generer_phase13 import REFERENCES13
from notebooks.generer_phase14b import agent_phase14b_code
from notebooks.generer_phase15a import REF15
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase17c import code17c
from notebooks.generer_phase18 import BASE_V312, BLOCS_BANC18, MODULES18, MTP_V312, NAVIGATEUR18, V253, V312, cellule18


REAP19 = "driessmit1/qwen3-8-flash-next-nvfp4-arc2-reap307/PyTorch/nvfp4/1"
# A19 keeps the 11C witness launch and adds only the flags the public notebooks run on the same wheelhouse.
MOTEURS19 = (
    {"nom": "A19-w4a16-fp8ple-v253-frspec", "temoin": True, "parallele": True, "demarrage_attendu_s": 560,
     "modele": FP8PLE11, "brouillon": MODELES10["draft"], "roues": "pennyroyal-v253",
     "remplacer": {"--max-running-requests": ["2"], "--cuda-graph-max-bs-decode": ["2"],
                   "--cuda-graph-bs-decode": ["1", "2"], "--mem-fraction-static": ["0.94"]},
     "retirer": ["--disable-flashinfer-autotune"],
     "ajouter": ["--speculative-accept-threshold-single", "1.0", "--speculative-accept-threshold-acc", "1.0",
                 "--warmups", "structured_output"],
     "jetons_temoin": ["hot_tokens_64k.pt", "flash-next-64k.pt"]},
    {"nom": "B19-nvfp4-reap307-v312", "parallele": True, "demarrage_attendu_s": 600, "modele": REAP19,
     "roues": "pennyroyal-v312", "cible": ["qwen3-8-flash-next-nvfp4-arc2-reap307"], "arguments": BASE_V312,
     "arguments_mtp": MTP_V312, "jetons": "flash-next-64k.pt"},
)
BLOCS_SONDE19 = ("outils/sglang_phase10.py", "outils/sglang_phase11.py", "outils/sglang_phase13.py",
                 "evaluation/phase18_sonde.py", "evaluation/phase19_sonde.py")
FIGES19 = ("agent/phase10.py", "agent/phase11.py", "agent/phase14b.py", "evaluation/score_public_phase13.py",
           "evaluation/phase14_banc.py")


MODULES19 = (*MODULES18, "perception19", "phase19")
BLOCS_BANC19 = (*BLOCS_BANC18[:4], "evaluation/phase19_sonde.py", *BLOCS_BANC18[4:], "evaluation/phase19_gpu.py")


def empreinte19(texte):
    return hashlib.sha256(texte.encode()).hexdigest()


def code19():
    """The 17C library (frozen 14B source plus the controller synthesis), the Phase 18 actor, then Phase 19."""
    code = reference19()+"\n"+"\n".join(aplatir15b(RACINE11/f"agent/{nom}.py", ("agent.",)) for nom in MODULES19)
    code += "\nAgent = AgentPhase19\n"
    compile(code, "phase19-agent.py", "exec")
    return code


def codes19():
    temoin = agent_phase11_code()
    if empreinte19(temoin) != REFERENCES13[TEMOIN18]:
        raise ValueError("Témoin 11C divergent")
    return {TEMOIN18: temoin, "19": code19()}


def preparer19(source, destination, revision, nature, graines=GRAINES19, *, moteur=None, slug=None):
    """Paired benchmark against the frozen 11C witness, or the private qualification run of the candidate."""
    moteur = moteur or MOTEURS19[0]
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellules = {c["id"]: c for c in notebook["cells"]}
    assert meta["machine_shape"] == "NvidiaRtxPro6000"
    slug = slug or f"gga-phase19-{nature}"
    meta.pop("id_no", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb", is_private=True,
                enable_internet=False, kernel_sources=[],
                dataset_sources=["carsonrodrigues/py312-portable", *(NAVIGATEUR18 if nature == "banc" else ()),
                                 V312 if moteur["roues"].endswith("v312") else V253],
                model_sources=[x for x in (moteur["modele"], moteur.get("brouillon")) if x])
    codes = codes19()
    hashes = {bras: empreinte19(code) for bras, code in codes.items()}
    corps = "\n".join(aplatir15b(RACINE11/chemin, ("agent.", "evaluation.", "outils.")) for chemin in BLOCS_BANC19)
    appel = (f"etat19 = campagne19({revision!r}, {hashes!r}, {codes!r}, {dict(moteur)!r}, Path('/kaggle/working'), "
             f"{nature!r}, debut19, {tuple(graines)!r})\n")
    notebook["cells"] = [cellule18("phase19-chrono", "from time import monotonic\ndebut19 = monotonic()\n"),
                         cellules["gga-setup"]]
    if nature == "banc":
        notebook["cells"].append(cellules["gga-phase13-chromium"])
    notebook["cells"].append(cellule18("gga-phase19", "import sys\nfrom pathlib import Path\n"+corps+"\n"+appel))
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "nature": nature, "bras": hashes, "socle_14b_sha256": REF15,
                  "moteur": moteur["nom"], "modeles": meta["model_sources"], "jeux_de_donnees": meta["dataset_sources"],
                  "graines": list(graines), "figes": {f: hashlib.sha256((RACINE11/f).read_bytes()).hexdigest()
                                                       for f in FIGES19}}
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta), ("empreintes.json", empreintes)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return empreintes


def reference19():
    """The frozen 14B source as library, then the Phase 15A to 17C modules that hold the controller synthesis."""
    socle = agent_phase14b_code()
    if hashlib.sha256(socle.encode()).hexdigest() != REF15:
        raise ValueError("Socle 14B divergent")
    return code17c(socle)


def preparer_sonde19(source, destination, revision, *, moteurs=MOTEURS19, budget_s=3600, slug="gga-phase19-sonde"):
    """Probe notebook: real captures and timelines, then each engine booted in turn under the same measurements."""
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellules = {c["id"]: c for c in notebook["cells"]}
    assert meta["machine_shape"] == "NvidiaRtxPro6000"
    meta.pop("id_no", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb", is_private=True,
                enable_internet=False, kernel_sources=[],
                dataset_sources=list(dict.fromkeys(["carsonrodrigues/py312-portable", *NAVIGATEUR18,
                                                    *(V312 if m["roues"].endswith("v312") else V253 for m in moteurs)])),
                model_sources=list(dict.fromkeys(x for m in moteurs for x in (m["modele"], m.get("brouillon")) if x)))
    reference = reference19()
    corps = "\n".join(aplatir15b(RACINE11/chemin, ("outils.", "evaluation.")) for chemin in BLOCS_SONDE19)
    appel = f"""
from gga.game import Game
from gga.protocol import tools
from gga.spec import load_games
ref19 = type(sys)("agent_ref19")
sys.modules[ref19.__name__] = ref19
exec(compile({reference!r}, "agent_ref19.py", "exec"), ref19.__dict__)
jeux19 = sorted(s.id for s in load_games().values() if s.published)
etat19 = sonder19({list(moteurs)!r}, ref19, tools, Game, jeux19, "/kaggle/working", debut19, budget_s={budget_s})
etat19["revision"] = {revision!r}
Path("/kaggle/working/phase19-sonde.json").write_text(json.dumps(etat19, ensure_ascii=False, indent=2), encoding="utf8")
"""
    notebook["cells"] = [cellule18("phase19-chrono", "from time import monotonic\ndebut19 = monotonic()\n"),
                         cellules["gga-setup"], cellules["gga-phase13-chromium"],
                         cellule18("gga-phase19-sonde", "import sys\nfrom pathlib import Path\n"+corps+"\n"+appel)]
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "nature": "sonde", "moteurs": [m["nom"] for m in moteurs],
                  "modeles": meta["model_sources"], "jeux_de_donnees": meta["dataset_sources"], "budget_s": budget_s,
                  "reference_sha256": hashlib.sha256(reference.encode()).hexdigest(), "socle_14b_sha256": REF15,
                  "figes": {f: hashlib.sha256((RACINE11/f).read_bytes()).hexdigest() for f in FIGES19}}
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta), ("empreintes.json", empreintes)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return empreintes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("nature", nargs="?", default="sonde", choices=("sonde", "banc", "qualification"))
    parser.add_argument("--graines", type=int, nargs="+", default=list(GRAINES19))
    a = parser.parse_args()
    if a.nature == "sonde":
        print(json.dumps(preparer_sonde19(a.source, a.destination, a.revision)))
    else:
        print(json.dumps(preparer19(a.source, a.destination, a.revision, a.nature, tuple(a.graines))))


if __name__ == "__main__":
    main()
