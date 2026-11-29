"""Build the private offline Phase 18 notebooks from a frozen reference notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.phase18_gpu import GRAINES18, TEMOIN18
from notebooks.generer_phase10 import MODELES10
from notebooks.generer_phase11 import FP8PLE11, RACINE11, agent_phase11_code, corps11
from notebooks.generer_phase13 import REFERENCES13
from notebooks.generer_phase14b import agent_phase14b_code
from notebooks.generer_phase15a import REF15
from notebooks.generer_phase15b import aplatir15b


V253 = "dfranzen/pennyroyal-v253"
V312 = "vladimiryakunin/pennyroyal-v312"
NVFP4_18 = "carriem7/qwen3-8-flash-next-nvfp4-mirror/Transformers/hf-7b719225242a/1"
NAVIGATEUR18 = ("matteobiyikli/phase10-offline-browser-v152", "matteobiyikli/phase10-offline-browser-libs")
BASE_V312 = [
    "--load-format", "safetensors", "--model-loader-extra-config", '{"enable_multithread_load":false}',
    "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--quantization", "modelopt_fp4",
    "--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", "0.90", "--context-length", "8192", "--page-size", "64",
    "--max-running-requests", "2", "--chunked-prefill-size", "8192", "--max-prefill-tokens", "8192",
    "--cuda-graph-max-bs-decode", "2", "--cuda-graph-bs-decode", "1", "2",
    "--mamba-ssm-dtype", "bfloat16", "--max-mamba-cache-size", "24", "--mamba-radix-cache-strategy", "extra_buffer",
    "--mamba-track-interval", "64", "--mamba-backend", "flashinfer", "--linear-attn-decode-backend", "flashinfer",
    "--linear-attn-prefill-backend", "flashinfer", "--moe-runner-backend", "auto", "--ple-offload-embedding",
    "--trust-remote-code", "--mm-feature-transport", "cpu", "--image-processor-backend", "pil",
    "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder", "--schedule-policy", "lpm",
    "--enable-cache-report", "--enable-metrics", "--weight-loader-prefetch-checkpoints",
    "--weight-loader-drop-cache-after-load", "--gdn-mtp-cache-mode", "none"]
MTP_V312 = [
    "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
    "--speculative-num-draft-tokens", "4", "--speculative-moe-runner-backend", "auto",
    "--speculative-draft-kv-cache-dtype", "fp8_e4m3", "--speculative-accept-threshold-single", "1.0",
    "--speculative-accept-threshold-acc", "1.0"]
# Option A keeps the proven 11C launch and only opens a second running request for the concurrent coach.
MOTEURS18 = (
    {"nom": "A-w4a16-fp8ple-v253", "temoin": True, "parallele": True, "demarrage_attendu_s": 520,
     "modele": FP8PLE11, "brouillon": MODELES10["draft"], "roues": "pennyroyal-v253",
     "remplacer": {"--max-running-requests": ["2"], "--cuda-graph-max-bs-decode": ["2"],
                   "--cuda-graph-bs-decode": ["1", "2"]}},
    {"nom": "B-nvfp4-radixark-v312", "parallele": True, "demarrage_attendu_s": 560, "modele": NVFP4_18,
     "roues": "pennyroyal-v312", "cible": ["qwen3-8-flash-next-nvfp4-mirror"], "arguments": BASE_V312,
     "arguments_mtp": MTP_V312, "jetons": "flash-next-64k.pt"},
)
BLOCS_SONDE18 = (("outils/sglang_phase10.py", ()), ("outils/sglang_phase11.py", ("from outils.",)),
                 ("outils/sglang_phase13.py", ("from outils.",)), ("evaluation/phase18_sonde.py", ("from outils.",)))


MODULES18 = ("vision18", "phase18")
BLOCS_BANC18 = ("outils/sglang_phase10.py", "outils/sglang_phase11.py", "outils/sglang_phase13.py",
                "evaluation/phase18_sonde.py", "evaluation/score_public_phase13.py", "evaluation/phase13_gpu.py",
                "outils/tracer_html.py", "evaluation/phase14_banc.py", "evaluation/phase18_gpu.py")
FIGES18 = ("evaluation/phase14_banc.py", "evaluation/score_public_phase13.py", "evaluation/phase13_gpu.py",
           "agent/phase10.py", "agent/phase11.py", "agent/phase12.py", "agent/phase13b.py", "agent/phase13c.py",
           "agent/phase14.py", "agent/phase14b.py")


def empreinte18(texte):
    return hashlib.sha256(texte.encode()).hexdigest()


def code18():
    """The candidate keeps the frozen 14B source as its library, then adds the two Phase 18 modules."""
    socle = agent_phase14b_code()
    if empreinte18(socle) != REF15:
        raise ValueError("Socle 14B divergent")
    code = socle+"\n"+"\n".join(aplatir15b(RACINE11/f"agent/{nom}.py", ("agent.",)) for nom in MODULES18)
    code += "\nAgent = AgentPhase18\n"
    compile(code, "phase18-agent.py", "exec")
    return code


def codes18():
    temoin = agent_phase11_code()
    if empreinte18(temoin) != REFERENCES13[TEMOIN18]:
        raise ValueError("Témoin 11C divergent")
    return {TEMOIN18: temoin, "18": code18()}


def cellule18(identifiant, texte):
    compile(texte, identifiant+".py", "exec")
    return {"id": identifiant, "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": texte}


def preparer_sonde18(source, destination, revision, *, moteurs=MOTEURS18, budget_s=3000, slug="gga-phase18-sonde"):
    """Engine probe: real captures, then each engine booted in turn under the same measurements."""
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
    reference = agent_phase14b_code()
    corps = "\n".join(corps11(chemin, imports) for chemin, imports in BLOCS_SONDE18)
    appel = f"""
from gga.game import Game
from gga.protocol import tools
from gga.spec import load_games
ref18 = type(sys)("agent_ref18")
sys.modules[ref18.__name__] = ref18
exec(compile({reference!r}, "agent_ref18.py", "exec"), ref18.__dict__)
jeux18 = sorted(s.id for s in load_games().values() if s.published)
etat18 = sonder18({list(moteurs)!r}, ref18, tools, Game, jeux18, "/kaggle/working", debut18, budget_s={budget_s})
etat18["revision"] = {revision!r}
Path("/kaggle/working/phase18-sonde.json").write_text(json.dumps(etat18, ensure_ascii=False, indent=2), encoding="utf8")
"""
    notebook["cells"] = [cellule18("phase18-chrono", "from time import monotonic\ndebut18 = monotonic()\n"),
                         cellules["gga-setup"], cellules["gga-phase13-chromium"],
                         cellule18("gga-phase18-sonde", corps+"\n"+appel)]
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "nature": "sonde", "moteurs": [m["nom"] for m in moteurs],
                  "modeles": meta["model_sources"], "jeux_de_donnees": meta["dataset_sources"], "budget_s": budget_s,
                  "reference_14b_sha256": hashlib.sha256(reference.encode()).hexdigest()}
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta), ("empreintes.json", empreintes)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return empreintes


def preparer18(source, destination, revision, nature, graines=GRAINES18, *, moteur=MOTEURS18[0], slug=None):
    """Paired benchmark against the frozen 11C witness, or the qualification run of the candidate alone."""
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellules = {c["id"]: c for c in notebook["cells"]}
    assert meta["machine_shape"] == "NvidiaRtxPro6000"
    slug = slug or f"gga-phase18-{nature}"
    meta.pop("id_no", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb", is_private=True,
                enable_internet=False, kernel_sources=[],
                dataset_sources=["carsonrodrigues/py312-portable", *(NAVIGATEUR18 if nature == "banc" else ()),
                                 V312 if moteur["roues"].endswith("v312") else V253],
                model_sources=[x for x in (moteur["modele"], moteur.get("brouillon")) if x])
    codes = codes18()
    hashes = {bras: empreinte18(code) for bras, code in codes.items()}
    corps = "\n".join(aplatir15b(RACINE11/chemin, ("agent.", "evaluation.", "outils.")) for chemin in BLOCS_BANC18)
    appel = (f"etat18 = campagne18({revision!r}, {hashes!r}, {codes!r}, {dict(moteur)!r}, Path('/kaggle/working'), "
             f"{nature!r}, debut18, {tuple(graines)!r})\n")
    notebook["cells"] = [cellule18("phase18-chrono", "from time import monotonic\ndebut18 = monotonic()\n"),
                         cellules["gga-setup"]]
    if nature == "banc":
        notebook["cells"].append(cellules["gga-phase13-chromium"])
    notebook["cells"].append(cellule18("gga-phase18", corps+"\n"+appel))
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "nature": nature, "bras": hashes, "socle_14b_sha256": REF15,
                  "moteur": moteur["nom"], "modeles": meta["model_sources"], "jeux_de_donnees": meta["dataset_sources"],
                  "graines": list(graines)}
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta), ("empreintes.json", empreintes)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return empreintes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("nature", choices=("sonde", "banc", "qualification"))
    parser.add_argument("--graines", type=int, nargs="+", default=list(GRAINES18))
    parser.add_argument("--moteur", choices=[m["nom"] for m in MOTEURS18], default=MOTEURS18[0]["nom"])
    parser.add_argument("--slug")
    a = parser.parse_args()
    if a.nature == "sonde":
        print(json.dumps(preparer_sonde18(a.source, a.destination, a.revision)))
    else:
        moteur = next(m for m in MOTEURS18 if m["nom"] == a.moteur)
        print(json.dumps(preparer18(a.source, a.destination, a.revision, a.nature, tuple(a.graines), moteur=moteur,
                                    slug=a.slug)))


if __name__ == "__main__":
    main()
