"""Build the private offline Phase 18 notebooks from a frozen reference notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from notebooks.generer_phase11 import FP8PLE11, corps11
from notebooks.generer_phase10 import MODELES10
from notebooks.generer_phase14b import agent_phase14b_code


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("nature", choices=("sonde",))
    a = parser.parse_args()
    print(json.dumps(preparer_sonde18(a.source, a.destination, a.revision)))


if __name__ == "__main__":
    main()
