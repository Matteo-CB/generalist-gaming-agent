"""Build the private offline Phase 17C paired benchmark notebook from a frozen reference notebook."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from evaluation.phase15a_gpu import MODEL15, WHEEL15
from evaluation.phase17c_gpu import GRAINES17C
from notebooks.generer_phase14 import MODELE_INKLING14, RUNTIME_INKLING14
from notebooks.generer_phase15a import REF15, cellule15
from notebooks.generer_phase15b import aplatir15b


MODULES17C = ("autopilot15", "phase15a", "phase15b", "vision16", "sandbox16", "phase16a", "phase16b",
              "vision17", "phase17", "phase17b", "sandbox17c", "vision17c", "phase17c")
BLOCS17C = ("evaluation/score_public_phase13.py", "evaluation/phase13_gpu.py", "outils/tracer_html.py",
            "evaluation/phase14_banc.py", "evaluation/phase15a_gpu.py", "evaluation/phase15b_gpu.py",
            "evaluation/phase16a_gpu.py", "evaluation/phase17_gpu.py", "evaluation/phase17c_gpu.py")


def reference17c(source):
    """Read the frozen 14B-27B witness and the Inkling runtime pins from a prior paired benchmark."""
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellule = "".join(notebook["cells"][-1]["source"])
    appel = [n.value for n in ast.parse(cellule).body
             if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and isinstance(n.value.func, ast.Name) and n.value.func.id.startswith("campagne")][-1]
    codes, pins = ast.literal_eval(appel.args[2]), ast.literal_eval(appel.args[3])
    temoin = codes["14b-27b"]
    if hashlib.sha256(temoin.encode()).hexdigest() != REF15:
        raise ValueError("Témoin 14B-27B divergent")
    return meta, notebook, temoin, pins


def code17c(temoin):
    """The candidate inherits the frozen witness source, then the modules of phases 15A to 17C."""
    code = temoin+"\n"+"\n".join(aplatir15b(f"agent/{nom}.py", ("agent.",)) for nom in MODULES17C)
    compile(code, "phase17c-agent.py", "exec")
    return code


def preparer17c(source, destination, revision, nature, graines=GRAINES17C, slug=None):
    meta, notebook, temoin, pins = reference17c(source)
    cellules = {c["id"]: c for c in notebook["cells"]}
    slug = slug or f"gga-phase17c-{nature}"
    meta.pop("id_no", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb",
                is_private=True, enable_internet=False)
    meta["model_sources"] = [MODELE_INKLING14, MODEL15]
    meta["dataset_sources"] = list(dict.fromkeys([*meta["dataset_sources"], *RUNTIME_INKLING14, WHEEL15]))
    meta["kernel_sources"] = []
    codes = {"14b-27b": temoin, "17c": code17c(temoin)}
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in codes.items()}
    lanceur = aplatir15b("outils/phase14_gpu.py", ("evaluation.", "outils."))
    lanceur = lanceur.split("class SGLangDeux14", 1)[0]+lanceur[lanceur.index("@contextmanager"):]
    lanceur = lanceur.split("def campagne14(", 1)[0]
    evaluateur = "\n".join(aplatir15b(f, ("agent.", "evaluation.", "outils.")) for f in BLOCS17C)
    prechargement = f"""module16=type(sys)("agent_fixe16")
sys.modules[module16.__name__]=module16
exec(compile({codes["17c"]!r},"agent_fixe16.py","exec"),module16.__dict__)
Architecte16,synthese16,capacites16a=module16.Architecte16,module16.synthese16,module16.capacites16a
direction16=module16.direction16
Architecte17,synthese17,executed_direction17,Action=module16.Architecte17,module16.synthese17,module16.executed_direction17,module16.Action
"""
    appel = (f"campagne17c({revision!r},{hashes!r},{codes!r},{pins!r},Path('/kaggle/working'),"
             f"{nature!r},debut16,{tuple(graines)!r})")
    notebook["cells"] = [cellule15("phase16-chrono", "from time import monotonic\ndebut16=monotonic()\n"),
                         cellules["gga-setup"]]
    if nature == "banc":
        notebook["cells"].append(cellules["gga-phase13-chromium"])
    notebook["cells"].append(cellule15("gga-phase17c", "\n".join((lanceur, evaluateur, prechargement, appel))))
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "bras": hashes, "modeles": meta["model_sources"], "nature": nature,
                  "speculator": "mtp3", "graines": list(graines)}
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta), ("empreintes.json", empreintes)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("nature", choices=("banc", "qualification"))
    parser.add_argument("--graines", type=int, nargs="+", default=list(GRAINES17C))
    parser.add_argument("--slug")
    a = parser.parse_args()
    print(json.dumps(preparer17c(a.source, a.destination, a.revision, a.nature, tuple(a.graines), a.slug)))


if __name__ == "__main__":
    main()
