"""Build the exact 16A sources into an offline private Kaggle notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.phase15a_gpu import MODEL15, WHEEL15
from notebooks.generer_phase14 import MODELE_INKLING14, RUNTIME_INKLING14
from notebooks.generer_phase15a import cellule15, extraire14b
from notebooks.generer_phase15b import aplatir15b


def preparer16(source, reference, destination, pins, revision, nature, phase="16a"):
    meta=json.loads((source/"kernel-metadata.json").read_bytes())
    notebook=json.loads((source/meta["code_file"]).read_bytes())
    cells={x["id"]:x for x in notebook["cells"]}
    slug=f"gga-phase{phase}-{nature}"
    meta.pop("id_no",None)
    meta.update(id="matteobiyikli/"+slug,title=slug.replace("-"," "),code_file=slug+".ipynb",
                is_private=True,enable_internet=False)
    meta["model_sources"]=[MODELE_INKLING14]+([] if nature=="replay" else [MODEL15])
    meta["dataset_sources"]=list(dict.fromkeys([*meta["dataset_sources"],*RUNTIME_INKLING14,WHEEL15]))
    meta["kernel_sources"]=["matteobiyikli/gga-phase14a-diagnostic"] if nature=="replay" else []
    fixed=extraire14b(reference)
    modules=("autopilot15","phase15a","phase15b","vision16","sandbox16","phase16a")
    if phase=="16b":
        modules+=("phase16b",)
    candidate=fixed+"\n"+"\n".join(aplatir15b(f"agent/{name}.py",("agent.",)) for name in modules)
    codes={"14b-27b":fixed,phase:candidate}
    for name,code in codes.items():
        compile(code,name+".py","exec")
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in codes.items()}
    launcher=aplatir15b("outils/phase14_gpu.py",("evaluation.","outils."))
    launcher=launcher.split("class SGLangDeux14",1)[0]+launcher[launcher.index("@contextmanager"):]
    launcher=launcher.split("def campagne14(",1)[0]
    blocks=("evaluation/score_public_phase13.py","evaluation/phase13_gpu.py","outils/tracer_html.py",
            "evaluation/phase14_banc.py","evaluation/phase15a_gpu.py","evaluation/phase15b_gpu.py",
            "evaluation/phase16a_gpu.py")
    if phase=="16b":
        blocks+=("evaluation/phase16b_gpu.py",)
    evaluator="\n".join(aplatir15b(f,("agent.","evaluation.","outils.")) for f in blocks)
    preload=f"""module16=type(sys)("agent_fixe16")
sys.modules[module16.__name__]=module16
exec(compile({candidate!r},"agent_fixe16.py","exec"),module16.__dict__)
Architecte16,synthese16,capacites16a=module16.Architecte16,module16.synthese16,module16.capacites16a
direction16=module16.direction16
"""
    if phase=="16b":
        preload+="Architecte16B,synthese16b=module16.Architecte16B,module16.synthese16b\n"
    fonction="campagne16b" if phase=="16b" else "campagne16"
    call=f"{fonction}({revision!r},{hashes!r},{codes!r},{pins!r},Path('/kaggle/working'),{nature!r},debut16)"
    notebook["cells"]=[cellule15("phase16-chrono","from time import monotonic\ndebut16=monotonic()\n"),cells["gga-setup"]]
    if nature=="banc":
        notebook["cells"].append(cells["gga-phase13-chromium"])
    notebook["cells"].append(cellule15(f"gga-phase{phase}","\n".join((launcher,evaluator,preload,call))))
    for cell in notebook["cells"]:
        cell.update(outputs=[],execution_count=None)
    destination.mkdir(parents=True,exist_ok=True)
    fingerprint={"revision":revision,"bras":hashes,"modeles":meta["model_sources"],"nature":nature}
    for name,payload in ((meta["code_file"],notebook),("kernel-metadata.json",meta),("empreintes.json",fingerprint)):
        (destination/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","reference","destination","pins"):
        parser.add_argument(name,type=Path)
    parser.add_argument("revision")
    parser.add_argument("nature",choices=("replay","banc","qualification"))
    parser.add_argument("--phase",choices=("16a","16b"),default="16a")
    a=parser.parse_args()
    print(json.dumps(preparer16(a.source,a.reference,a.destination,
        json.loads(a.pins.read_bytes()),a.revision,a.nature,a.phase)))


if __name__=="__main__":
    main()
