"""Build the Phase 14B private offline bench and qualification notebook."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import agent_phase11_code, corps11
from notebooks.generer_phase13 import REFERENCES13, agent_phase13c_code, empreinte13
from notebooks.generer_phase14 import code_reference14, corps_banc14


def agent_phase14b_code():
    code=agent_phase13c_code()+"\n"+corps11("agent/phase14.py",("from agent.",))
    code+="\n"+corps11("agent/phase14b.py",("from agent.",))+"\nAgent = AgentPhase14B\n"
    compile(code,"phase14b-agent.py","exec")
    return code


def preparer14b(source, qualification, sortie, nature, revision):
    metadata=json.loads((source/"kernel-metadata.json").read_bytes())
    notebook=json.loads((source/metadata["code_file"]).read_bytes())
    base={c["id"]:c for c in notebook["cells"]}
    nom=f"gga-phase14b-{nature}"
    assert metadata["is_private"] and not metadata["enable_internet"] and metadata["machine_shape"]=="NvidiaRtxPro6000"
    metadata.pop("id_no",None)
    metadata.update(id="matteobiyikli/"+nom,title=nom.replace("-"," "),code_file=nom+".ipynb")
    code=agent_phase14b_code()
    preuve={"revision":revision,"agent_sha256":empreinte13(code),"modeles":metadata["model_sources"],"nature":nature}

    def cellule(cle,texte):
        compile(texte,cle+".py","exec")
        return {"id":cle,"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":texte}

    notebook["cells"]=[base["gga-setup"],base["gga-phase13-sglang"]]
    if nature=="qualification":
        qm=json.loads((qualification/"kernel-metadata.json").read_bytes())
        q=json.loads((qualification/qm["code_file"]).read_bytes())
        serve=next(c for c in q["cells"] if c["id"]=="gga-serve")
        notebook["cells"]+=[cellule("gga-agent",f"AGENT_CODE = {code!r}\n"),serve]
        metadata["dataset_sources"]=qm["dataset_sources"]
    else:
        codes={"13c":code_reference14(qualification),"11c":agent_phase11_code(),"14b":code}
        haches={b:empreinte13(c) for b,c in codes.items()}
        assert haches["11c"]==REFERENCES13["11c"]
        preuve["bras"]=haches
        blocs=(("evaluation/score_public_phase13.py",()),
               ("evaluation/phase13_gpu.py",("from evaluation.","from outils.")),
               ("outils/tracer_html.py",()),
               ("evaluation/phase14_banc.py",("from evaluation.","from outils.")),
               ("evaluation/phase14b_gpu.py",()))
        texte=corps_banc14(blocs)+f"""
chemin14b=Path("/kaggle/working")
traces14b=tuple((b,j,18997) for b in ("13c","11c","14b") for j in ("cavebots","asteroid_capitalist"))
r14b=banc14({codes!r},chemin14b,bras=("13c","11c","14b"),prefixe="phase14b-gpu",traces=traces14b)
r14b.update(revision={revision!r},agent_sha256={haches!r},mode=serveur11.mode_actif,
    demarrage_notebook_s=debut_banc14b-debut_demarrage,ram_apres_gio=serveur11.ram13["apres"]["memory.current"],
    ram=serveur11.ram13,health_s=serveur11.demarrage_s)
r14b["seuils"]=seuils14b(r14b)
(chemin14b/"phase14b-gpu.json").write_text(json.dumps(r14b,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(r14b["seuils"]),flush=True)
"""
        notebook["cells"]+=[base["gga-phase13-chromium"],cellule("gga-phase14b-banc","debut_banc14b=time.perf_counter()\n"+texte)]
    for c in notebook["cells"]:
        c.update(outputs=[],execution_count=None)
    sortie.mkdir(exist_ok=True,parents=True)
    for nom_fichier,obj in ((metadata["code_file"],notebook),("kernel-metadata.json",metadata)):
        (sortie/nom_fichier).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (sortie/"empreintes.json").write_text(json.dumps(preuve,indent=2)+"\n",encoding="utf8")
    return preuve


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("sortie",type=Path)
    p.add_argument("nature",choices=["banc","qualification"])
    p.add_argument("revision")
    a=p.parse_args()
    print(json.dumps(preparer14b(a.source,a.reference,a.sortie,a.nature,a.revision)))


if __name__=="__main__":
    main()
