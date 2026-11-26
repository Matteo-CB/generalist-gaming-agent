"""Build private offline Phase 14A diagnosis and the full paired benchmark."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from notebooks.generer_phase11 import agent_phase11_code, corps11
from notebooks.generer_phase13 import agent_phase13c_code, empreinte13


REF14="776752d0bb87ad7bf0a8961a90be99d5bf6b14bdc2b4859ce3f26835c0921b51"
MODELE_INKLING14="paulter/inkling-2-mini-mirror/Gguf/ud-q4-k-xl/1"
RUNTIME_INKLING14=("lightningv08/generalist-gaming-agent-artifacts","jsday96/vllm-0-32-0")


def code_reference14(qualification):
    m=json.loads((qualification/"kernel-metadata.json").read_bytes())
    n=json.loads((qualification/m["code_file"]).read_bytes())
    code=ast.literal_eval(ast.parse("".join(next(c["source"] for c in n["cells"] if c["id"]=="gga-agent"))).body[0].value)
    if empreinte13(code)!=REF14:
        raise ValueError("Phase 13C de référence divergente")
    return code


def codes14(qualification):
    base=agent_phase13c_code()+"\n"+corps11("agent/phase14.py",("from agent.",))
    return {"13c":code_reference14(qualification),"11c":agent_phase11_code(),
            "sse":base+"\nAgent = AgentSSE14\n","trail":base+"\nAgent = AgentTrail14\n"}


def corps_banc14(blocs):
    return "\n".join(corps11(p,ignores).split('\nif __name__=="__main__":',1)[0] for p,ignores in blocs)


def preparer14(source, qualification, destination, slug, revision, *, empreintes_inkling=None, complet=False, rappel_seul=False):
    meta=json.loads((source/"kernel-metadata.json").read_bytes())
    n=json.loads((source/meta["code_file"]).read_bytes())
    cellules={c["id"]:c for c in n["cells"]}
    nom=slug.split("/")[1]
    meta.pop("id_no",None)
    meta.update(id=slug,title=nom.replace("-"," "),code_file=nom+".ipynb",is_private=True,enable_internet=False)
    assert meta["machine_shape"]=="NvidiaRtxPro6000"
    if empreintes_inkling and not complet:
        meta["model_sources"]=list(dict.fromkeys([*meta["model_sources"],MODELE_INKLING14]))
        meta["dataset_sources"]=list(dict.fromkeys([*meta["dataset_sources"],*RUNTIME_INKLING14]))
    codes=codes14(qualification)
    hashes={b:empreinte13(c) for b,c in codes.items()}

    def cellule(cle,texte):
        compile(texte,cle+".py","exec")
        return {"id":cle,"cell_type":"code","source":texte,"outputs":[],"execution_count":None,"metadata":{}}

    blocs=(("evaluation/score_public_phase13.py",()),("evaluation/phase13_gpu.py",("from evaluation.","from outils.")),
           ("outils/tracer_html.py",()),("evaluation/phase14_banc.py",("from evaluation.","from outils.")),
           ("evaluation/phase14_architecte.py",("from agent.",)),
           ("outils/phase14_gpu.py",("from outils.","from evaluation.")))
    moteur=corps_banc14(blocs)
    appel=(f"campagne14({codes!r}, {hashes!r}, {revision!r}, serveur11, "
           f"complet={complet!r}, rappel_seul={rappel_seul!r}, empreintes_inkling={empreintes_inkling!r})")
    n["cells"]=[cellules["gga-setup"],cellules["gga-phase13-sglang"],cellules["gga-phase13-chromium"],
                cellule("gga-phase14-banc",moteur+"\n"+appel+"\n")]
    for c in n["cells"]:
        c.update(outputs=[],execution_count=None)
    destination.mkdir(exist_ok=True,parents=True)
    for f,obj in ((meta["code_file"],n),("kernel-metadata.json",meta)):
        (destination/f).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (destination/"empreintes.json").write_text(json.dumps(
       {"revision":revision,"agent_sha256":hashes,"notebook_sha256":hashlib.sha256((destination/meta["code_file"]).read_bytes()).hexdigest(),
        "modeles":meta["model_sources"],"datasets":meta["dataset_sources"],"complet":complet,"rappel_seul":rappel_seul},indent=2)+"\n",encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--qualification",type=Path,required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--slug",required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--empreintes-inkling",type=Path)
    p.add_argument("--complet",action="store_true")
    p.add_argument("--rappel-seul",action="store_true")
    a=p.parse_args()
    if a.rappel_seul and not a.complet:
        p.error("--rappel-seul requiert --complet")
    pins=json.loads(a.empreintes_inkling.read_bytes()) if a.empreintes_inkling else None
    preparer14(a.source,a.qualification,a.destination,a.slug,a.revision,empreintes_inkling=pins,complet=a.complet,rappel_seul=a.rappel_seul)


if __name__=="__main__":
    main()
