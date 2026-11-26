"""Build the offline one-model replay probe from the exact Phase 14A captures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from notebooks.generer_phase13 import empreinte13
from notebooks.generer_phase14 import code_reference14, corps_banc14


def preparer_archi14(source, reference, destination, pins, revision):
    metadata=json.loads((source/"kernel-metadata.json").read_bytes())
    carnet=json.loads((source/metadata["code_file"]).read_bytes())
    setup=next(c for c in carnet["cells"] if c["id"]=="gga-setup")
    metadata.pop("id_no",None)
    nom="gga-phase14b-architecte"
    metadata.update(id="matteobiyikli/"+nom,title=nom.replace("-"," "),code_file=nom+".ipynb",
        kernel_sources=["matteobiyikli/gga-phase14a-diagnostic"],
        model_sources=[m for m in metadata["model_sources"] if "/inkling-2-mini-mirror/" in m],
        dataset_sources=[d for d in metadata["dataset_sources"] if d in (
            "lightningv08/generalist-gaming-agent-artifacts","jsday96/vllm-0-32-0")])
    assert metadata["is_private"] and not metadata["enable_internet"] and len(metadata["model_sources"])==1
    agent=code_reference14(reference)
    corps=corps_banc14((("evaluation/phase14_architecte.py",("from agent.",)),
                        ("outils/phase14_gpu.py",("from outils.","from evaluation."))))
    corps=corps.split("class SGLangDeux14",1)[0]+corps[corps.index("@contextmanager"):]
    texte=corps.split("def campagne14(",1)[0]+f"""
sortie=Path("/kaggle/working")
source=Path("/kaggle/input")
nom="reference14b_architecte"
module=type(sys)(nom)
sys.modules[nom]=module
exec(compile({agent!r},"reference-13c.py","exec"),module.__dict__)
capacites13b,compiler13c=module.capacites13b,module.compiler13c
replays={{"reflex":next(source.rglob("phase14-pilote-13c-asteroid_capitalist-18997-replay")),
          "grid_bfs":next(source.rglob("phase14-trace-13c-blarglike-18997-replay"))}}
avec={{"revision":{revision!r},"reasoning_budget":384,"max_tokens":1536,"resultats":{{}}}}
try:
    with inkling14({pins!r},sortie,raisonner=384) as (url,mesures):
        avec["demarrage"]=mesures
        for primitive,replay in replays.items():
            avec["resultats"][primitive]=evaluer_replay14(replay,primitive,url,"inkling",thinking=None,max_tokens=1536)
except Exception as e:
    avec["erreur"]=f"{{type(e).__name__}}: {{e}}"
(sortie/"phase14b-architecte-json.json").write_text(json.dumps(avec,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(avec,ensure_ascii=False),flush=True)
"""
    compile(texte,nom+".py","exec")
    carnet["cells"]=[setup,{"id":"gga-phase14-architecte","cell_type":"code","metadata":{},"outputs":[],
                       "execution_count":None,"source":texte}]
    destination.mkdir(exist_ok=True,parents=True)
    for nom_fichier,d in ((metadata["code_file"],carnet),("kernel-metadata.json",metadata)):
        (destination/nom_fichier).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (destination/"empreintes.json").write_text(json.dumps({"revision":revision,"agent_sha256":empreinte13(agent),
        "source_captures":"matteobiyikli/gga-phase14a-diagnostic/2","modifications":{"reasoning_budget":384,"max_tokens":1536}},
        indent=2)+"\n",encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("pins",type=Path)
    p.add_argument("revision")
    a=p.parse_args()
    preparer_archi14(a.source,a.reference,a.destination,json.loads(a.pins.read_bytes()),a.revision)


if __name__=="__main__":
    main()
