"""Generate a private Phase 15A replay or dual-engine notebook."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from evaluation.phase15a_gpu import MODEL15, WHEEL15
from notebooks.generer_phase13 import empreinte13
from notebooks.generer_phase14 import MODELE_INKLING14, RUNTIME_INKLING14, corps_banc14


REF15 = "6a42c6388c82caf16c6b000ef59b885d166a12019ea0cb3e8b390b7b68c4d70a"


def cellule15(nom, code):
    compile(code, nom + ".py", "exec")
    return {"id":nom,"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":code}


def extraire14b(dossier):
    m=json.loads((dossier/"kernel-metadata.json").read_bytes())
    n=json.loads((dossier/m["code_file"]).read_bytes())
    cell=next(c for c in n["cells"] if c["id"]=="gga-agent")
    code=ast.literal_eval(ast.parse("".join(cell["source"])).body[0].value)
    if empreinte13(code)!=REF15:
        raise ValueError("Phase 14B de référence divergente")
    return code


def preparer15(source, qualif, destination, pins, revision, nature):
    replay=nature=="replay"
    m=json.loads((source/"kernel-metadata.json").read_bytes())
    n=json.loads((source/m["code_file"]).read_bytes())
    origine={c["id"]:c for c in n["cells"]}
    slug="gga-phase15a-"+nature
    m.pop("id_no",None)
    m.update(id="matteobiyikli/"+slug,title=slug.replace("-"," "),code_file=slug+".ipynb",
             is_private=True,enable_internet=False)
    m["model_sources"]=[MODELE_INKLING14]+([] if replay else [MODEL15])
    m["dataset_sources"]=list(dict.fromkeys([*m["dataset_sources"],*RUNTIME_INKLING14,WHEEL15]))
    m["kernel_sources"]=["matteobiyikli/gga-phase14a-diagnostic"] if replay else []
    reference=extraire14b(qualif)
    def source_agent():
        blocs=(("agent/autopilot15.py",("from agent.",)),("agent/phase15a.py",("from agent.",)))
        a=Path("agent/phase15a.py").read_text(encoding="utf8")
        liste=a[a.index("from agent.autopilot15 import ("):a.index("from agent.phase14b import")]
        p=Path("agent/autopilot15.py").read_text(encoding="utf8")
        def corps(x):
            return "\n".join(l for l in x.splitlines() if not l.startswith(("from __future__","from agent.")))
        return corps(p)+"\n"+corps(a.replace(liste,""))+"\n"
    ajout=source_agent()
    codes={"14b":reference,"15a":reference+"\n"+ajout}
    for k,code in codes.items():
        compile(code,k+".py","exec")
    hashes={nom:empreinte13(source) for nom,source in codes.items()}
    lanceur=corps_banc14((("outils/phase14_gpu.py",("from evaluation.","from outils.")),))
    lanceur=lanceur.split("class SGLangDeux14",1)[0]+lanceur[lanceur.index("@contextmanager"):]
    lanceur=lanceur.split("def campagne14(",1)[0]
    blocs=(("evaluation/score_public_phase13.py",()),("evaluation/phase13_gpu.py",("from evaluation.","from outils.")),
           ("outils/tracer_html.py",()),("evaluation/phase14_banc.py",("from evaluation.","from outils.")),
           ("evaluation/phase15a_gpu.py",("from agent.","from evaluation.","from outils.")))
    moteur=corps_banc14(blocs)
    # The replay grader uses the exact bundled controller and shared legal compiler.
    prep=f"""module15=type(sys)("agent_fixe15")
sys.modules[module15.__name__]=module15
exec(compile({codes["15a"]!r},"agent_fixe15.py","exec"),module15.__dict__)
Architecte15,synthesiser15,capacites13b=module15.Architecte15,module15.synthesiser15,module15.capacites13b
"""
    appel=f"detacher15({revision!r},{hashes!r},{codes!r},{pins!r},Path('/kaggle/working'), relecture_seule={replay!r},origine=debut15)"
    n["cells"]=[cellule15("phase15-chrono","from time import monotonic\ndebut15=monotonic()\n"),origine["gga-setup"]]
    if not replay:
        n["cells"].append(origine["gga-phase13-chromium"])
    n["cells"].append(cellule15("gga-phase15a",lanceur+"\n"+moteur+"\n"+prep+appel+"\n"))
    for c in n["cells"]:
        c.update(outputs=[],execution_count=None)
    destination.mkdir(exist_ok=True,parents=True)
    for nom,objet in ((m["code_file"],n),("kernel-metadata.json",m),("empreintes.json",{
            "revision":revision,"bras":hashes,"modeles":m["model_sources"],"nature":nature})):
        (destination/nom).write_text(json.dumps(objet,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("manifest",type=Path)
    p.add_argument("revision")
    p.add_argument("nature",choices=("replay","dual"))
    a=p.parse_args()
    print(json.dumps(preparer15(a.source,a.reference,a.destination,
                                json.loads(a.manifest.read_bytes()),a.revision,a.nature)))


if __name__=="__main__":
    main()
