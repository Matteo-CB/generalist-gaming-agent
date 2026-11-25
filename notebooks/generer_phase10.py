"""Assemblage autonome du candidat phase 10 et de son banc privé."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from notebooks.generer_notebook import _corps_module


MODELES10 = {
    "e2": "google/gemma-4/Other/gemma-4-e2b-it-qat-w4a16-ct/2",
    "e4": "google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2",
    "e2bf": "google/gemma-4/Transformers/gemma-4-e2b-it/1",
    "e2fast": "google/gemma-4/Transformers/gemma-4-e2b-it/1",
    "e4bf": "google/gemma-4/Transformers/gemma-4-e4b-it/1",
    "31": "google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2",
    "qwen": "dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1",
    "draft": "dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1",
}
DATASETS10 = ["dfranzen/pennyroyal-v253", "carsonrodrigues/py312-portable"]
NAVIGATEUR10 = ["matteobiyikli/phase10-offline-browser-v152", "matteobiyikli/phase10-offline-browser-libs"]


def assembler_phase10():
    d = Path(__file__).resolve().parent.parent / "agent"
    sections = [(d/"protocole.py").read_text(encoding="utf-8")]
    for nom in ("agent", "commandes", "commandes_phase7", "vlm_phase10", "phase10"):
        sections.append(_corps_module(d/(nom+".py")))
    sections.append("Agent = AgentPhase10")
    code = "\n\n".join(sections) + "\n"
    compile(code, "agent.py", "exec")
    return code


def preparer_phase10(source, sortie, slug, moteur, type_run, *, revision=None, navigateur=False):
    m = json.loads((source/"kernel-metadata.json").read_bytes())
    n = json.loads((source/m["code_file"]).read_bytes())
    cells = {c["id"]:c for c in n["cells"]}
    assert m["is_private"] is True and m["enable_internet"] is False
    m.pop("id_no", None)
    nom = slug.split("/",1)[1]
    datasets = list(DATASETS10 if moteur == "qwen" else ())
    if navigateur:
        datasets.extend(NAVIGATEUR10)
    m.update(id=slug, title=nom.replace("-", " "), code_file=nom+".ipynb",
             dataset_sources=datasets,
             model_sources=[MODELES10[x] for x in (("qwen","draft") if moteur=="qwen"
                           else ("e2bf","e4bf") if moteur=="gemma_compare" else (moteur,))])
    def cellule(identifiant, source):
        compile(source, identifiant+".py", "exec")
        return dict(id=identifiant, cell_type="code", metadata={}, outputs=[], execution_count=None, source=source)
    debut = cells["gga-setup"]
    n["cells"]=[debut]
    racine=Path(__file__).resolve().parent.parent
    if navigateur:
        instal=(racine/"outils"/"navigateur_phase10.py").read_text(encoding="utf-8")
        n["cells"].append(cellule("gga-phase10-chromium",instal+"\ninstaller_navigateur10()\n"))
    moteur_code = ""
    if moteur=="qwen":
        moteur_code=(racine/"outils"/"sglang_phase10.py").read_text(encoding="utf-8") + "\n"
        moteur_code+="serveur_vlm10 = SGLangLocal10().demarrer()\nos.environ['GGA_PHASE10_BACKEND'] = 'sglang'\n"
    else:
        moteur_code = (
          "def modele_monte10(slug):\n"
          "    racine = Path('/kaggle/input')\n"
          "    trouve = [p.parent for p in racine.rglob('config.json') if slug in p.parts"
          " and any(p.parent.glob('*.safetensors'))]\n"
          "    if not trouve: raise FileNotFoundError(slug)\n"
          "    return str(trouve[0])\n"
        )
        if moteur!="gemma_compare":
            variation=MODELES10[moteur].split("/")[3]
            moteur_code += f"os.environ['GGA_PHASE10_MODELE'] = modele_monte10({variation!r})\n"
            moteur_code += "os.environ['GGA_PHASE10_BACKEND'] = 'gemma'\n"
        if moteur=="e2fast":
            moteur_code += "os.environ.update(GGA_PHASE10_LOOKUP='0', GGA_PHASE10_TOKENS='36', GGA_PHASE10_VISION='70')\n"
    n["cells"].append(cellule("gga-phase10-backend", moteur_code))
    code=assembler_phase10()
    if type_run=="qualification":
        n["cells"].append(cellule("gga-agent",f"AGENT_CODE = {code!r}\n"))
        n["cells"].append(cells["gga-serve"])
    else:
        banc=(racine/"evaluation"/"phase10_gpu_cellule.py").read_text(encoding="utf-8")
        if moteur=="gemma_compare":
            bench_famille=[(k,MODELES10[k].split("/")[3]) for k in ("e2bf","e4bf")]
        else:
            bench_famille=[(moteur,None)]
        n["cells"].append(cellule("gga-phase10-banc", code+f"MODELES_BANC10 = {bench_famille!r}\n"+banc))
    for c in n["cells"]:
        c["execution_count"]=None
        c["outputs"]=[]
    sortie.mkdir(parents=True, exist_ok=True)
    preuves={"revision":revision, "moteur":moteur, "type":type_run,
             "agent_sha256":hashlib.sha256(code.encode()).hexdigest(),"modeles":m["model_sources"]}
    for fichier, obj in ((m["code_file"],n),("kernel-metadata.json",m)):
        b=(json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode()
        (sortie/fichier).write_bytes(b)
        preuves[fichier]=hashlib.sha256(b).hexdigest()
    (sortie/"empreintes.json").write_text(json.dumps(preuves,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return preuves


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--slug",required=True)
    p.add_argument("--moteur",choices=("e2","e4","e2bf","e2fast","e4bf","31","qwen","gemma_compare"),required=True)
    p.add_argument("--type",choices=("banc","qualification"),required=True)
    p.add_argument("--revision")
    p.add_argument("--navigateur",action="store_true")
    a=p.parse_args()
    if a.moteur=="gemma_compare" and a.type=="qualification":
        p.error("La qualification porte sur un moteur unique.")
    print(json.dumps(preparer_phase10(a.source,a.destination,a.slug,a.moteur,a.type,
                                     revision=a.revision,navigateur=a.navigateur)))


if __name__=="__main__":
    main()
