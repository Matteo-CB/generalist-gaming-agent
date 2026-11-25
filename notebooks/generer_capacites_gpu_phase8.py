"""Build the private standalone GPU research notebook. No official submission cell."""
import argparse
import hashlib
import json
from pathlib import Path

from notebooks.generer_notebook import _corps_module, assembler_code_agent

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--modele-notebook",type=Path,required=True)
p.add_argument("--modele-metadonnees",type=Path,required=True)
p.add_argument("--destination",type=Path,required=True)
a=p.parse_args()
origine=json.loads(a.modele_notebook.read_bytes())
meta=json.loads(a.modele_metadonnees.read_bytes())
meta.pop("id_no",None)
nom="gga-phase8-capacites-gpu.ipynb"
meta.update(id="matteobiyikli/gga-phase8-capacites-gpu",title="GGA Phase8 Capacites GPU",code_file=nom)
assert meta["is_private"] is True and meta["enable_internet"] is False
nb={**origine,"cells":origine["cells"][:2]}
base=assembler_code_agent(candidat=True,vision_reactive=True,navigation_visuelle=True,phase8_minimale=True)
expert=_corps_module(Path("agent/capacites_visuelles_phase8.py"))
pilote=Path("evaluation/capacites_gpu_phase8_cellule.py").read_text(encoding="utf8")
cellule="\n\n".join((base,expert,pilote))
compile(cellule,"phase8-capacites-gpu.py","exec")
assert "serveur.run()" not in cellule
nb["cells"].append({"id":"phase8-gpu-complet","cell_type":"code","execution_count":None,"metadata":{},
                    "outputs":[],"source":cellule})
for name,obj in ((nom,nb),("kernel-metadata.json",meta)):
    data=(json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode()
    (a.destination/name).write_bytes(data)
    print(name,hashlib.sha256(data).hexdigest())
