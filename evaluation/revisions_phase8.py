"""Exact actor revisions, archived independently of the working tree."""
from __future__ import annotations

import hashlib, io, os, subprocess, sys, tempfile, types, zipfile
from functools import lru_cache
from pathlib import Path

REVISIONS8 = {
    "12de028": ("12de028", {}),
    "phase3": ("07f3feb", {"phase3":True}),
    "phase4": ("c230673", {"phase4":True}),
    "phase5": ("0f30d89", {"phase5":True}),
    "champion": ("ee17efc264aadb73717a93617308af862b54ef58", {"phase6":True}),
    "phase7": ("9bca5ed854b6904cf6343c06913ac09ad9ffa024", {"phase7":True}),
}

@lru_cache(maxsize=None)
def revision_phase8(nom):
    ref, options = REVISIONS8[nom]
    racine = Path(os.environ.get("GGA_REPO_SOURCE", Path(__file__).resolve().parent.parent))
    archive = subprocess.check_output(["git","archive","--format=zip",ref],cwd=racine)
    with tempfile.TemporaryDirectory(prefix="gga8-") as rep, zipfile.ZipFile(io.BytesIO(archive)) as z:
        p=Path(rep)
        z.extractall(p)
        g=p/"notebooks/generer_notebook.py"
        contexte={"__file__":str(g),"__name__":"assembleur8"}
        exec(compile(g.read_bytes(),str(g),"exec"),contexte)
        opts={"candidat":True, "vision_reactive":True,"navigation_visuelle":True,**options} if options else {"candidat":True}
        source=contexte["assembler_code_agent"](p,**opts)
    nom_module="acteur_exact8_"+nom
    m=types.ModuleType(nom_module)
    sys.modules[nom_module]=m
    exec(compile(source,nom_module+".py","exec"),vars(m))
    return m.Agent,hashlib.sha256(source.encode()).hexdigest()
