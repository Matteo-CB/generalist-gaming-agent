"""Phase 20 private notebooks: the qualification of a frozen revision and the extended benchmark."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import tempfile
import zlib
from pathlib import Path

from evaluation.phase18_gpu import TEMOIN18
from notebooks.generer_phase11 import RACINE11, agent_phase11_code
from notebooks.generer_phase13 import REFERENCES13
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase18 import NAVIGATEUR18, V253, cellule18
from notebooks.generer_phase19 import BLOCS_BANC19, FIGES19, MODULES19, MOTEURS19, V312, preparer19, reference19


# A20 is the A19 engine with the 11C witness flag kept: flashinfer autotune cost 123 s of graph capture at the
# 38365df qualification (boot 712 s); the witness ran without it.
MOTEUR_A20 = {**MOTEURS19[0], "nom": "A20-w4a16-fp8ple-v253-frspec-sans-autotune", "retirer": []}
# Read every model file from the notebook's first second, in parallel with the wheel install: the loader then
# finds the shards in the page cache (423 s of single-thread reads at the 38365df qualification).
PRECHAUFFE20 = '''
import json, os, threading, time
from pathlib import Path

def prechauffer20(racine="/kaggle/input/models", ouvriers=8, bloc=16 << 20):
    # Only the shards the loaders will read, in their index order (the whole mount held 120 GiB at the v2 run).
    fichiers = []
    for index in sorted(Path(racine).rglob("*.safetensors.index.json")):
        try:
            noms = dict.fromkeys(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError):
            continue
        fichiers += [index.parent/n for n in sorted(noms) if (index.parent/n).is_file()]
    vus = {f.parent for f in fichiers}
    fichiers += sorted(p for p in Path(racine).rglob("*.safetensors") if p.parent not in vus)
    etat = {"fichiers": len(fichiers), "octets": 0, "debut": time.monotonic(), "fin": None, "erreurs": 0}
    verrou = threading.Lock()

    def lire():
        tampon = bytearray(bloc)
        while True:
            with verrou:
                if not fichiers:
                    return
                chemin = fichiers.pop(0)
            try:
                with open(chemin, "rb", buffering=0) as f:
                    while (n := f.readinto(tampon)):
                        with verrou:
                            etat["octets"] += n
            except OSError:
                with verrou:
                    etat["erreurs"] += 1

    fils = [threading.Thread(target=lire, daemon=True) for _ in range(ouvriers)]
    for fil in fils:
        fil.start()

    def finir():
        for fil in fils:
            fil.join()
        etat["fin"] = time.monotonic()
        print(f"prechauffe20 {etat['octets']/2**30:.1f} Gio en {etat['fin']-etat['debut']:.0f} s, "
              f"{etat['erreurs']} erreurs", flush=True)

    threading.Thread(target=finir, daemon=True).start()
    return etat

etat_prechauffe20 = prechauffer20()
'''


def preparer_qualification20(source, destination, revision, *, racine, moteur=MOTEUR_A20,
                             slug="gga-phase20-qualification"):
    """The phase 19 qualification notebook of a frozen revision, with the A20 launch and the weight prefetch."""
    empreintes = preparer19(source, destination, revision, "qualification", moteur=moteur, slug=slug)
    fichier = destination/(slug+".ipynb")
    notebook = json.loads(fichier.read_text(encoding="utf8"))
    notebook["cells"].insert(1, cellule18("phase20-prechauffe", PRECHAUFFE20))
    fichier.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    empreintes.update(prechauffe=True, racine_code=str(racine),
                      cellules=[c["id"] for c in notebook["cells"]])
    (destination/"empreintes.json").write_text(json.dumps(empreintes, ensure_ascii=False, indent=2)+"\n",
                                               encoding="utf8")
    return empreintes


def preparer_qualification_agent20(source, destination, revision, code, *, racine, moteur=MOTEUR_A20,
                                   slug="gga-phase20-qualification", phase="20"):
    """The qualification notebook of a candidate: same cells, the gateway serves the given source."""
    empreintes = preparer_qualification20(source, destination, revision, racine=racine, moteur=moteur, slug=slug)
    fichier = destination/(slug+".ipynb")
    notebook = json.loads(fichier.read_text(encoding="utf8"))
    cellule = notebook["cells"][-1]
    corps, _, ancien = cellule["source"].rpartition("etat19 = campagne19(")
    assert corps and "'qualification'" in ancien
    empreinte = empreinte20(code)
    paquet = base64.b64encode(zlib.compress(code.encode(), 9)).decode()
    # Only the candidate is embedded, compressed: the gateway never plays the 11C witness.
    cellule["source"] = corps+(
        "import base64, hashlib, zlib\n"
        f"code20 = zlib.decompress(base64.b64decode({paquet!r})).decode()\n"
        f"assert hashlib.sha256(code20.encode()).hexdigest() == {empreinte!r}\n"
        f"etat20 = campagne19({revision!r}, {{{phase!r}: {empreinte!r}}}, {{{phase!r}: code20}}, {dict(moteur)!r}, "
        f"Path('/kaggle/working'), 'qualification', debut19, {tuple(empreintes['graines'])!r}, phase={phase!r})\n")
    compile(cellule["source"], "gga-phase19.py", "exec")
    fichier.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    empreintes.update(bras={phase: empreinte})
    (destination/"empreintes.json").write_text(json.dumps(empreintes, ensure_ascii=False, indent=2)+"\n",
                                               encoding="utf8")
    return empreintes


def code_revision20(depot, revision, appel="from notebooks.generer_phase19 import code19; print(code19(), end='')"):
    """The agent source a frozen revision built, read from a temporary worktree of that revision."""
    depot = Path(depot)
    with tempfile.TemporaryDirectory(prefix="gga20-") as dossier:
        arbre = Path(dossier)/"arbre"
        subprocess.run(["git", "-C", str(depot), "worktree", "add", "--detach", str(arbre), revision],
                       check=True, capture_output=True)
        try:
            sortie = subprocess.run([str(depot/".venv/bin/python"), "-E", "-c",
                                     "import sys; sys.path.insert(0, '.'); "+appel],
                                    cwd=arbre, check=True, capture_output=True, text=True)
        finally:
            subprocess.run(["git", "-C", str(depot), "worktree", "remove", "--force", str(arbre)],
                           check=True, capture_output=True)
    return sortie.stdout


def empreinte20(texte):
    return hashlib.sha256(texte.encode()).hexdigest()


# The frozen references of the extended benchmark: the 11C witness and the two Phase 19 revisions as tested.
REVISIONS20 = {"p19c1": ("38365df", "7fc01be74722617c5df16df20778bca390eb645185bf238fa704ad640c204810"),
               "p19c3": ("476c06d", "2ff93fb11f9c9aa2ae09e9cf264109b01200303ad826841338093b3c8778a0f0")}
BLOCS_BANC20 = (*BLOCS_BANC19, "evaluation/banc_elargi20.py", "evaluation/phase20_gpu.py")


def codes_references20(depot=RACINE11):
    """The three frozen arms, each checked against the fingerprint it was tested under."""
    temoin = agent_phase11_code()
    if empreinte20(temoin) != REFERENCES13[TEMOIN18]:
        raise ValueError("Témoin 11C divergent")
    codes = {TEMOIN18: temoin}
    for bras, (revision, attendu) in REVISIONS20.items():
        codes[bras] = code_revision20(depot, revision)
        if empreinte20(codes[bras]) != attendu:
            raise ValueError(f"{bras} divergent de {revision}")
    return codes


def cellule_jeux20(racine):
    """A cell that writes the new games' files under /kaggle/working/jeux_banc20."""
    racine = Path(racine)
    fichiers = {p.relative_to(racine).as_posix(): p.read_text(encoding="utf8")
                for p in sorted(racine.rglob("*")) if p.is_file() and p.suffix in (".html", ".js")}
    texte = (f"from pathlib import Path\nfichiers_jeux20 = {fichiers!r}\n"
             "for nom, contenu in fichiers_jeux20.items():\n"
             "    cible = Path('/kaggle/working/jeux_banc20')/nom\n"
             "    cible.parent.mkdir(parents=True, exist_ok=True)\n"
             "    cible.write_text(contenu, encoding='utf8')\n")
    return cellule18("phase20-jeux", texte), {n: empreinte20(c) for n, c in fichiers.items()}


def preparer_banc20(source, destination, revision, volet, codes, *, moteur=MOTEUR_A20, slug=None):
    """Private benchmark notebook: one part of the extended benchmark, every frozen arm, one engine boot."""
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellules = {c["id"]: c for c in notebook["cells"]}
    assert meta["machine_shape"] == "NvidiaRtxPro6000"
    slug = slug or f"gga-phase20-{volet}"
    meta.pop("id_no", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb", is_private=True,
                enable_internet=False, kernel_sources=[],
                dataset_sources=["carsonrodrigues/py312-portable", *NAVIGATEUR18, V253],
                model_sources=[x for x in (moteur["modele"], moteur.get("brouillon")) if x])
    hashes = {bras: empreinte20(code) for bras, code in codes.items()}
    corps = "\n".join(aplatir15b(RACINE11/chemin, ("agent.", "evaluation.", "outils.")) for chemin in BLOCS_BANC20)
    bras = tuple(codes)
    # The three arms share most of their source: compressed, the notebook stays far below the push size limit.
    paquets = {b: base64.b64encode(zlib.compress(c.encode(), 9)).decode() for b, c in codes.items()}
    appel = ("import base64, zlib\n"
             f"codes20 = {{b: zlib.decompress(base64.b64decode(p)).decode() for b, p in {paquets!r}.items()}}\n"
             f"assert {{b: hashlib.sha256(c.encode()).hexdigest() for b, c in codes20.items()}} == {hashes!r}\n"
             f"etat20 = campagne20({revision!r}, {hashes!r}, codes20, {dict(moteur)!r}, Path('/kaggle/working'), "
             f"{volet!r}, debut20, bras={bras!r}, racine=Path('/kaggle/working/jeux_banc20'))\n")
    jeux, empreintes_jeux = cellule_jeux20(RACINE11/"evaluation/jeux_banc20")
    notebook["cells"] = [cellule18("phase20-chrono", "from time import monotonic\ndebut20 = monotonic()\n"),
                         cellule18("phase20-prechauffe", PRECHAUFFE20), cellules["gga-setup"],
                         cellules["gga-phase13-chromium"], jeux,
                         cellule18("gga-phase20", "import sys\nfrom pathlib import Path\n"+corps+"\n"+appel)]
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "volet": volet, "bras": hashes, "moteur": moteur["nom"],
                  "modeles": meta["model_sources"], "jeux_de_donnees": meta["dataset_sources"],
                  "jeux_banc20": empreintes_jeux,
                  "figes": {f: hashlib.sha256((RACINE11/f).read_bytes()).hexdigest() for f in FIGES19}}
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta), ("empreintes.json", empreintes)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return empreintes


# A random agent for the CPU smoke run of the new games in the SDK's own Chromium: no model, no GPU.
AGENT_FUMEE20 = """
import random
from gga.protocol import Action


class Agent:
    def __init__(self):
        self.r = random.Random(20)

    def step(self, obs, tools):
        w, h = obs.info.get("width", 1600), obs.info.get("height", 1000)
        c = self.r.random()
        if c < .35:
            touche = self.r.choice(["Enter", "Space", "x", "1", "2", "r", "ArrowLeft", "ArrowRight", "ArrowUp",
                                    "ArrowDown"])
            return Action("press_key", {"key": touche, "hold_ms": 150})
        if c < .55:
            return Action("click", {"x": self.r.randrange(w), "y": self.r.randrange(h)})
        if c < .65:
            return Action("click", {"x": w // 2, "y": int(h * .56)})
        if c < .9:
            touche = self.r.choice(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d"])
            return Action("hold_keys", {"keys": [touche], "duration_ms": 400})
        return Action("skip", {})
"""


def preparer_fumee20(source, destination, *, secondes=30, slug="gga-phase20-fumee"):
    """CPU smoke notebook: each new game played by a random agent through score_ep20, with HTML traces."""
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellules = {c["id"]: c for c in notebook["cells"]}
    meta.pop("id_no", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb", is_private=True,
                enable_internet=False, enable_gpu=False, kernel_sources=[], model_sources=[],
                dataset_sources=["carsonrodrigues/py312-portable", *NAVIGATEUR18])
    meta.pop("machine_shape", None)
    corps = "\n".join(aplatir15b(RACINE11/chemin, ("agent.", "evaluation.", "outils.")) for chemin in BLOCS_BANC20)
    appel = f"""
sortie20 = Path('/kaggle/working')
(sortie20/'fumee20.py').write_text({AGENT_FUMEE20!r}, encoding='utf8')
installer20(Path('/kaggle/working/jeux_banc20'))
resultats20 = {{}}
for jeu20 in JEUX_INEDITS20:
    try:
        with (sortie20/f'fumee20-{{jeu20}}.jsonl').open('w', encoding='utf8') as flux20:
            ep20 = score_ep20(jeu20, 40507, sortie20/'fumee20.py', sortie20/f'fumee20-{{jeu20}}.log',
                              secondes={secondes}, observateur=TraceEpisode14(flux20))
        with (sortie20/f'fumee20-{{jeu20}}.jsonl').open(encoding='utf8') as flux20:
            tracer_html((json.loads(l) for l in flux20), sortie20/f'fumee20-{{jeu20}}.html', titre=jeu20)
        ep20.pop('stats', None)
    except Exception as exc20:
        ep20 = {{'erreur': f'{{type(exc20).__name__}}: {{exc20}}'}}
    resultats20[jeu20] = ep20
    print(json.dumps({{jeu20: ep20}}, ensure_ascii=False, default=str), flush=True)
(sortie20/'phase20-fumee.json').write_text(json.dumps(resultats20, ensure_ascii=False, indent=2, default=str))
"""
    jeux, empreintes_jeux = cellule_jeux20(RACINE11/"evaluation/jeux_banc20")
    notebook["cells"] = [cellules["gga-setup"], cellules["gga-phase13-chromium"], jeux,
                         cellule18("gga-phase20-fumee", "import sys, json\nfrom pathlib import Path\n"+corps+"\n"+appel)]
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return {"jeux_banc20": empreintes_jeux, "secondes": secondes}


# B20: the REAP-307 NVFP4 checkpoint launched directly without its MTP head, which v312 builds with 307 experts
# where the checkpoint keeps 512 (the crash and relaunch that cost the B19 boot).
MOTEUR_B20 = {k: v for k, v in MOTEURS19[1].items() if k != "arguments_mtp"}
MOTEUR_B20.update(nom="B20-nvfp4-reap307-v312-sans-mtp", demarrage_attendu_s=540)


def preparer_sonde20(source, destination, revision, *, moteurs=(MOTEUR_B20, MOTEUR_A20), budget_s=3000,
                     slug="gga-phase20-sonde", prechauffe="/kaggle/input/models/driessmit1"):
    """Engine probe: captures of the public and new games, then each engine booted in turn under the Phase 19
    measurements (one-line latency per side, controller synthesis, live SDK age)."""
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellules = {c["id"]: c for c in notebook["cells"]}
    meta.pop("id_no", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb", is_private=True,
                enable_internet=False, kernel_sources=[],
                dataset_sources=list(dict.fromkeys(["carsonrodrigues/py312-portable", *NAVIGATEUR18,
                                                    *(V312 if m["roues"].endswith("v312") else V253 for m in moteurs)])),
                model_sources=list(dict.fromkeys(x for m in moteurs for x in (m["modele"], m.get("brouillon")) if x)))
    reference = reference19()
    corps = "\n".join(aplatir15b(RACINE11/chemin, ("agent.", "evaluation.", "outils.")) for chemin in BLOCS_BANC20)
    appel = f"""
from gga.game import Game
from gga.protocol import tools
from gga.spec import load_games
installer20(Path('/kaggle/working/jeux_banc20'))
ref20 = type(sys)("agent_ref20")
sys.modules[ref20.__name__] = ref20
exec(compile({reference!r}, "agent_ref20.py", "exec"), ref20.__dict__)
jeux20 = sorted(s.id for s in load_games().values() if s.published)+list(JEUX_INEDITS20)
etat20 = sonder19({list(moteurs)!r}, ref20, tools, Game, jeux20, "/kaggle/working", debut20, budget_s={budget_s})
etat20["revision"] = {revision!r}
Path("/kaggle/working/phase20-sonde.json").write_text(json.dumps(etat20, ensure_ascii=False, indent=2), encoding="utf8")
"""
    jeux, empreintes_jeux = cellule_jeux20(RACINE11/"evaluation/jeux_banc20")
    notebook["cells"] = [cellule18("phase20-chrono", "from time import monotonic\ndebut20 = monotonic()\n"),
                         cellule18("phase20-prechauffe", PRECHAUFFE20.replace("prechauffer20()",
                                                                              f"prechauffer20({prechauffe!r})")),
                         cellules["gga-setup"], cellules["gga-phase13-chromium"], jeux,
                         cellule18("gga-phase20-sonde", "import sys, json\nfrom pathlib import Path\n"+corps+"\n"+appel)]
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "nature": "sonde", "moteurs": [m["nom"] for m in moteurs],
                  "modeles": meta["model_sources"], "jeux_de_donnees": meta["dataset_sources"], "budget_s": budget_s,
                  "reference_sha256": empreinte20(reference), "jeux_banc20": empreintes_jeux,
                  "figes": {f: hashlib.sha256((RACINE11/f).read_bytes()).hexdigest() for f in FIGES19}}
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta), ("empreintes.json", empreintes)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return empreintes


# Frame corpus for the offline development of the avatar tracker: every observation of a short episode per game,
# with the keys held and the reply sent at each tick. The input policy is generic (start inputs, then held
# direction keys, clicks and idle spans); it reads nothing game-specific.
CORPUS20 = """
import io, os, random
from PIL import Image
from gga.game import Game
from gga.spec import load_games

DEPARTS20 = (("press_key", {"key": "Enter"}), ("press_key", {"key": "Space"}), ("click", None),
             ("press_key", {"key": "x"}), ("click", .56))
TOUCHES20 = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a", "d", "w", "s")


def corpus20(jeu, graine, secondes, racine):
    os.environ["GGA_SEED"] = str(graine)
    rng = random.Random(graine)
    dossier = Path(racine)/jeu
    dossier.mkdir(parents=True, exist_ok=True)
    partie, lignes, i, tour = Game(jeu), [], 0, 0
    try:
        partie.initialize({"minutes": secondes/60, "wall_s": secondes+85})
        while not partie.is_terminal():
            obs = partie.get_observation()
            if partie.is_terminal() or obs.info.get("remaining_s") == 0:
                break
            w, h = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
            if obs.image:
                with Image.open(io.BytesIO(obs.image)) as image:
                    image.convert("RGB").resize((448, round(448*h/w))).save(dossier/f"{i:04d}.jpg", quality=82)
            if obs.program_left_s > .05:
                outil, params = "skip", {}
            elif obs.elapsed_s < 5 or tour % 40 < 3:
                outil, params = DEPARTS20[tour % len(DEPARTS20)]
                if outil == "click":
                    params = {"x": w//2, "y": int(h*(params or .5))}
                tour += 1
            else:
                tirage = rng.random()
                if tirage < .62:
                    outil, params = "hold_keys", {"keys": [rng.choice(TOUCHES20)],
                                                  "duration_ms": rng.choice((200, 400, 600, 1000))}
                elif tirage < .72:
                    outil, params = "press_key", {"key": rng.choice(TOUCHES20[:4]), "hold_ms": 100}
                elif tirage < .84:
                    outil, params = "click", {"x": rng.randrange(w), "y": rng.randrange(h)}
                elif tirage < .90:
                    outil, params = "move", {"x": rng.randrange(w), "y": rng.randrange(h)}
                else:
                    outil, params = "wait", {"duration_ms": rng.choice((400, 800))}
                tour += 1
            recu = partie.handle_tool(outil, params)
            lignes.append({"i": i, "t": obs.elapsed_s, "frame": obs.frame, "held": obs.held, "outil": outil,
                           "params": params, "ok": recu.get("ok"), "effet_frame": recu.get("frame"),
                           "meilleur": partie.best_value})
            i += 1
    finally:
        partie.stop()
    (dossier/"index.json").write_text(json.dumps({"jeu": jeu, "graine": graine, "largeur": w, "hauteur": h,
        "description": obs.info.get("description"), "controls": obs.info.get("controls"), "lignes": lignes}))
    return len(lignes)
"""


def preparer_corpus20(source, destination, *, secondes=60, graine=20031, slug="gga-phase20-corpus"):
    """CPU notebook that records the frame corpus of the 4 public and the 7 new games."""
    meta = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/meta["code_file"]).read_bytes())
    cellules = {c["id"]: c for c in notebook["cells"]}
    meta.pop("id_no", None)
    meta.pop("machine_shape", None)
    meta.update(id="matteobiyikli/"+slug, title=slug.replace("-", " "), code_file=slug+".ipynb", is_private=True,
                enable_internet=False, enable_gpu=False, kernel_sources=[], model_sources=[],
                dataset_sources=["carsonrodrigues/py312-portable", *NAVIGATEUR18])
    corps = "\n".join(aplatir15b(RACINE11/chemin, ("agent.", "evaluation.", "outils.")) for chemin in BLOCS_BANC20)
    appel = f"""
installer20(Path('/kaggle/working/jeux_banc20'))
bilan_corpus20 = {{}}
for jeu20 in sorted(s.id for s in load_games().values() if s.published)+list(JEUX_INEDITS20):
    try:
        bilan_corpus20[jeu20] = corpus20(jeu20, {graine}, {secondes}, '/kaggle/working/corpus20')
    except Exception as exc20:
        bilan_corpus20[jeu20] = f'{{type(exc20).__name__}}: {{exc20}}'
    print(jeu20, bilan_corpus20[jeu20], flush=True)
import shutil
shutil.make_archive('/kaggle/working/corpus20', 'zip', '/kaggle/working/corpus20')
shutil.rmtree('/kaggle/working/corpus20')
Path('/kaggle/working/phase20-corpus.json').write_text(json.dumps(bilan_corpus20))
"""
    jeux, _ = cellule_jeux20(RACINE11/"evaluation/jeux_banc20")
    notebook["cells"] = [cellules["gga-setup"], cellules["gga-phase13-chromium"], jeux,
                         cellule18("gga-phase20-corpus", "import sys, json\nfrom pathlib import Path\n"+corps+"\n"
                                   + CORPUS20+appel)]
    for cellule in notebook["cells"]:
        cellule.update(outputs=[], execution_count=None)
    destination.mkdir(parents=True, exist_ok=True)
    for nom, contenu in ((meta["code_file"], notebook), ("kernel-metadata.json", meta)):
        (destination/nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return {"secondes": secondes, "graine": graine}


MODULES20 = (*MODULES19, "perception20", "phase20")


def code20():
    """The 17C library, the Phase 18 and 19 agents, then the Phase 20 tracker and agent."""
    code = reference19()+"\n"+"\n".join(aplatir15b(RACINE11/f"agent/{nom}.py", ("agent.",)) for nom in MODULES20)
    code += "\nAgent = AgentPhase20\n"
    compile(code, "phase20-agent.py", "exec")
    return code


def codes_cycle20(depot=RACINE11, temoin="p19c3"):
    """The arms of a Phase 20 cycle: the candidate and one frozen reference replayed as a drift check. The
    other references keep their Jalon 1 episodes, played on the same seeds with the same engine."""
    revision, attendu = REVISIONS20[temoin]
    reference = code_revision20(depot, revision)
    if empreinte20(reference) != attendu:
        raise ValueError(f"{temoin} divergent de {revision}")
    return {temoin: reference, "20": code20()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--slug", default="gga-phase20-qualification")
    a = parser.parse_args()
    print(json.dumps(preparer_qualification20(a.source, a.destination, a.revision, racine=Path.cwd(),
                                              slug=a.slug)))


if __name__ == "__main__":
    main()
