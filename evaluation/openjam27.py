"""Real web games for the independent bench harness: the open-source jam games of a public test set.

The games and their score readers belong to the test set (alexchilton/gga-open-jam-games-test-set: js13k jam
games copied from their GitHub repositories with their licences, and one score reader per game). Nothing of
them is stored in this repository. On the machine that holds the test set and the competition SDK,

    python -m evaluation.openjam27 <test set folder> <SDK folder> <output folder> [game ...]

copies the chosen games into the output folder, applies the test set's own readers to the copies (their pinned
text replacements, then the reader's body under the name this bench reads scores from) and writes jeux.json.
That folder goes into a bench bundle; in the job the games are served over HTTP from it and played in the
bench's own browser harness, next to the model: no model call crosses a home network.

A score is normalised as the test set does: (raw - idle) / (reference - idle), clipped to [0, 1], where the
reference is the best of a random agent and a few fixed policies in two minutes. It is a weak reference: 1.0
here means "as good as random input", and the unclipped ratio is kept beside it. A game the test set gives no
reference for is compared by its raw value only.
"""
import argparse
import functools
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MARQUE27 = "/*reader-body*/"
PORT_JEUX27 = 19027
# Fifteen games over the kinds the hidden games are said to cover (action, platform, puzzle, shooter, racing,
# arcade, economy), keyboard and mouse. Chosen before any agent of this project ever played one of them.
ECHANTILLON27 = ("far_from_ground_control", "pulse", "gauntlet_13c", "cat_out", "backspace_figadore",
                 "falling_down", "terraform", "glitched_15", "radius_raid", "starship_toggle", "roads",
                 "rainbow_dash", "stay_off_the_line", "rainbow_right_there", "unicorn_castle_defense")


def _lecteurs(jeu_de_test, sdk):
    """The test set's reader table, with each reader's body left bare (the SDK's own wrapper is not kept)."""
    sys.path.insert(0, str(sdk))
    ancien = Path.cwd()
    os.chdir(sdk)                                            # the test set's module imports the SDK from the cwd
    try:
        import gga.state as etat
        etat.reader_js = lambda corps: MARQUE27+corps
        spec = importlib.util.spec_from_file_location("extra_games27", Path(jeu_de_test)/"tools"/"extra_games.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import gga.readers as lecteurs
        return dict(lecteurs.READERS)
    finally:
        os.chdir(ancien)


def _corps(ajout):
    """The reader's body out of what the test set appends to a file."""
    ajout = ajout.strip()
    if ajout.startswith("<script>"):
        ajout = ajout[len("<script>"):-len("</script>")]
    if not ajout.startswith(MARQUE27):
        raise ValueError("Unexpected reader text")
    return ajout[len(MARQUE27):]


def preparer(jeu_de_test, sdk, sortie, jeux=ECHANTILLON27):
    jeu_de_test, sortie = Path(jeu_de_test).resolve(), Path(sortie).resolve()
    source = jeu_de_test/"data"/"extra_games"
    fiches = json.loads((source/"games_extra.json").read_bytes())["games"]
    lecteurs = _lecteurs(jeu_de_test, Path(sdk).resolve())
    if sortie.exists():
        shutil.rmtree(sortie)
    specs = {}
    for jeu in jeux:
        fiche, lecteur = fiches[jeu], lecteurs[jeu]
        dossier = Path(fiche["entry"]).parts[:2]             # <Genre>/<slug>
        racine = source.joinpath(*dossier)
        shutil.copytree(racine, sortie/"jeux"/jeu)
        for crochet in lecteur.hooks:
            relatif = Path(crochet.path).relative_to(Path(*dossier))
            fichier = sortie/"jeux"/jeu/relatif
            data = fichier.read_bytes()
            if hashlib.sha256(data).hexdigest() != crochet.sha256:
                raise ValueError(f"{jeu}: {relatif} is not the file the reader was written for")
            texte = data.decode("utf-8")
            for ancre, remplacement in crochet.replace:
                if texte.count(ancre) < 1:
                    raise ValueError(f"{jeu}: reader anchor missing in {relatif}")
                texte = texte.replace(ancre, remplacement, 1)
            if crochet.append:
                lire = ("globalThis.__ggaGroundTruthRead=()=>{try{const v=(()=>{"+_corps(crochet.append)
                        + "})();return v||{state:'loading',value:0};}catch(e){return {state:'loading',value:0};}};")
                if crochet.append.strip().startswith("<script>"):
                    balise = f"<script>{lire}</script>"
                    texte = texte.replace("</body>", balise+"</body>", 1) if "</body>" in texte else texte+balise
                else:
                    texte += "\n;"+lire+"\n"
            fichier.write_text(texte, encoding="utf-8", newline="")
        notation = fiche.get("scoring") or None
        specs[jeu] = {"description": fiche["description"], "controls": fiche["controls"], "genre": fiche["genre"],
                      "entry": (Path("jeux")/jeu/Path(fiche["entry"]).relative_to(Path(*dossier))).as_posix(),
                      "http": True, "licence": fiche.get("license"), "source": fiche.get("source"),
                      "scoring": None if notation is None else {"reference": notation["reference"],
                                                                "idle": notation["idle"]}}
    (sortie/"jeux.json").write_text(json.dumps(specs, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    return specs


def fichiers(dossier):
    """{path in a bundle: bytes} of a prepared folder, and its game specs."""
    dossier = Path(dossier).resolve()
    specs = json.loads((dossier/"jeux.json").read_bytes())
    contenu = {("openjam/"+f.relative_to(dossier).as_posix()): f.read_bytes()
               for f in sorted(dossier.rglob("*")) if f.is_file()}
    for spec in specs.values():
        spec["entry"] = "openjam/"+spec["entry"]
    return contenu, specs


def normaliser(brut, notation):
    """(score in [0, 1], unclipped ratio) as the test set computes it; (None, None) without a reference."""
    if brut is None or not notation or notation["reference"] <= notation["idle"]:
        return None, None
    rapport = (brut-notation["idle"])/(notation["reference"]-notation["idle"])
    return min(1., max(0., rapport)), rapport


class _Muet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def servir(racine, port=PORT_JEUX27):
    """Serve a bundle's files on the loopback interface; returns the server (shutdown() ends it)."""
    serveur = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(_Muet, directory=str(racine)))
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    return serveur


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jeu_de_test", type=Path)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("jeux", nargs="*")
    args = parser.parse_args()
    specs = preparer(args.jeu_de_test, args.sdk, args.sortie, tuple(args.jeux) or ECHANTILLON27)
    print(json.dumps({jeu: spec["scoring"] for jeu, spec in specs.items()}, ensure_ascii=False))
