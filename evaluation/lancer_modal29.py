"""Send a bench campaign of Phase 29 to Modal (the job of evaluation.modal_banc29) and keep a launch receipt.

    python -m evaluation.lancer_modal29 <campaign> <evidence folder> [--openjam <prepared games>] [--tranche k/n]
                                        [--minutes N]

The bundle is the one the HF launcher packs. No credential is sent: the bundle goes into the job's image from this
computer, and the evidence comes back through the Modal volume `gga-banc29` (folder <run id>), read with
`modal volume get gga-banc29 <run id> <local folder>`.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from evaluation.bench_hf_rtx6000 import pack
from evaluation.modal_banc29 import CARTE29, COEURS29, MEMOIRE_MIO29, VOLUME29

# minutes a job may last: the engine's start (some eight minutes), then the campaign or its slice
CAMPAGNES29 = {"29-calibration": 40, "29-duel-a": 95, "29-duel-b": 95, "29-mcore": 105, "29-vif-a": 95, "29-vif-b": 95,
               "29-morceaux": 35, "29-zero-a": 95, "29-zero-b": 95,
               "29-trio-a": 95, "29-trio-b": 95, "29-final-a": 100, "29-final-b": 100, "29-final-c": 100, "29-final-d": 100,
               "29-mcore-final": 100, "29-effort-a": 100, "29-effort-b": 100,
               "29-mcore-avant": 100, "29-avant-a": 115, "29-avant-b": 115,
               "29-avant-c": 115, "29-avant-d": 115, "29-rupture-a": 80, "29-rupture-b": 80, "29-vive-a": 80}
GPU_USD_S29 = .000942            # Modal's price of the card a second, as published; processors and memory come on top
CARTES_MAX29 = 9                 # jobs at once, one card each: the workspace allows ten cards at a time


def en_cours29(liste):
    """Jobs still running in the output of `modal app list --json`."""
    return sum("stopped" not in str(app.get("state", "")) for app in json.loads(liste or "[]"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campagne", choices=CAMPAGNES29)
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--openjam", type=Path, help="folder of jam games prepared by evaluation.openjam27 or openjam28")
    parser.add_argument("--tranche", default="", help="k/n: one game in n of the campaign")
    parser.add_argument("--minutes", type=int, help="another time limit than the campaign's own")
    args = parser.parse_args()
    if args.tranche and not re.fullmatch(r"\d+/\d+", args.tranche):
        raise ValueError("--tranche is written k/n")
    cli = shutil.which("modal")
    if not cli:
        raise ValueError("The Modal CLI is required")
    liste = subprocess.run([cli, "app", "list", "--json"], text=True, capture_output=True, encoding="utf-8", errors="replace")
    if liste.returncode or en_cours29(liste.stdout) >= CARTES_MAX29:
        raise ValueError(f"{CARTES_MAX29} jobs are running already (or the list could not be read): wait for one to end")
    root = Path(__file__).resolve().parents[1]
    git = shutil.which("git")

    def lire_git(*commande):
        return subprocess.check_output([git, *commande], cwd=root, text=True).strip()
    if lire_git("status", "--porcelain"):
        raise ValueError("Commit or move local changes before packaging")
    revision = lire_git("rev-parse", "HEAD")
    suffixe = "-t"+args.tranche.replace("/", "de") if args.tranche else ""
    run = f"{args.campagne}-modal-{revision[:7]}{suffixe}"
    work = args.dossier.resolve()
    if work.is_relative_to(root):
        raise ValueError("Store the benchmark evidence outside the repository")
    work.mkdir(parents=True, exist_ok=True)
    billet = work/f"launch-{run}.json"
    if billet.exists():
        raise ValueError(f"{run} already has a launch receipt")
    minutes = args.minutes or CAMPAGNES29[args.campagne]
    paquet = work/f"{run}.tar.gz"
    manifeste = pack(paquet, revision, campaign=args.campagne, engine_profile="a27", openjam=args.openjam)
    with paquet.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    recu = {"run_id": run, "revision": revision, "fournisseur": "modal", "carte": CARTE29, "coeurs": COEURS29,
            "memoire_mio": MEMOIRE_MIO29, "volume": VOLUME29, "timeout": f"{minutes}m", "tranche": args.tranche,
            "reserve_carte_usd": round(60*minutes*GPU_USD_S29, 3), "bundle_sha256": sha, "etat": "envoi_en_cours",
            "sources_sha256": manifeste["arms"]}
    with billet.open("x", encoding="utf-8") as file:
        file.write(json.dumps(recu, indent=2)+"\n")
    cmd = [cli, "run", "--detach", str(root/"evaluation"/"modal_banc29.py"), "--run", run]
    if args.tranche:
        cmd += ["--tranche", args.tranche]
    env = {**os.environ, "GGA_PAQUET": str(paquet), "GGA_MINUTES": str(minutes), "PYTHONIOENCODING": "utf-8"}
    env.pop("HF_TOKEN", None)                                # nothing of this launch needs it
    resultat = subprocess.run(cmd, text=True, capture_output=True, env=env, cwd=root, encoding="utf-8", errors="replace")
    if resultat.returncode:
        raise SystemExit((resultat.stderr or resultat.stdout).strip()[-1500:] or f"Modal CLI exited with {resultat.returncode}")
    ligne = next((l for l in resultat.stdout.splitlines() if l.startswith("id=")), resultat.stdout.strip()[-300:])
    recu.update(launch_output=ligne, etat="lance")
    billet.write_text(json.dumps(recu, indent=2)+"\n", encoding="utf-8")
    print(ligne)


if __name__ == "__main__":
    main()
