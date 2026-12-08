"""Launch a bounded 125B campaign from a clean, committed revision."""
import argparse
import hashlib
from datetime import datetime
import json
from math import ceil
import os
from pathlib import Path
import re
import shutil
import subprocess

from huggingface_hub import HfApi

from evaluation.bench_hf_rtx6000 import PORT_DIAGNOSTIC24, pack


IMAGE = "mcr.microsoft.com/playwright/python:v1.52.0-noble"
CAMPAGNES = {"23-cycle1":180, "23-cycle2":210, "24-smoke":25, "24-cycle1":210,
             "24-cycle2":270, "24-public":25,
             "25-smoke":25, "25-cycle1":210, "25-cycle2":240, "25-public":25,
             "26-smoke":25, "26-cycle1":210, "26-cycle2":215, "26-public":25,
             "26b-smoke":25, "26b-cycle1":210, "26b-cycle2":220, "26b-public":25,
             "27-micro":32, "27-jam":185, "27-mcore":95, "27-public":65,
             "28-jam":215, "28-mcore":95, "28-public":65, "28-confirm":112, "28-touches":27, "28-latence":42,
             "29-calibration":58, "29-duel-a":150, "29-duel-b":150, "29-mcore":110, "29-vif-a":150, "29-vif-b":150, "29-morceaux":45, "29-zero-a":150, "29-zero-b":150, "29-trio-a":210, "29-trio-b":210,
             "29-final-a":210, "29-final-b":210, "29-final-c":210, "29-final-d":210, "29-mcore-final":150, "29-effort-a":150, "29-effort-b":150, "29-mcore-avant":150, "29-avant-a":210, "29-avant-b":210, "29-avant-c":210, "29-avant-d":210, "29-rupture-a":150, "29-rupture-b":150, "29-vive-a":150}


def reservation25(api, chemin, tarif):
    recu=json.loads(chemin.read_bytes())
    reserve=recu["reserve_usd"]
    ident=re.search(r"\bid=([0-9a-f]{24})\b",recu.get("launch_output",""))
    if ident:
        job=api.inspect_job(job_id=ident[1])
        fin=job.finished_at
        if fin is None and recu.get("annule_utc") and str(job.status.stage).lower() in {"canceled","cancelled"}:
            # the API keeps no end time for a cancelled job: the receipt holds the time its cancel was sent
            fin=datetime.fromisoformat(recu["annule_utc"])
        if fin and job.started_at:
            duree=max(0.,(fin-job.started_at).total_seconds())
            # Settle a completed run conservatively to its next billing minute plus one.
            taux=tarif+(.01/60 if recu.get("port_prive") else 0.)
            return min(reserve,(ceil(duree/60)+1)*taux)
    return reserve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campagne", choices=CAMPAGNES)
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--private-repo", required=True)
    parser.add_argument("--micro", action="store_true")
    parser.add_argument("--cout-deja-reserve", type=float)
    parser.add_argument("--engine-profile", choices=("a20","a24","a27"), default="a20")
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--openjam", type=Path, help="folder of jam games prepared by evaluation.openjam27 or openjam28")
    parser.add_argument("--minutes", type=int, help="shorter time limit than the campaign's own")
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise ValueError("HF_TOKEN absent de l'environnement")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.private_repo, re.ASCII):
        raise ValueError("Invalid private dataset ID")
    cli = shutil.which("hf")
    if not cli:
        raise ValueError("HF CLI is required")
    root = Path(__file__).resolve().parents[1]
    git = shutil.which("git")
    def lire_git(*args):
        return subprocess.check_output([git,*args],cwd=root,text=True).strip()
    if lire_git("status","--porcelain"):
        raise ValueError("Commit or move local changes before packaging")
    revision = lire_git("rev-parse","HEAD")
    phase = args.campagne.split("-",1)[0]
    profil = f"-{args.engine_profile}" if phase in {"24","25","26","26b","27","28","29"} else ""
    run = f"{args.campagne}{profil}-{revision[:7]}"
    work = args.dossier.resolve()
    if work.is_relative_to(root):
        raise ValueError("Store the benchmark evidence outside the repository")
    work.mkdir(parents=True, exist_ok=True)
    billet = work/f"launch-{run}.json"
    if billet.exists():
        raise ValueError(f"{run} already has a launch receipt")
    api = HfApi()
    if api.repo_info(args.private_repo, repo_type="dataset").private is not True:
        raise ValueError("The benchmark dataset must be private")
    if any(j.labels.get("name", "").startswith("gga-"+phase+"-") and str(j.status.stage).lower()
           not in {"completed", "error", "cancelled", "canceled", "failed", "timeout"}
           for j in api.list_jobs()):
        raise ValueError("A job from this phase is still active")
    materiel = next(h for h in api.list_jobs_hardware() if h.name=="rtx-pro-6000")
    if materiel.unit_label != "minute":
        raise ValueError("Unexpected HF Jobs billing unit")
    tarif = materiel.unit_cost_usd
    minutes = CAMPAGNES[args.campagne]
    if args.minutes is not None:
        if not 10 <= args.minutes <= minutes:
            raise ValueError("--minutes can only shorten a campaign")
        minutes = args.minutes
    timeout = f"{minutes}m"
    exposition = args.campagne in {"24-public","25-public","26-public","26b-public","27-public","28-public"}
    reserve = (tarif + (.01/60 if exposition else 0.)) * minutes
    if phase=="24":
        plafond=28.
        reservees=sum(json.loads(p.read_bytes())["reserve_usd"] for p in work.glob("launch-24-*.json"))
    elif phase=="25":
        plafond=24.
        reservees=sum(reservation25(api,p,tarif) for p in work.glob("launch-25-*.json"))
    elif phase=="26":
        plafond=20.
        reservees=sum(reservation25(api,p,tarif) for p in work.glob("launch-26-*.json"))
    elif phase=="26b":
        plafond=20.
        reservees=sum(reservation25(api,p,tarif) for p in work.glob("launch-26b-*.json"))
    elif phase=="27":
        plafond=18.
        reservees=sum(reservation25(api,p,tarif) for p in work.glob("launch-27-*.json"))
    elif phase=="28":
        plafond=24.                                          # 16, then 8 more by the team's decision of 6 December
        reservees=sum(reservation25(api,p,tarif) for p in work.glob("launch-28-*.json"))
    elif phase=="29":
        plafond=20.                                          # what the HF account is believed to hold; Modal after it
        reservees=sum(reservation25(api,p,tarif) for p in work.glob("launch-29-*.json"))
    else:
        plafond=25.
        if args.cout_deja_reserve is None:
            parser.error("--cout-deja-reserve is required for Phase 23")
        reservees=args.cout_deja_reserve
    if not 0 <= reservees <= plafond-reserve:
        raise ValueError("Campaign spending cap would be exceeded")
    paquet = work/f"{run}.tar.gz"
    manifeste=pack(paquet, revision, campaign=args.campagne, micro=args.micro,
                   engine_profile=args.engine_profile, multi=args.multi, openjam=args.openjam)
    with paquet.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    bootstrap = (root/"evaluation/hf_rtx6000.sh").read_bytes().replace(b"\r\n", b"\n")
    bootstrap_sha = hashlib.sha256(bootstrap).hexdigest()
    script = f"scripts/hf_rtx6000-{bootstrap_sha[:12]}.sh"
    remote = f"bundles/{paquet.name}"
    for source, chemin in ((str(paquet), remote), (bootstrap, script)):
        api.upload_file(path_or_fileobj=source, path_in_repo=chemin, repo_id=args.private_repo,
                        repo_type="dataset", commit_message=run)
    py = (
        "import hashlib; from huggingface_hub import HfApi, hf_hub_download; "
        f"assert HfApi().repo_info('{args.private_repo}', repo_type='dataset').private is True; "
        f"p=hf_hub_download('{args.private_repo}','{script}',repo_type='dataset'); "
        "data=open(p,'rb').read(); "
        f"assert hashlib.sha256(data).hexdigest()=='{bootstrap_sha}'; "
        "open('/tmp/hf_rtx6000.sh','wb').write(data)"
    )
    bash = (
        "set -euo pipefail; "
        "PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --disable-pip-version-check --quiet huggingface_hub==2.5.0; "
        f'python3 -c "{py}"; bash /tmp/hf_rtx6000.sh {args.private_repo} {remote} {sha} {run} duel'
    )
    cmd = [cli, "jobs", "run", "--flavor", "rtx-pro-6000", "--timeout", timeout, "--secrets", "HF_TOKEN",
           "--name", f"gga-{run}", "-d"]
    if exposition:
        cmd += ["--expose", str(PORT_DIAGNOSTIC24)]
    cmd += ["--", IMAGE, "bash", "-lc", bash]
    recu = {"run_id":run, "revision":revision, "timeout":timeout, "reserve_usd":reserve,
            "bundle_sha256":sha, "etat":"envoi_en_cours","port_prive":exposition,
            "memoire_visuelle_blocs":args.multi,"mode_reflechi25":not args.micro,"sources_sha256":manifeste["arms"]}
    with billet.open("x", encoding="utf-8") as file:
        file.write(json.dumps(recu, indent=2)+"\n")
    resultat = subprocess.run(cmd, text=True, capture_output=True)
    if resultat.returncode:
        detail = resultat.stderr.replace(os.environ["HF_TOKEN"], "[redacted]").strip()
        raise SystemExit(detail[-1500:] or f"HF CLI exited with {resultat.returncode}")
    sortie = resultat.stdout.replace(os.environ["HF_TOKEN"], "[redacted]").strip()
    recu.update(launch_output=sortie, etat="lance")
    billet.write_text(json.dumps(recu, indent=2)+"\n", encoding="utf-8")
    print(sortie)


if __name__ == "__main__":
    main()
