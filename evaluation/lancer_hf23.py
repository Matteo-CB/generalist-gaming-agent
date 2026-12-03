"""Launch a bounded Phase 23 campaign from a clean, committed revision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from huggingface_hub import HfApi

from evaluation.bench_hf_rtx6000 import pack


IMAGE = "mcr.microsoft.com/playwright/python:v1.52.0-noble"
CAMPAGNES = {"23-cycle1": 180, "23-cycle2": 210}
PLAFOND = 25.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campagne", choices=CAMPAGNES)
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--private-repo", required=True)
    parser.add_argument("--micro", action="store_true")
    parser.add_argument("--cout-deja-reserve", type=float, required=True)
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise ValueError("HF_TOKEN absent de l'environnement")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.private_repo, re.ASCII):
        raise ValueError("Invalid private dataset ID")
    cli = shutil.which("hf")
    if not cli:
        raise ValueError("HF CLI is required")
    root = Path(__file__).resolve().parents[1]
    git = subprocess.check_output
    if git(["git", "status", "--porcelain"], cwd=root).strip():
        raise ValueError("Commit or move local changes before packaging")
    revision = git(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    run = f"{args.campagne}-{revision[:7]}"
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
    if any(j.labels.get("name", "").startswith("gga-23-") and str(j.status.stage).lower()
           not in {"completed", "error", "cancelled", "canceled", "failed", "timeout"}
           for j in api.list_jobs()):
        raise ValueError("A Phase 23 job is still active")
    materiel = next(h for h in api.list_jobs_hardware() if h.name=="rtx-pro-6000")
    if materiel.unit_label != "minute":
        raise ValueError("Unexpected HF Jobs billing unit")
    tarif = materiel.unit_cost_usd
    minutes = CAMPAGNES[args.campagne]
    timeout = f"{minutes}m"
    reserve = tarif * minutes
    if not 0 <= args.cout_deja_reserve <= PLAFOND-reserve:
        raise ValueError("Phase 23 cap would be exceeded")
    paquet = work/f"{run}.tar.gz"
    pack(paquet, revision, campaign=args.campagne, micro=args.micro)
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
           "--name", f"gga-{run}", "-d", "--", IMAGE, "bash", "-lc", bash]
    resultat = subprocess.run(cmd, text=True, capture_output=True)
    if resultat.returncode:
        detail = resultat.stderr.replace(os.environ["HF_TOKEN"], "[redacted]").strip()
        raise SystemExit(detail[-1500:] or f"HF CLI exited with {resultat.returncode}")
    sortie = resultat.stdout.replace(os.environ["HF_TOKEN"], "[redacted]").strip()
    recu = {"run_id": run, "revision": revision, "timeout": timeout, "reserve_usd": reserve,
            "bundle_sha256": sha, "launch_output": sortie}
    billet.write_text(json.dumps(recu, indent=2)+"\n", encoding="utf-8")
    print(sortie)


if __name__ == "__main__":
    main()
