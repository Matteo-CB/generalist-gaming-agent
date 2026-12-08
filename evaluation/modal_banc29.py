"""The bench job of evaluation.bench_hf_rtx6000 on Modal: the same bundle, the same engine, the same card.

The job is the one the HF launcher sends (the bundle packed by `pack`, played by bench_hf_rtx6000.py), on Modal's
RTX PRO 6000. Nothing of it needs a credential: the bundle is put into the image from this computer, the weights
and the wheels are public and fetched without a token, and what the job leaves is written to a Modal volume
instead of the private dataset (`--evidence-dir`).

    GGA_PAQUET=<bundle.tar.gz> GGA_MINUTES=<limit> modal run --detach evaluation/modal_banc29.py --run <run id> [--tranche k/n]

evaluation.lancer_modal29 packs the bundle, writes the launch receipt and runs that line. A job on Modal's GPUs
may be taken back and started again: `--tranche k/n` plays one game in n, so that a long duel is sent as several
short jobs.
"""
import os
import subprocess
import sys
import tarfile
import time

import modal

VOLUME29 = "gga-banc29"
POIDS29 = "gga-poids-a27"                                                # the public weights, fetched once (eight minutes
                                                                         # of a first job went into fetching them)
IMAGE29 = "mcr.microsoft.com/playwright/python:v1.52.0-noble"          # the image of the HF job
CARTE29 = "RTX-PRO-6000"
# The engine keeps a table in the host's memory: 55 GiB seen in a running job (free, ps). Reserved: a little under
# that, with room above; Modal bills the larger of what is reserved and what is used.
COEURS29, MEMOIRE_MIO29 = 8., (49152, 131072)

app = modal.App("gga-banc29")
sorties = modal.Volume.from_name(VOLUME29, create_if_missing=True)
poids = modal.Volume.from_name(POIDS29, create_if_missing=True)
image = (modal.Image.from_registry(IMAGE29)
         .env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})
         .apt_install("g++", "python3.12-dev", "ninja-build")
         .pip_install("huggingface_hub==2.5.0", "playwright==1.52.0", "numpy", "pillow", "opencv-python-headless",
                      "onnxruntime")
         .run_commands("python3 -m pip install --disable-pip-version-check --quiet --no-deps rapidocr-onnxruntime==1.2.3"))
if modal.is_local() and os.environ.get("GGA_PAQUET"):                    # the bundle of this launch, last layer
    image = image.add_local_file(os.environ["GGA_PAQUET"], "/root/paquet.tar.gz", copy=True)


@app.function(image=image, gpu=CARTE29, cpu=COEURS29, memory=MEMOIRE_MIO29,
              volumes={"/sorties": sorties, "/work/a20/model": poids},
              timeout=60*int(os.environ.get("GGA_MINUTES", "60")), retries=0, max_containers=1)
def banc(run: str, tranche: str = ""):
    """Unpack the bundle and play it; what it leaves goes to /sorties/<run>, committed every two minutes."""
    for dossier in ("/work/a20/bundle", "/work/a20/output", f"/sorties/{run}"):
        os.makedirs(dossier, exist_ok=True)
    with tarfile.open("/root/paquet.tar.gz") as tar:
        tar.extractall("/work/a20/bundle", filter="data")
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    if tranche:
        env["GGA_TRANCHE"] = tranche
    proc = subprocess.Popen([sys.executable, "-u", "/work/a20/bundle/bench_hf_rtx6000.py", "--evidence-dir", f"/sorties/{run}",
                             "--run-id", run], env=env)
    try:
        gardes = False
        while proc.poll() is None:
            time.sleep(120)
            sorties.commit()
            if not gardes and os.path.isfile(f"/sorties/{run}/boot.json") and '"ready"' in open(f"/sorties/{run}/boot.json").read():
                poids.commit()                               # the engine is up: the weights it read are whole
                gardes = True
    finally:
        if proc.poll() is None:
            proc.terminate()
        sorties.commit()
    return proc.returncode


@app.local_entrypoint()
def main(run: str, tranche: str = ""):
    appel = banc.spawn(run, tranche)
    print(f"id={appel.object_id} name=gga-{run} volume={VOLUME29}")
