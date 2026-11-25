"""Installe le navigateur du banc depuis des artefacts Linux épinglés."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROUES10 = {
    'greenlet-3.5.6-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl': 'f98e8215e172f567ce80eeaed9107fb4d32b6c44f26983d9b8334658136a205a',
    'playwright-1.52.0-py3-none-manylinux1_x86_64.whl': 'd010124d24a321e0489a8c0d38a3971a7ca7656becea7656c9376bfea7f916d4',
    'pyee-13.0.1-py3-none-any.whl': 'af2f8fede4171ef667dfded53f96e2ed0d6e6bd7ee3bb46437f77e3b57689228',
    'typing_extensions-4.16.0-py3-none-any.whl': '481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8',
}
CHROMIUM10 = {
    'chrome-linux/headless_shell': 'd6f99f07c09d2982cc3507634ecdb1945fb5f1051e11ccda0e387920ed1ae5a6',
    'chrome-linux/libvk_swiftshader.so': '72124042c19cbbbbb9887c5b96798c3a91303e5b2b87f4118a3728fe5a88a6e6',
    'chrome-linux/v8_context_snapshot.bin': '0444c2c6c971ea409f71117e3749fd27380d4e9f3f36f9f8139fddbb52016111',
    'chrome-linux/headless_command_resources.pak': '0018fac1ca041f08506a31282739b00540b5d796bba10899ac4348a9f44fe1b6',
    'chrome-linux/libvulkan.so.1': '195782f3d848ff3c638b7ef1c68a5398636ed5e160fbaabf85a08e2df92b87f2',
    'chrome-linux/vk_swiftshader_icd.json': 'c9eef28b6b984fec220ef0abfecc40b502d46946706e47bfe97707027cb818bd',
    'chrome-linux/libEGL.so': '363bc507bce9f5d74c460b5a697349d570a51ca5a1b63ba0ce3cd8a49d0a4694',
    'chrome-linux/libGLESv2.so': 'afd122ecd264f5c0e1c58c3370ce92af306e892ee5cb871589b89e7cb173b7b5',
    'chrome-linux/headless_lib_data.pak': '87797c54bdfef9394863d87e4b7d1e1af852b9a756e84d5a713455256796c7c1',
    'chrome-linux/headless_lib_strings.pak': '4328d3cf483ed9e6ca567f3bc7d0223807f743bf02cc9410e5f0d8eccd96e920',
    'chrome-linux/icudtl.dat': 'a9f6072e858ea29cb66501847856d403c862f23d03cac2656d1e0fa2865fdc7b',
}
LIBRAIRIES10 = {
    "libatk-bridge2.0-0t64_2.52.0-1build1_amd64.deb": "22b7d47e3c0f7953a78d3cfd309d1b20771085de9220fbe610c0989b9e808c9b",
    "libatk1.0-0t64_2.52.0-1build1_amd64.deb": "42c5d4b00954f17c2c3c4b866844f691eb8b6d57bf08b59203e65f12dc84a4f9",
    "libatspi2.0-0t64_2.52.0-1build1_amd64.deb": "d686ace4080eca9c2d6ce8de69392a5ac56c846701894c0858922d4ce341a1d7",
    "libxcomposite1_0.4.5-1build3_amd64.deb": "a12d5d9ae70b798cbbf284080eae32b87367561fc9c24492f641b8860ac0f308",
}

def verifier_fichier10(path, attendu):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != attendu:
            raise ValueError(f"Empreinte navigateur différente pour {path.name}.")


def installer_navigateur10(racine=Path("/kaggle/input")):
    jeu = next((p for p in racine.rglob("phase10-offline-browser-v152")
                if p.is_dir() and (p / "provenance.json").is_file()), None)
    if jeu is None:
        raise FileNotFoundError("Dataset hors ligne phase10-offline-browser-v152.")
    cache = Path("/tmp/phase10-playwright")
    shell = cache / "chromium_headless_shell-1169"
    source = jeu / "chromium-headless-shell-linux"
    for nom, empreinte in ROUES10.items():
        verifier_fichier10(jeu / nom, empreinte)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                    *(str(jeu / nom) for nom in ROUES10)], check=True, timeout=90)
    for nom, empreinte in CHROMIUM10.items():
        fichier = source / nom
        verifier_fichier10(fichier, empreinte)
        destination = shell / nom
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fichier, destination)
    exe = shell / "chrome-linux" / "headless_shell"
    exe.chmod(0o755)
    libs = next((p for p in racine.rglob("phase10-offline-browser-libs") if p.is_dir()), None)
    if libs is None:
        raise FileNotFoundError("Dataset hors ligne phase10-offline-browser-libs.")
    sysroot = cache / "sysroot"
    sysroot.mkdir(exist_ok=True)
    for nom, empreinte in LIBRAIRIES10.items():
        fichier = libs / nom
        verifier_fichier10(fichier, empreinte)
        subprocess.run(["dpkg-deb", "-x", str(fichier), str(sysroot)], check=True, timeout=20)
    ld = str(sysroot / "usr/lib/x86_64-linux-gnu")
    ancien_ld = os.environ.get("LD_LIBRARY_PATH")
    os.environ["LD_LIBRARY_PATH"] = f"{ld}:{ancien_ld}" if ancien_ld else ld
    os.environ.update(PLAYWRIGHT_BROWSERS_PATH=str(cache), GGA_HEADLESS="1")
    liaisons = subprocess.check_output(["ldd", str(exe)], text=True, timeout=12)
    if manquantes := [l.strip() for l in liaisons.splitlines() if "not found" in l]:
        raise RuntimeError(f"Bibliothèques Chromium manquantes {manquantes}.")
    print("Chromium hors ligne", exe, flush=True)
