"""Audit evaluator-side visible HUDs. No browser process or game state is consulted."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from harnais_local.chargeur import charger_registre_jeux, normaliser_score, plancher_effectif


CROPS = {
    "off_line": (.23, .35, .77, .50),
    "blarglike": (.037, 0., .98, .049),
    "off_line_actif": (.123, .126, .238, .178),
    "cavebots": (.294, .255, .709, .556),
}
POWERSHELL = r"""
$ErrorActionPreference = 'Stop'
$Directory = $env:GGA_OCR_DIRECTORY
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime] | Out-Null
$factory = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Await($Operation, [type]$ResultType) {
  $task = $factory.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
  $task.GetAwaiter().GetResult()
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$all = @{}
Get-ChildItem -LiteralPath $Directory -Filter '*.png' | ForEach-Object {
  $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($_.FullName)) ([Windows.Storage.StorageFile])
  $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
  try {
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync([Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
         [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied)) ([Windows.Graphics.Imaging.SoftwareBitmap])
    try {
      $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
      $all[$_.BaseName] = @($result.Lines | ForEach-Object Text)
    } finally { $bitmap.Dispose() }
  } finally { $stream.Dispose() }
}
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$all | ConvertTo-Json -Compress -Depth 3
"""


def lire_lignes(jeu, lignes):
    """Return only numbers whose on-screen label and semantics are established."""
    if jeu == "off_line":
        lectures = [int(m[1]) for ligne in lignes if
                    (m := re.fullmatch(r"(?:High\s*score|Score)\s*:\s*([0-9]+)", ligne.strip(), re.I))]
        return max(lectures) if lectures else None
    if jeu == "blarglike":
        for ligne in lignes:
            m = re.search(r"N(?:utri|ueri)ents\s*:\s*([0-9]+)\s*\|\s*Floor\s*:\s*([0-9]+)"
                          r"\s*\|\s*Score\s*:\s*([0-9]+)\s*\|", ligne, re.I)
            if m and int(m[1])*int(m[2]) == int(m[3]):
                return int(m[3])
    if jeu == "cavebots":
        if not any(re.fullmatch(r"Defeat[!.]?", ligne.strip(), re.I) for ligne in lignes):
            return None
        for ligne in lignes:
            duree = re.fullmatch(r"Game\s+duration\s+([0-9]{2})\s*:\s*([0-5][0-9])\s*:\s*([0-5][0-9])", ligne.strip(), re.I)
            if duree:
                h, m, sec = map(int, duree.groups())
                return 3600*h+60*m+sec
    if jeu == "off_line_actif":
        zeros = [ligne.strip() for ligne in lignes if ligne.strip()]
        if len(zeros) == 1 and re.fullmatch(r"[0-9]{1,4}", zeros[0]):
            return int(zeros[0])
    return None


def preparer(source, destination, contour, facteur, inverser):
    with Image.open(source) as im:
        w, h = im.size
        roi = im.convert("L").crop(tuple(round(v*d) for v, d in zip(contour, (w,h,w,h))))
        roi = roi.resize((roi.width*facteur, roi.height*facteur), Image.Resampling.LANCZOS)
        roi = ImageOps.autocontrast(roi)
        (ImageOps.invert(roi) if inverser else roi).save(destination)


def glyphes_asteroid(source):
    with Image.open(source) as im:
        w, h = im.size
        luminance = np.asarray(im.convert("L").crop(
            (round(.35*w), round(.012*h), round(.48*w), round(.042*h))))
    traits = luminance > 175
    x = np.flatnonzero(traits.any(axis=0))
    groupes = [g for g in np.split(x, np.flatnonzero(np.diff(x)>1)+1) if len(g)]
    if not groupes or abs(groupes[0][0] - .0144*w) > .0015*w:
        # Le premier glyphe doit être à la position stable du symbole dollar.
        return ()
    if any(g[0]-groupes[0][0]>.10*w for g in groupes):
        return ()
    return extraire_masques(traits, groupes, 6, 8)


def extraire_masques(traits, groupes, largeur_min, hauteur_min):
    glyphes = []
    for g in groupes:
        m = traits[:,g[0]:g[-1]+1]
        ys = np.flatnonzero(m.any(axis=1))
        if m.shape[1]<largeur_min or len(ys)<hauteur_min:
            return ()
        rogne = Image.fromarray(m[ys[0]:ys[-1]+1])
        glyphes.append(np.asarray(rogne.resize((20,20),Image.Resampling.NEAREST)))
    return glyphes


def glyphes_cave(source):
    with Image.open(source) as im:
        w, h = im.size
        crop = np.asarray(im.convert("RGB").crop(tuple(round(v*d) for v,d in zip(
            (.49375,388/900,.60375,420/900),(w,h,w,h)))))
    traits = (crop[:,:,1]>100)&(crop[:,:,2]>135)&(crop[:,:,0]<165)
    x = np.flatnonzero(traits.any(axis=0))
    groupes = [g for g in np.split(x,np.flatnonzero(np.diff(x)>1)+1) if len(g)]
    return extraire_masques(traits, groupes, 3, 5) if len(groupes)==8 else ()


def construire_glyphes(dossier, annotations, extraire=glyphes_asteroid, prefixe="$"):
    palette = {}
    for capture, lecture in annotations.items():
        glyphes = extraire(dossier/f"{capture}.jpg")
        transcription = prefixe+str(lecture)
        if len(glyphes) != len(transcription):
            raise ValueError(f"Gabarit HUD ambigu : {capture}")
        for caractere, matrice in zip(transcription, glyphes):
            palette.setdefault(caractere, []).append(matrice)
    return palette


def lire_glyphes(glyphes, palette):
    if len(glyphes)<2 or not palette:
        return None
    valeur = ""
    for g in glyphes:
        erreurs = sorted((min(float(np.mean(g!=m)) for m in matrices),c)
                         for c, matrices in palette.items())
        if len(erreurs)<2 or erreurs[0][0]>.075 or erreurs[1][0]-erreurs[0][0]<.04:
            return None
        valeur += erreurs[0][1]
    return valeur


def auditer(dossier, registre, palette=None, palette_cave=None):
    images = []
    with tempfile.TemporaryDirectory(prefix="gga-hud-") as rep:
        temporaire = Path(rep)
        for chemin in sorted(dossier.glob("*.jpg")):
            jeu = next((x for x in registre if chemin.stem.startswith(x+"-")), None)
            if jeu is None:
                continue
            images.append((jeu, chemin))
            lecteurs = (jeu, "off_line_actif") if jeu == "off_line" else (jeu,)
            for lecteur in lecteurs:
                if lecteur not in CROPS:
                    continue
                for facteur in (2,3):
                    preparer(chemin, temporaire/f"{chemin.stem}@{lecteur}@{facteur}.png", CROPS[lecteur],
                             facteur, jeu != "off_line")
        resultats = {}
        if list(temporaire.glob("*.png")):
            proc = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", POWERSHELL],
                              env={**os.environ,"GGA_OCR_DIRECTORY":rep}, capture_output=True,
                              encoding="utf8", check=True, timeout=90)
            resultats = json.loads(proc.stdout)
    verdicts = []
    for jeu, chemin in images:
        nom = chemin.stem
        if jeu == "asteroid_capitalist":
            lecture = lire_glyphes(glyphes_asteroid(chemin), palette or {})
            valeur = int(lecture[1:]) if lecture and re.fullmatch(r"\$[0-9]+",lecture) else None
            valeurs = []
        else:
            valeurs = [lire_lignes(jeu, resultats.get(f"{nom}@{jeu}@{f}", [])) for f in (2,3)]
            if jeu == "off_line" and valeurs == [None,None]:
                valeurs = [lire_lignes("off_line_actif", resultats.get(f"{nom}@off_line_actif@{f}", []))
                           for f in (2,3)]
            valeur = valeurs[0] if valeurs[0] == valeurs[1] else None
            if jeu == "cavebots" and valeur is None and palette_cave:
                ecran = resultats.get(f"{nom}@cavebots@2", [])
                if "Defeat!" in ecran and "Game duration" in ecran:
                    lecture = lire_glyphes(glyphes_cave(chemin),palette_cave)
                    if lecture:
                        valeur = lire_lignes("cavebots", ["Defeat!",f"Game duration {lecture}"])
        config = registre[jeu]["scoring"]
        normalise = (normaliser_score(valeur,config["reference"],config["direction"],plancher_effectif(config))
                     if valeur is not None else None)
        verdicts.append({"jeu":jeu,"capture":nom,"lectures_ocr":valeurs,"valeur_lisible":valeur,
                         "borne_normalisee_capture":normalise,"score_officiel_episode":None})
    return verdicts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--donnees", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--gabarits", type=Path)
    p.add_argument("--annotations", type=Path)
    p.add_argument("--gabarits-cave", type=Path)
    p.add_argument("--annotations-cave", type=Path)
    a = p.parse_args()
    if bool(a.gabarits_cave) != bool(a.annotations_cave):
        p.error("--gabarits-cave et --annotations-cave doivent être fournis ensemble")
    palette_cave = (construire_glyphes(a.gabarits_cave,json.loads(a.annotations_cave.read_bytes()),glyphes_cave,"")
                    if a.gabarits_cave else None)
    if bool(a.gabarits) != bool(a.annotations):
        p.error("--gabarits et --annotations doivent être fournis ensemble")
    palette = (construire_glyphes(a.gabarits, json.loads(a.annotations.read_bytes()))
               if a.gabarits else None)
    registre = charger_registre_jeux(a.donnees)["games"]
    verdicts = auditer(a.captures, registre, palette, palette_cave)
    a.sortie.write_text(json.dumps(verdicts, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
