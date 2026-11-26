"""Render a sampled local episode into a standalone HTML trace."""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image


def vignette14(jpeg, largeur=320):
    with Image.open(io.BytesIO(jpeg)) as image:
        image=image.convert("RGB")
        image.thumbnail((largeur,largeur),Image.Resampling.BILINEAR)
    tampon=io.BytesIO()
    image.save(tampon,format="JPEG",quality=66,optimize=True)
    return base64.b64encode(tampon.getvalue()).decode("ascii")


def tracer_html(lignes, sortie, *, titre="Trace d’épisode"):
    def echapper(v):
        if v is None:
            return "—"
        if isinstance(v,float):
            return f"{v:.3f}"
        if isinstance(v,(list,dict)):
            v=json.dumps(v,ensure_ascii=False,separators=(",",":"))
        return html.escape(str(v))

    ordre=(("t_s","Temps (s)"),("frame","Capture"),("plan","Plan"),("see","Observation VLM"),
           ("action","Action compilée"),("delta_pixels","Pixels modifiés"),("acteur_ms","Latence (ms)"),
           ("score","Score courant"))
    destination=Path(sortie)
    with destination.open("w",encoding="utf8") as page:
        page.write(f"<!doctype html><html lang='fr'><meta charset='utf-8'><title>{echapper(titre)}</title>")
        page.write("<meta name='viewport' content='width=device-width,initial-scale=1'>"
                   "<style>body{font:14px system-ui;margin:1.2rem;background:#101822;color:#edf2f7}"
                   "table{border-collapse:collapse;width:100%}th,td{padding:.4rem;border-bottom:1px solid #354556;"
                   "text-align:left;vertical-align:top}th{position:sticky;top:0;background:#192632}"
                   "img{width:clamp(120px,24vw,320px);height:auto}pre{margin:0;white-space:pre-wrap;"
                   "overflow-wrap:anywhere}tr[data-event=yes]{background:#273a4c}</style>")
        page.write(f"<h1>{echapper(titre)}</h1><table><thead><tr>")
        for _,intitule in ordre:
            page.write(f"<th>{intitule}</th>")
        page.write("</tr></thead><tbody>")
        for ligne in lignes:
            signale="yes" if ligne.get("evenement") else "no"
            page.write(f"<tr data-event='{signale}'>")
            for cle,_ in ordre:
                v=ligne.get(cle)
                if cle=="frame" and isinstance(v,str):
                    try:
                        image=base64.b64decode(v,validate=True)
                    except ValueError:
                        image=b""
                    if image[:2]==b"\xff\xd8":
                        page.write(f"<td><img loading='lazy' alt='Capture' src='data:image/jpeg;base64,{v}'></td>")
                        continue
                page.write(f"<td><pre>{echapper(v if cle!='frame' else None)}</pre></td>")
            page.write("</tr>")
        page.write("</tbody></table></html>")
    return destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode",type=Path,help="Lignes JSON d’un épisode local")
    p.add_argument("sortie",type=Path)
    p.add_argument("--titre",default="Trace d’épisode")
    a=p.parse_args()
    with a.episode.open(encoding="utf8") as entree:
        tracer_html((json.loads(l) for l in entree if l.strip()),a.sortie,titre=a.titre)


if __name__=="__main__":
    main()
