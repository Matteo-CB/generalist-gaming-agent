"""Sonde du serveur hors ligne, sans conclure sur les performances en jeu."""
import base64
import io
import json
import subprocess
import time
from pathlib import Path
from urllib.request import Request
from PIL import Image


def requete_sonde11(acteur, i):
    image=Image.new("RGB",(576,360),(8,20,28))
    image.putpixel((20+i,20),(240,230,20))
    flux=io.BytesIO()
    image.save(flux,format="JPEG")
    messages=[{"role":"system","content":("Control the game from legal public actions. "
              "Maintain the action during the requested full slot. ")*24},
              {"role":"user","content":[{"type":"text","text":f"Choose a safe direction. Frame {i}."},
                {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"
                 +base64.b64encode(flux.getvalue()).decode()}}]}]
    corps={"model":"phase11-qwen","messages":messages,"temperature":0,"max_tokens":24 if acteur else 64,
           "chat_template_kwargs":{"enable_thinking":False}}
    url=f"http://127.0.0.1:{serveur11.PORT}/v1/chat/completions"
    t=time.monotonic()
    with serveur11.opener.open(Request(url,data=json.dumps(corps).encode(),
                 headers={"Content-Type":"application/json"}),timeout=20) as r:
        v=json.load(r)
    return {"acteur":acteur,"ms":1000*(time.monotonic()-t),"usage":v.get("usage"),
            "finish":v["choices"][0].get("finish_reason")}


url11=f"http://127.0.0.1:{serveur11.PORT}"
r11={"demarrage_s":serveur11.demarrage_s,"depuis_notebook_s":time.perf_counter()-debut_demarrage,
     "mode":serveur11.mode_actif,"essais":[]}
dest11=Path("/kaggle/working/phase11-sonde.json")
for i in range(8):
    try:
        mesure=requete_sonde11(i%4!=3,i)
    except (OSError,ValueError,KeyError) as e:
        mesure={"erreur":str(e)}
    r11["essais"].append(mesure)
    dest11.write_text(json.dumps(r11,indent=2)+"\n")
try:
    with serveur11.opener.open(url11+"/metrics",timeout=3) as rep:
        r11["metriques_cache"]=[l for l in rep.read().decode().splitlines()
                              if not l.startswith("#") and "cache" in l.lower()][:40]
except OSError as e:
    r11["erreur_metrics"]=str(e)
r11["vram_mio"]=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).strip()
dest11.write_text(json.dumps(r11,indent=2)+"\n")
print(json.dumps(r11,ensure_ascii=False),flush=True)
