"""Run the Phase 22 corpus on a private HF Job with the pinned A20 engine.

The browser harness only uses repository-owned games and the public action contract.
The official SDK and competition assets are not included in the remote payload.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median, quantiles
from types import ModuleType
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image

ARMS = ("21-base", "22-top", "22-plus")
SEEDS = (40507, 40508)
SMOKE_GAME = "donjon20"
FPS, GRID, SECONDS = 20, 4, 120
W, H = 1600, 1000
MODEL = "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE"
MODEL_SHA = "c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da"
WHEELS = "mmfarabi/pennyroyal-v253"
WHEELS_SHA = "750dd2b030316d573c1460284e722b8b245b9319"
LICENSED_MODEL_DIR = Path("/work/a20/model")
PORT = 19010
CAMPAIGNS24 = ("24-smoke", "24-cycle1", "24-cycle2", "24-public")
CAMPAIGNS25 = ("25-smoke", "25-cycle1", "25-cycle2", "25-public")
CAMPAIGNS26 = ("26-smoke", "26-cycle1", "26-cycle2", "26-public")
SMOKE26 = ("plateforme22", "atelier22", "inverse20", "tir20")
CAMPAIGNS26B = ("26b-smoke", "26b-cycle1", "26b-cycle2", "26b-public")
SMOKE26B = (("26b-full", "donjon20"), ("26b-full", "caisses20"), ("26b-full", "atelier22"),
            ("26b-full", "plateforme22"), ("26b-grid", "donjon20"), ("26b-grid", "plateforme22"))
PORT_DIAGNOSTIC24 = 19011
# Phase 27: a micro-benchmark of the engine and of the player's sampling, the duel on real web games (the
# jam games of a public test set, served in the job), the non-regression on the nine bench games, and the
# model served alone for the ten-minute runs of the public games on the authenticated client's computer.
CAMPAIGNS27 = ("27-micro", "27-jam", "27-mcore", "27-public")
MICRO27 = (("27-clean", 120), ("27-natif", 120), ("27-bouclier", 120))
JAM_S27 = 180
# Phase 28: the duel on twenty real web games that the Phase 27 arms did not saturate (27-final against the
# two arms of this phase), the nine bench games, and the model served alone for the public games. After the
# duel, one confirmation job for the corrected 28-final: the twenty web games once (read against the duel's
# 27-final episodes, same seed), then the nine bench games on the first two seeds (read against the Phase 27
# run on the same seeds), under a single engine start.
CAMPAIGNS28 = ("28-jam", "28-mcore", "28-public", "28-confirm", "28-touches", "28-latence")
# 28-latence: the player's call itself (its duration, the tokens read from the cache, the length of the reply),
# for the grammar alone and with each of the two changes of the request, on real web games two minutes each.
LATENCE28 = ("28-socle-g", "28-socle-gv")              # (first run: the two changes of the request, not kept)
LATENCE_JEUX28, LATENCE_S28 = 3, 120
# Phase 29. 29-calibration plays no game: it measures the player's call on the engine itself (evaluation.calibration29).
CAMPAIGNS29 = ("29-calibration", "29-duel-a", "29-duel-b", "29-mcore", "29-vif-a", "29-vif-b", "29-morceaux",
               "29-zero-a", "29-zero-b", "29-trio-a", "29-trio-b", "29-final-a", "29-final-b", "29-final-c", "29-final-d",
               "29-mcore-final", "29-effort-a", "29-effort-b", "29-mcore-avant", "29-avant-a", "29-avant-b",
               "29-avant-c", "29-avant-d", "29-rupture-a", "29-rupture-b", "29-vive-a")
# 29-duel-a / 29-duel-b: 27-final and the arm of the stage side by side on the twenty real web games, three minutes
# a game, the arms' order turning from game to game; one seed a job (a job that stops loses one seed, not both).
DUEL29 = ("27-final", "29-grille")
# 29-vif-a / 29-vif-b: the same duel one stage on, the arm of stage 2 against the arm of stage 1.
VIF29 = ("29-grille", "29-vif")
# 29-zero-a / 29-zero-b: the arm the stage keeps after that duel, against the arm of stage 1.
ZERO29 = ("29-grille", "29-zero")
# 29-trio-a / 29-trio-b: one duel for two stages - the arm of stage 1, the arm stage 2 keeps, the arm of stage 3.
TRIO29 = ("29-grille", "29-zero", "29-essais")
# 29-final-a to -d: the gate of the phase - 27-final and the two candidates side by side, one seed a campaign.
# 29-mcore-final: the same three arms on the nine bench games, two seeds.
# 29-effort-a / -b: the candidate at the coach's medium effort against the same at its largest.
EFFORT29 = ("29-candidat", "29-candidat-x")
# 29-mcore-avant (the nine bench games) and 29-avant-a / -b (the web games): 27-final, the candidate with the bricks
# of stage 3, and the same with the screen of the player's previous reply shown again.
AVANT29 = ("27-final", "29-candidat-e", "29-candidat-a")
# 29-rupture-a / -b: the big jump against 27-final, one seed each (the second only if the first leaves no doubt).
RUPTURE29 = ("27-final", "29-rupture")
# 29-vive-a: the big jump corrected after its autopsy, against 27-final, one seed.
VIVE29 = ("27-final", "29-rupture-vive")
FINALE29 = ("27-final", "29-candidat", "29-candidat-e")
DUEL_GRAINES29 = {"29-duel-a": 40507, "29-duel-b": 40508, "29-vif-a": 40507, "29-vif-b": 40508,
                  "29-zero-a": 40507, "29-zero-b": 40508, "29-trio-a": 40507, "29-trio-b": 40508,
                  "29-final-a": 40507, "29-final-b": 40508, "29-final-c": 40509, "29-final-d": 40510,
                  "29-effort-a": 40507, "29-effort-b": 40508, "29-avant-a": 40507, "29-avant-b": 40508,
                  "29-avant-c": 40509, "29-avant-d": 40510, "29-rupture-a": 40507, "29-rupture-b": 40508, "29-vive-a": 40507}
# 29-mcore: the same two arms side by side on the nine bench games, two seeds (what the stage must not lose).


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def pack(output, revision, *, campaign="22", micro=False, engine_profile="a20", multi=False, openjam=None):
    from evaluation.banc_elargi20 import JEUX20
    from evaluation.banc_elargi22 import JEUX22, JEUX_CORE22
    from evaluation.phase19_sonde import SGLangSonde19
    from notebooks.generer_phase20 import MOTEUR_A20
    from notebooks.generer_phase21 import code21
    from notebooks.generer_phase22 import code22
    from notebooks.generer_phase24 import PROFILS24, code24

    racine = Path(__file__).resolve().parents[1]
    if len(JEUX_CORE22) != 9 or not revision:
        raise ValueError("Unexpected corpus or source revision")
    if campaign in (*CAMPAIGNS27, *CAMPAIGNS28, *CAMPAIGNS29):
        from notebooks.generer_phase27 import MOTEUR_A27

        if engine_profile != "a27":
            raise ValueError("Phases 27 to 29 run on the 64k engine profile")
        engine = MOTEUR_A27
    elif engine_profile not in PROFILS24 or (campaign not in CAMPAIGNS24 and engine_profile!="a20"):
        raise ValueError("Invalid engine profile for this campaign")
    else:
        engine = PROFILS24[engine_profile]
    if campaign == "22":
        codes = dict(zip(ARMS, (code21(), code22(), code22(preset="22-plus"))))
    elif campaign in ("23-cycle1", "23-cycle2"):
        from notebooks.generer_phase23 import code23

        codes = ({"21-base": code21(), "23-direct": code23(), "23-micro": code23(True)}
                 if campaign == "23-cycle1" else {"21-base": code21(), "23-final": code23(micro,final=True)})
    elif campaign in CAMPAIGNS24:
        from notebooks.generer_phase23 import code23

        reference = {"23-final": code23(final=True)}
        if campaign == "24-smoke":
            codes = {"24-multi": code24(memoire_visuelle_blocs=True)}
            if engine_profile=="a20":
                codes = {"24-strat":code24(),**codes}
        elif campaign == "24-cycle1":
            codes = {**reference, "24-strat": code24(), "24-multi": code24(memoire_visuelle_blocs=True)}
        elif campaign=="24-cycle2":
            codes = {"21-base": code21(), **reference, "24-final": code24(memoire_visuelle_blocs=multi,final=True)}
        else:
            codes = {"24-final": code24(memoire_visuelle_blocs=multi,final=True)}
    elif campaign in CAMPAIGNS25:
        from notebooks.generer_phase25 import code25

        if campaign == "25-smoke":
            codes = {"25-full": code25()}
        elif campaign == "25-cycle1":
            codes = {"21-base": code21(), "25-fast": code25(mode_reflechi=False), "25-full": code25()}
        elif campaign == "25-cycle2":
            codes = {"21-base": code21(), "25-final": code25(mode_reflechi=not micro)}
        else:
            codes = {"25-final": code25(mode_reflechi=not micro)}
    elif campaign in CAMPAIGNS26:
        from notebooks.generer_phase26 import code_bras26

        bras = {"26-smoke": ("26a-macro",), "26-cycle1": ("26a-core", "26a-macro"),
                "26-cycle2": ("26a-final",), "26-public": ("26a-final",)}[campaign]
        codes = {**({"21-base": code21()} if campaign in ("26-cycle1", "26-cycle2") else {}),
                 **{nom: code_bras26(nom) for nom in bras}}
    elif campaign in CAMPAIGNS26B:
        from notebooks.generer_phase26 import code_bras26
        from notebooks.generer_phase26b import code_bras26b

        bras = {"26b-smoke": ("26b-grid", "26b-full"), "26b-cycle1": ("26b-grid", "26b-full"),
                "26b-cycle2": ("26b-final",), "26b-public": ("26b-final",)}[campaign]
        codes = {**({"26a-final": code_bras26("26a-final")} if campaign == "26b-cycle1" else {}),
                 **({"21-base": code21()} if campaign == "26b-cycle2" else {}),
                 **{nom: code_bras26b(nom) for nom in bras}}
    elif campaign in CAMPAIGNS27:
        from notebooks.generer_phase26b import code_bras26b
        from notebooks.generer_phase27 import code_bras27

        bras = {"27-micro": tuple(b for b, _ in MICRO27), "27-jam": ("27-clean", "27-full"),
                "27-mcore": ("27-final",), "27-public": ("27-final",)}[campaign]
        codes = {**({"26b-final": code_bras26b("26b-final")} if campaign == "27-jam" else {}),
                 **{nom: code_bras27(nom) for nom in bras}}
    elif campaign in CAMPAIGNS28:
        from notebooks.generer_phase27 import code_bras27
        from notebooks.generer_phase28 import code_bras28

        bras = ("28-core", "28-full") if campaign == "28-jam" else LATENCE28 if campaign == "28-latence" else ("28-final",)
        codes = {**({"27-final": code_bras27("27-final")} if campaign == "28-jam" else {}),
                 **{nom: code_bras28(nom) for nom in bras}}
    elif campaign in (*DUEL_GRAINES29, "29-mcore", "29-mcore-final", "29-mcore-avant"):
        from notebooks.generer_phase27 import code_bras27
        from notebooks.generer_phase29 import code_bras29

        codes = {nom: code_bras27(nom) if nom.startswith("27-") else code_bras29(nom)
                 for nom in (VIF29 if campaign.startswith("29-vif") else ZERO29 if campaign.startswith("29-zero")
                             else TRIO29 if campaign.startswith("29-trio")
                             else FINALE29 if campaign.startswith("29-final") or campaign == "29-mcore-final"
                             else EFFORT29 if campaign.startswith("29-effort")
                             else AVANT29 if campaign == "29-mcore-avant" or campaign.startswith("29-avant")
                             else RUPTURE29 if campaign.startswith("29-rupture")
                             else VIVE29 if campaign.startswith("29-vive") else DUEL29)}
    elif campaign in CAMPAIGNS29:
        codes = {}
    else:
        raise ValueError(f"Unknown campaign: {campaign}")
    fichiers = {}
    if campaign in ("29-calibration", "29-morceaux"):
        from agent.codepolicy27 import CHAMP_CODE27, CONSIGNE27
        from agent.phase27 import ACTEUR27, COACH27
        from agent.phase29 import _C29, GRAMMAIRE29
        from evaluation.calibration29 import textes29

        coach = COACH27.replace("\nReply in exactly this format", CONSIGNE27+"\nReply in exactly this format")+CHAMP_CODE27
        fichiers["calibration29.py"] = (racine/"evaluation"/"calibration29.py").read_bytes()
        fichiers["calibration29.json"] = json.dumps(textes29(ACTEUR27, coach, GRAMMAIRE29, _C29+"(; "+_C29+")?"),
                                                    ensure_ascii=False).encode()
    for nom in ("bench_hf_rtx6000.py", "hf_rtx6000.sh", "hf_rtx6000_runtime.py"):
        data = (racine/"evaluation"/nom).read_bytes()
        fichiers[nom] = data.replace(b"\r\n", b"\n") if nom.endswith(".sh") else data
    fichiers["protocole_local.py"] = (racine/"agent"/"protocole.py").read_bytes()
    for dossier in ("jeux_banc20", "jeux_banc22"):
        base = racine/"evaluation"/dossier
        for chemin in base.rglob("*"):
            relatif = chemin.relative_to(base)
            if (chemin.suffix in (".html", ".js") and chemin.is_file()
                    and (len(relatif.parts)==1 or relatif.parts[0] in JEUX_CORE22)):
                fichiers[chemin.relative_to(racine/"evaluation").as_posix()] = chemin.read_bytes()
    for arm, source in codes.items():
        fichiers[arm+".py"] = source.encode()

    with tempfile.TemporaryDirectory(prefix="gga-a20-args-", dir=output.parent) as tmp:
        cible = Path(tmp)
        (cible/"chat_template.jinja").touch()
        moteur = object.__new__(SGLangSonde19)
        moteur.config18, moteur.poids_locaux, moteur.diagnostic_immediat = engine, False, False
        moteur._trace = lambda *_: None
        moteur._carte19 = lambda: Path("/work/a20/wheels/hot_tokens_64k.pt")
        brouillon = "/work/a20/model/runtime/mtp-int4-g32"
        args = moteur._arguments(Path("/work/a20/engine"), cible, brouillon)
        args = [str(x).replace(str(cible), LICENSED_MODEL_DIR.as_posix()).replace("\\", "/") for x in args]
        args[0] = "/work/a20/engine/bin/sglang"

    specs = {jeu: {**({**JEUX20, **JEUX22}[jeu]),
                   "entry": f"{'jeux_banc22' if jeu in JEUX22 else 'jeux_banc20'}/{jeu}/index.html"}
             for jeu in JEUX_CORE22}
    if campaign in ("27-micro", "27-jam", "28-jam", "28-confirm", "28-latence", *DUEL_GRAINES29):     # real web games, prepared by
        from evaluation.openjam27 import fichiers as fichiers_openjam     # evaluation.openjam27

        if openjam is None:
            raise ValueError("This campaign needs the folder of prepared jam games")
        contenu, jam = fichiers_openjam(openjam)
        specs = {**jam, **specs} if campaign == "28-confirm" else jam
        fichiers.update(contenu)
        fichiers["openjam27.py"] = (racine/"evaluation"/"openjam27.py").read_bytes()
    meta = {"revision": revision, "arms": {b: digest(c.encode()) for b,c in codes.items()},
            "engine": engine["nom"], "model": MODEL, "model_sha": MODEL_SHA,
            "wheelhouse": WHEELS, "wheelhouse_sha": WHEELS_SHA, "arguments": args, "games": specs,
            "files": {p:digest(data) for p,data in fichiers.items()}, "campaign": campaign}
    fichiers["manifest.json"] = json.dumps(meta, ensure_ascii=False).encode()
    secret = os.environ.get("HF_TOKEN")
    if secret and any(secret.encode() in data for data in fichiers.values()):
        raise ValueError("Secret detected in bundle")
    with tarfile.open(output, "x:gz") as paquet:
        for path, data in fichiers.items():
            entry = tarfile.TarInfo(path)
            entry.size = len(data)
            paquet.addfile(entry, io.BytesIO(data))
    return meta


def imports_local_protocol():
    from protocole_local import Action, Observation, ToolSpec, verifier_cles_chaine

    gga, protocol = ModuleType("gga"), ModuleType("gga.protocol")
    for cls in (Action, Observation, ToolSpec):
        setattr(protocol, cls.__name__, cls)
    gga.protocol = protocol
    sys.modules.update({"gga": gga, "gga.protocol": protocol})
    return Observation, verifier_cles_chaine


def load_agent(root, arm, expected, observation_client):
    path = root/(arm+".py")
    source = path.read_bytes()
    if digest(source) != expected:
        raise ValueError("Assembled agent fingerprint mismatch")
    module = ModuleType("hf_rtx_"+arm.replace("-", "_"))
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    if arm.startswith(("27", "28", "29")):
        client_type = module.Client27
    elif arm.startswith("26"):
        client_type = module.Client26
    elif arm.startswith("25-"):
        client_type = module.Client25
    elif arm.startswith("24-"):
        client_type = module.Client24
    else:
        client_type = module.Client21 if arm == "21-base" else module.Client22
    return module.Agent(client_type(ouvrir=observation_client))


def read_prompts(messages):
    rows = []
    for msg in messages:
        contents = msg["content"]
        if isinstance(contents, str):
            contents = [{"type":"text", "text":contents}]
        parts = []
        for part in contents:
            if part["type"] == "text":
                parts.append(part)
            else:
                jpeg = base64.b64decode(part["image_url"]["url"].split(",",1)[1])
                with Image.open(io.BytesIO(jpeg)) as image:
                    parts.append({"type":"image","size":image.size,"sha256":digest(jpeg)})
        rows.append({"role":msg["role"], "content":parts})
    return rows


class Log:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def add(self, data):
        with self.lock, self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n")


class LocalInference:
    def __init__(self, episode, trace):
        self.episode, self.trace, self.t = episode, trace, 0.
        self.open = build_opener(ProxyHandler({})).open
        self.n = 0
        self.view_dt_s = None
        self.lock = threading.Lock()

    def __call__(self, req, timeout):
        data = json.loads(req.data)
        mode = req.get_header("X-gga-phase22-role")
        calm = mode in {"calm", "route"}
        role = "actor" if calm or mode == "actor" or data.get("stop")==["\n"] else "coach"
        messages = read_prompts(data["messages"])
        with self.lock:
            self.n += 1
            numero = self.n
        row = {"id":f"{self.episode}/{numero}","episode":self.episode,"t":self.t,"role":role,
               "messages":messages,"calm":calm,"max_tokens":data["max_tokens"],
               "thinking":data.get("chat_template_kwargs",{}).get("enable_thinking",False),
               "view_dt_s":self.view_dt_s if role=="actor" else None}
        if self.episode.startswith(("25-", "26", "27", "28", "29")):
            row["t"] = float(req.get_header("X-gga-observation-time") or self.t)
            dt = req.get_header("X-gga-view-delta")
            row["view_dt_s"] = float(dt) if dt else None
            row["phase25_role"] = mode
        start = time.monotonic()
        row["start_wall_s"] = start
        try:
            with self.open(req, timeout=timeout) as response:
                raw = response.read()
                row["http_status"] = response.status
            obj = json.loads(raw)
            choice = obj["choices"][0]
            message = choice["message"]
            reply = message.get("content") or message.get("reasoning_content") or ""
            if self.episode.startswith(("24-", "25-", "26", "27", "28", "29")):
                content = message.get("content") or ""
                marker = content.lower().rfind("</think>")
                if marker >= 0:
                    reply = content[marker+len("</think>"):]
                elif not content and (marker := reply.lower().rfind("</think>")) >= 0:
                    reply = reply[marker+len("</think>"):]
                else:
                    reply = "" if "<think>" in content.lower() else content
                row["reasoning_present"] = bool(message.get("reasoning_content") or "<think>" in content.lower())
                reply = reply.strip()
            row.update(reply=reply, usage=obj.get("usage"), finish_reason=choice.get("finish_reason"))
            return io.BytesIO(raw)
        except Exception as exc:
            row.update(error=type(exc).__name__)
            if getattr(exc,"code",None) is not None:
                row["http_status"] = exc.code
            raise
        finally:
            row["end_wall_s"] = time.monotonic()
            row["latency_ms"] = (row["end_wall_s"]-start)*1000
            self.trace.add(row)


class InputProgram:
    """Apply one public tool on the next 5 Hz boundary and continue its program between calls."""
    def __init__(self, page, clock, check_keys, *, strict_grid=False):
        self.page, self.clock, self.check_keys = page, clock, check_keys
        self.strict_grid = strict_grid
        self.keys, self.buttons, self.pointer = set(), set(), None
        self.program, self.task, self.error = [], None, None
        self.active_since, self.active_time = None, 0.

    @staticmethod
    def where(params, x="x", y="y"):
        if x not in params and y not in params:
            return None
        point = (params[x], params[y])
        if any(type(n) is not int or not 0 <= n < lim for n,lim in zip(point,(W,H))):
            raise ValueError("Invalid pointer coordinates")
        return point

    def _plan(self, tool, p):
        self.check_keys(p)
        if tool == "sequence":
            if not 0 < len(p["steps"]) <= 200:
                raise ValueError("Invalid step count")
            return [(s.get("keys",()),s.get("buttons",()),self.where(s),s["duration_frames"])
                    for s in p["steps"]]
        vide = ((),(),None,0)
        if tool == "press_key":
            return [((p["key"],),(),None,2),vide]
        if tool == "hold_keys":
            return [(p["keys"],(),None,max(1,round(p["duration_ms"]*FPS/1000))),vide]
        if tool in {"key_down","key_up"}:
            keys = (self.keys | {p["key"]}) if tool == "key_down" else (self.keys-{p["key"]})
            return [(sorted(keys),sorted(self.buttons),None,10*FPS),vide]
        if tool == "move":
            return [(sorted(self.keys),sorted(self.buttons),self.where(p),10*FPS),vide]
        if tool == "click":
            return [((),(p.get("button","left"),),self.where(p),2),vide]
        if tool == "drag":
            return [((),("left",),self.where(p),2),((),("left",),self.where(p,"x2","y2"),2),vide]
        if tool == "wait":
            return [vide] if p.get("release_inputs",True) else None
        if tool in {"skip","scroll"}:
            return None
        raise ValueError("Unknown tool")

    async def _state(self, keys, buttons, xy):
        keys, buttons = set(keys), set(buttons)
        for key in sorted(self.keys-keys):
            await self.page.keyboard.up(key)
        for button in sorted(self.buttons-buttons):
            await self.page.mouse.up(button=button)
        if xy is not None and xy != self.pointer:
            await self.page.mouse.move(*xy)
            self.pointer = xy
        for key in sorted(keys-self.keys):
            await self.page.keyboard.down(key)
        for button in sorted(buttons-self.buttons):
            await self.page.mouse.down(button=button)
        if self.strict_grid:
            now=time.monotonic()
            if keys or buttons:
                if self.active_since is None:
                    self.active_since=now
            elif self.active_since is not None:
                self.active_time+=now-self.active_since
                self.active_since=None
        self.keys, self.buttons = keys, buttons

    async def _execute(self, programme, debut, scroll):
        try:
            await asyncio.sleep(max(0., self.clock+debut/FPS-time.monotonic()))
            if scroll is not None:
                xy, dy = scroll
                if xy is not None and xy != self.pointer:
                    await self.page.mouse.move(*xy)
                    self.pointer = xy
                await self.page.mouse.wheel(0,dy)
                return
            self.program = []
            frame = debut
            for keys, buttons, xy, count in programme:
                self.program.append({"keys":list(keys),"buttons":list(buttons),"start_frame":frame,
                                     "end_frame":frame+count})
                frame += count
            for keys,buttons,xy,count in programme:
                await self._state(keys,buttons,xy)
                if count:
                    debut += count
                    await asyncio.sleep(max(0., self.clock+debut/FPS-time.monotonic()))
            await self._state((),(),None)
        except Exception as exc:
            self.error = type(exc).__name__

    async def envoyer(self, action, frame, wall_latency):
        self.check_keys(action.meta)
        programme = self._plan(action.tool,action.params)
        scroll = (self.where(action.params),action.params["dy"]) if action.tool=="scroll" else None
        if programme is not None:
            for keys,buttons,_,count in programme:
                if (type(count) is not int or count < 0 or count > 10*FPS or len(keys)>8
                        or any(not isinstance(k,str) or not k for k in keys)
                        or any(b not in ("left","right","middle") for b in buttons)):
                    raise ValueError("Invalid tool program")
        recu = max(frame, math.ceil((time.monotonic()-self.clock)*FPS))
        debut = (recu//GRID+1)*GRID if self.strict_grid else max(frame+GRID, math.ceil(recu/GRID)*GRID)
        if programme is not None or scroll is not None:
            precedent = self.task
            async def remplacer():
                await asyncio.sleep(max(0., self.clock+debut/FPS-time.monotonic()))
                if precedent is not None:
                    precedent.cancel()
                    await asyncio.gather(precedent,return_exceptions=True)
                await self._execute(programme,debut,scroll)
            self.task = asyncio.create_task(remplacer())
        return {"ok":True,"tool":action.tool,"frame":debut,"received_frame":recu,"wall_latency_s":wall_latency}

    async def fermer(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


CLOCK_JS = """
({seed,seconds}) => {
  let x=seed>>>0;
  Math.random=()=>{
    x=(x+0x6d2b79f5)|0;
    let n=Math.imul(x^(x>>>15),1|x);
    n=(n+Math.imul(n^(n>>>7),61|n))^n;
    return ((n^(n>>>14))>>>0)/4294967296;
  };
  globalThis.ggaBenchStart = null;
  globalThis.ggaBenchScore = {raw:null,states:{},progress:{}};
  const go = () => {
    const value=globalThis.__ggaGroundTruthRead?.();
    if(value && globalThis.ggaBenchStart!==null && performance.now()-globalThis.ggaBenchStart <= seconds*1000){
      if (value.state!=='menu' && typeof value.value==='number')
        globalThis.ggaBenchScore.raw=Math.max(globalThis.ggaBenchScore.raw??value.value,value.value);
      globalThis.ggaBenchScore.states[value.state]=true;
      const interval = Math.floor((performance.now()-globalThis.ggaBenchStart)/30000);
      globalThis.ggaBenchScore.progress[interval] = globalThis.ggaBenchScore.raw;
    }
    requestAnimationFrame(go);
  };
  requestAnimationFrame(go);
}
"""


async def episode(root, browser, manifest, arm, game, seed, appels, ticks, observer, check, duration=SECONDS):
    ident = f"{arm}/{game}/{seed}"
    transport = LocalInference(ident,appels)
    agent = load_agent(root,arm,manifest["arms"][arm],transport)
    spec = manifest["games"][game]
    started = time.monotonic()
    refus, decisions, exceptions, frame = 0, 0, 0, 0
    context = await browser.new_context(viewport={"width":W,"height":H})
    await context.add_init_script(f"({CLOCK_JS})({json.dumps({'seed':seed,'seconds':duration})})")
    page = await context.new_page()
    if spec.get("http"):                                    # a real web game: over HTTP, as a browser loads one
        from openjam27 import PORT_JEUX27

        await page.goto(f"http://127.0.0.1:{PORT_JEUX27}/{spec['entry']}",wait_until="load")
    else:
        await page.goto((root/spec["entry"]).as_uri(),wait_until="load")
    await page.wait_for_function("typeof globalThis.__ggaGroundTruthRead === 'function'", timeout=60000)
    await page.evaluate("globalThis.ggaBenchStart = performance.now()")
    clock = time.monotonic()
    inputs = InputProgram(page,clock,check,strict_grid=manifest.get("campaign") in (
        *CAMPAIGNS24, *CAMPAIGNS25, *CAMPAIGNS26, *CAMPAIGNS26B, *CAMPAIGNS27, *CAMPAIGNS28, *CAMPAIGNS29))
    retour, frames = {}, []
    # The official harness hands out every frame since the previous grid point (20 per second). Arms that read
    # them get them here from the browser's own frame stream; the others keep the single grid screenshot.
    flux, session = [], None
    if arm.startswith(("26", "27", "28", "29")):
        session = await context.new_cdp_session(page)

        async def recu(evenement):
            flux.append((time.monotonic()-clock, base64.b64decode(evenement["data"])))
            del flux[:-16]
            try:
                await session.send("Page.screencastFrameAck", {"sessionId": evenement["sessionId"]})
            except Exception:
                pass

        session.on("Page.screencastFrame", lambda evenement: asyncio.ensure_future(recu(evenement)))
        await session.send("Page.startScreencast", {"format": "jpeg", "quality": 80, "everyNthFrame": 1})

    def decision(obs):
        debut_cpu = time.thread_time()
        action = agent.step(obs, [])
        return action, (time.thread_time()-debut_cpu)*1000

    try:
        while frame < duration*FPS:
            await asyncio.sleep(max(0., clock+frame/FPS-time.monotonic()))
            t = frame/FPS
            take = time.monotonic()
            jpg = await page.screenshot(type="jpeg",quality=80, timeout=5000)
            if session is not None:
                frames = []
                for k in range(GRID-1, 0, -1):
                    cible = t-k/FPS
                    proche = min(flux, key=lambda x: abs(x[0]-cible), default=None)
                    if proche is not None and abs(proche[0]-cible) <= .5/FPS:
                        frames.append((round(cible, 4), proche[1]))
            frames.append((t,jpg))
            program = [x for x in inputs.program if x["end_frame"]>frame]
            left = max((x["end_frame"] for x in program), default=frame)-frame
            obs = observer(image=jpg, elapsed_s=t, info={"description":spec["description"],
                           "controls":spec["controls"],"width":W,"height":H,"fps":FPS,"grid_frames":GRID,
                           "remaining_s":duration-t},frames=frames[-4:],held={"keys":sorted(inputs.keys),
                           "buttons":sorted(inputs.buttons),"pointer":inputs.pointer},program_left_s=left/FPS,
                           program=program,last_action=retour,frame=frame)
            frames = frames[-4:]
            transport.t = t
            if not arm.startswith(("25-", "26", "27", "28", "29")) and arm!="21-base":
                bas,haut = (.30,1.35) if agent.fenetre_vues_large else (.45,.75)
                ages = [t-quand for quand,_ in reversed(agent.images)
                        if bas <= t-quand <= haut and quand>=max(agent.rupture_t,agent.mort_t)]
                transport.view_dt_s = (min(ages,key=lambda dt:abs(dt-.55)) if agent.fenetre_vues_large
                                       else ages[0]) if ages else None
            try:
                action, cpu_ms = await asyncio.to_thread(decision, obs)
                ms = (time.monotonic()-take)*1000
                retour = await inputs.envoyer(action,frame,ms/1000)
                exceptions += (action.meta.get("phase22")=="erreur" or action.meta.get("phase26")=="erreur"
                               or action.meta.get("phase21")=="erreur")
                ticks.add({"episode":ident,"t":t,"tool":action.tool,"params":action.params,"meta":action.meta,
                           "step_ms":ms,"cpu_ms":cpu_ms,"refused":False,"program_left_s":left/FPS,
                           "application_frame":retour.get("frame")})
            except (TypeError, ValueError, KeyError) as exc:
                refus += 1
                retour = {"ok":False,"error":type(exc).__name__}
                ticks.add({"episode":ident,"t":t,"refused":True,"error":type(exc).__name__})
            decisions += 1
            if inputs.error:
                raise RuntimeError("Browser input failed: "+inputs.error)
            frame = max(frame+GRID,math.ceil((time.monotonic()-clock)*FPS/GRID)*GRID)
        await asyncio.sleep(max(0., clock+duration-time.monotonic()))
        lecteur = await page.evaluate("globalThis.ggaBenchScore")
    finally:
        if inputs.active_since is not None:
            inputs.active_time+=max(0.,min(time.monotonic(),clock+duration)-inputs.active_since)
        await inputs.fermer()
        await context.close()
        if arm.startswith(("27", "28", "29")):
            if agent.coach.fil is not None:                 # a thinking reply in flight: it is let to end
                await asyncio.to_thread(agent.coach.fil.join, 150)
            await asyncio.to_thread(agent.fermer)
        elif arm.startswith("26"):
            await asyncio.to_thread(agent.fermer)
        elif agent.coach.fil is not None:
            await asyncio.to_thread(agent.coach.fil.join, 46)
        if arm.startswith("24-") and agent.job24.fil is not None:
            await asyncio.to_thread(agent.job24.fil.join, 9)
        if arm.startswith("25-") and agent.job25.fil is not None:
            await asyncio.to_thread(agent.job25.fil.join, 17)
    raw = lecteur["raw"]
    rapport = None
    if spec.get("http"):
        from openjam27 import normaliser

        score, rapport = normaliser(raw, spec["scoring"])
    else:
        score = None if raw is None else min(1.,max(0.,raw/spec["scoring"]["reference"]))
    stats = (agent.bilan28() if arm.startswith("28") else agent.bilan27() if arm.startswith(("27", "29"))
             else agent.bilan26() if arm.startswith("26")
             else agent.bilan25() if arm.startswith("25-") else agent.bilan21() if arm=="21-base"
             else agent.bilan22())
    return {"id":ident,"bras":arm,"jeu":game,"graine":seed,"budget_s":duration,"dernier_t_s":transport.t,
            "rapport_reference":rapport,
            "endurance":duration>SECONDS, "score_progress_30s":lecteur["progress"],
            "rendu":{"game_s":duration},"refus_sdk":refus,"decisions":decisions,"exceptions":exceptions,
            "inputs_idle_s":max(0.,duration-inputs.active_time) if inputs.strict_grid else None,
            "duree_murale_s":time.monotonic()-started,"stats":stats,
            "score_local":{"raw":raw,"normalized":score,"raw_bounds":[raw,raw] if raw is not None else None,
                           "normalized_bounds":[score,score] if score is not None else None,"states":lecteur["states"]}}


def plan(manifest, smoke):
    if smoke:
        return [("22-plus",SMOKE_GAME,SEEDS[0],SECONDS)]
    campaign = manifest.get("campaign")
    if campaign in ("24-public", "25-public", "26-public", "26b-public", "27-public", "28-public"):
        raise ValueError("Public games use the official SDK on the authenticated client's computer")
    if campaign == "27-micro":                              # two games that react at once, each sampling, then the
        jeux = [j for j in ("far_from_ground_control", "stay_off_the_line") if j in manifest["games"]]    # full arm
        return [(bras, jeu, SEEDS[0], secondes) for bras, secondes in MICRO27
                for jeu in (jeux if bras != "27-bouclier" else jeux[:1])]
    if campaign in ("27-jam", "28-jam"):                    # every game once per arm, the arms' order turning
        arms = tuple(manifest["arms"])
        return [(arms[(n+k) % len(arms)], jeu, SEEDS[0], JAM_S27)
                for n, jeu in enumerate(manifest["games"]) for k in range(len(arms))]
    if campaign in DUEL_GRAINES29:                          # every game once per arm on this job's seed
        arms = tuple(manifest["arms"])
        return [(arms[(n+k) % len(arms)], jeu, DUEL_GRAINES29[campaign], JAM_S27)
                for n, jeu in enumerate(manifest["games"]) for k in range(len(arms))]
    if campaign == "28-latence":                            # the first web games, every arm on each, turn about
        arms = tuple(manifest["arms"])
        return [(arms[(n+k) % len(arms)], jeu, SEEDS[0], LATENCE_S28)
                for n, jeu in enumerate(list(manifest["games"])[:LATENCE_JEUX28]) for k in range(len(arms))]
    if campaign == "28-touches":                            # the two bench games whose gates the confirmation
        return [("28-final", jeu, graine, SECONDS) for graine in (*SEEDS, 40509, 40510)     # missed, on the four
                for jeu in ("inverse20", "esquive20")]                                      # seeds of Phase 27
    if campaign == "28-confirm":                            # the web games first: they are the ones that lost
        web = [jeu for jeu, spec in manifest["games"].items() if spec.get("http")]
        banc = [jeu for jeu, spec in manifest["games"].items() if not spec.get("http")]
        return ([("28-final", jeu, SEEDS[0], JAM_S27) for jeu in web]
                + [("28-final", jeu, graine, SECONDS) for graine in SEEDS for jeu in banc])
    if campaign == "26b-smoke":
        return [(bras, jeu, SEEDS[0], SECONDS) for bras, jeu in SMOKE26B]
    if campaign == "24-smoke":
        return [(bras, jeu, SEEDS[0], SECONDS) for jeu in ("donjon20", "atelier22")
                for bras in manifest["arms"]]
    if campaign == "25-smoke":
        return [("25-full",jeu,SEEDS[0],SECONDS) for jeu in ("donjon20","atelier22","plateforme22")]
    if campaign == "26-smoke":
        return [("26a-macro",jeu,SEEDS[0],SECONDS) for jeu in SMOKE26]
    seeds = SEEDS
    if campaign in ("24-cycle1", "24-cycle2", "25-cycle1", "25-cycle2", "26-cycle1", "26-cycle2", "26b-cycle1",
                    "26b-cycle2"):
        seeds = (*SEEDS,40509) if campaign.endswith("cycle1") else (*SEEDS,40509,40510)
    if campaign in ("27-mcore", "28-mcore"):
        seeds = (*SEEDS,40509,40510)
    jobs = []
    arms = tuple(manifest.get("arms", ARMS))
    for index,graine in enumerate(seeds):
        for n,jeu in enumerate(manifest["games"]):
            first = (index+n)%len(arms)
            order = (*arms[first:], *arms[:first])
            jobs.extend((bras,jeu,graine,SECONDS) for bras in order)
    if campaign == "23-cycle2":
        jobs.extend(("23-final", jeu, 61073, 300) for jeu in ("esquive20", "tir20", "donjon20", "atelier22"))
    if campaign == "24-cycle2":
        jobs.extend(("24-final", jeu, 61073, 300) for jeu in ("esquive20", "tir20", "donjon20", "atelier22"))
    if campaign == "25-cycle2":
        jobs.extend(("25-final", jeu, 61073, 300) for jeu in ("esquive20", "tir20", "donjon20", "atelier22"))
    if campaign == "26-cycle2":
        jobs.extend(("26a-final", jeu, 61073, 300) for jeu in ("esquive20", "tir20", "donjon20", "atelier22"))
    if campaign == "26b-cycle2":
        jobs.extend(("26b-final", jeu, 61073, 300) for jeu in ("esquive20", "tir20", "donjon20", "atelier22"))
    return jobs


def trancher(jobs, tranche):
    """One game in n of a plan, every arm and seed of it ("k/n", games counted in the plan's order): a long
    campaign sent as several short jobs loses one slice, not everything, when a job is taken back."""
    if not tranche:
        return jobs
    k, n = map(int, tranche.split("/"))
    if not 0 <= k < n:
        raise ValueError("Invalid slice")
    jeux = list(dict.fromkeys(jeu for _, jeu, *_ in jobs))
    gardes = set(jeux[k::n])
    return [job for job in jobs if job[1] in gardes]


def depot_local(dossier, out):
    """What the job leaves, copied to a folder (a mounted volume) instead of the private dataset."""
    dossier.mkdir(parents=True, exist_ok=True)

    def publish():
        for path in out.iterdir():
            if path.is_file() and path.suffix != ".tmp":
                shutil.copyfile(path, dossier/path.name)
    return publish


def proxy_diagnostic24(vie=900., delai=32., limite_octets=10_000_000):
    """Localhost-only model through the private, token-protected HF Jobs port."""
    finir = threading.Event()
    opener = build_opener(ProxyHandler({}))

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _ecrire(self, statut, corps):
            self.send_response(statut)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_GET(self):
            self._ecrire(200 if self.path=="/health" else 404,b"{}")

        def do_POST(self):
            if self.path=="/finish":
                self._ecrire(200,b"{}")
                finir.set()
                return
            if self.path!="/v1/chat/completions":
                self._ecrire(404,b"{}")
                return
            try:
                limite=int(self.headers.get("Content-Length","0"))
            except ValueError:
                limite=0
            if not 0<limite<=limite_octets:
                self._ecrire(413,b"{}")
                return
            data = self.rfile.read(limite)
            entree = Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",data=data,
                             headers={"Content-Type":"application/json"})
            try:
                with opener.open(entree,timeout=delai) as res:
                    self._ecrire(res.status,res.read())
            except HTTPError as erreur:
                self._ecrire(erreur.code,b"{}")
            except (OSError,TimeoutError):
                self._ecrire(502,b"{}")

    with ThreadingHTTPServer(("0.0.0.0",PORT_DIAGNOSTIC24),Proxy) as serveur:
        fil=threading.Thread(target=serveur.serve_forever,daemon=True)
        fil.start()
        try:
            finir.wait(vie)
        finally:
            serveur.shutdown()


async def run(root, out, manifest, smoke, publish):
    from playwright.async_api import async_playwright

    observation, check = imports_local_protocol()
    appels, ticks = Log(out/"calls.jsonl"), Log(out/"ticks.jsonl")
    jobs = trancher(plan(manifest, smoke), os.environ.get("GGA_TRANCHE", ""))
    jeux_http = None
    if any(spec.get("http") for spec in manifest["games"].values()):
        from openjam27 import servir

        jeux_http = servir(root)
    d = {"model":MODEL,"provider":"HF Jobs RTX PRO 6000","revision":manifest["revision"],
         "arms":list(dict.fromkeys(x[0] for x in jobs)),"sha256":manifest["arms"],
         "plan":list(dict.fromkeys((g,s,d) for _,g,s,d in jobs if d==SECONDS)),
         "endurance_plan":list(dict.fromkeys((g,s,d) for _,g,s,d in jobs if d>SECONDS)),
         "runtime":f'{manifest["engine"]} SGLang, private HF Jobs, local Chromium, independent browser harness',
         "episodes":[]}
    child_env = {k:v for k,v in os.environ.items() if k != "HF_TOKEN"}
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, env=child_env)
        for arm,game,seed,duration in jobs:
            e = await episode(root,browser,manifest,arm,game,seed,appels,ticks,observation,check,duration)
            d["episodes"].append(e)
            write_json(out/"duel.json",d)
            print(json.dumps({k:v for k,v in e.items() if k not in ("stats",)},ensure_ascii=False),flush=True)
            if (smoke or manifest["campaign"] in {"24-smoke","25-smoke","26-smoke","26b-smoke","27-micro"}
                    or len(d["episodes"])%3==0):
                await asyncio.to_thread(publish)
        await browser.close()
    if jeux_http is not None:
        jeux_http.shutdown()
    if smoke:
        e = d["episodes"][0]
        actors = [row for line in (out/"calls.jsonl").read_text(encoding="utf-8").splitlines()
                  if (row:=json.loads(line))["role"]=="actor"]
        succes = [row for row in actors if row.get("http_status")==200]
        temps = [row["latency_ms"] for row in succes]
        empty = sum(not row.get("reply","").strip() for row in succes)
        morts = [x for x in e["stats"]["morts"] if x.startswith("test:")]
        rapport = {"episode":e["id"],"complet":e["rendu"]["game_s"]==SECONDS,"score":e["score_local"],
                   "appels_acteur":len(actors),"succes_acteur":len(succes),"reponse_vide":empty,
                   "morts_test":morts,"died_rejetes":e["stats"].get("died_rejetes22"),
                   "refus_contrat":e["refus_sdk"],"exceptions":e["exceptions"],
                   "acteur_ms_p50":median(temps) if temps else None,
                   "acteur_ms_p95":quantiles(temps,n=20,method="inclusive")[-1] if len(temps)>1 else None}
        rapport["ok"] = (rapport["complet"] and bool(temps) and not any((empty,morts,e["refus_sdk"],
                         e["exceptions"],len(succes)!=len(actors))))
        write_json(out/"smoke.json",rapport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack",type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--private-repo")
    parser.add_argument("--evidence-dir", type=Path, help="leave the evidence in this folder, not in the private dataset")
    parser.add_argument("--run-id")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--campaign", choices=("22", "23-cycle1", "23-cycle2", *CAMPAIGNS24, *CAMPAIGNS25,
                                               *CAMPAIGNS26, *CAMPAIGNS26B, *CAMPAIGNS27, *CAMPAIGNS28, *CAMPAIGNS29),
                        default="22")
    parser.add_argument("--micro", action="store_true")
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--engine-profile", choices=("a20","a24","a27"), default="a20")
    parser.add_argument("--openjam", type=Path)
    args = parser.parse_args()
    if args.pack:
        meta = pack(args.pack.resolve(),args.revision,campaign=args.campaign,micro=args.micro,
                    engine_profile=args.engine_profile,multi=args.multi,openjam=args.openjam)
        print(json.dumps(meta,ensure_ascii=False))
        return
    from hf_rtx6000_runtime import serve

    root = Path(__file__).resolve().parent
    out = Path("/work/a20/output")
    out.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((root/"manifest.json").read_bytes())
    for path, expected in manifest["files"].items():
        if digest((root/path).read_bytes()) != expected:
            raise ValueError("Bundle fingerprint mismatch: "+path)
    if args.evidence_dir is not None:
        publish = depot_local(args.evidence_dir, out)
    else:
        from hf_rtx6000_runtime import publisher

        publish = publisher(args.private_repo,args.run_id,out)
    proc = None
    try:
        if manifest["campaign"] in ("29-calibration", "29-morceaux"):    # no game: the engine under several launch settings
            from calibration29 import calibrer29

            calibrer29(manifest, out, serve, publish)
            return
        proc = serve(manifest,out)
        publish()
        if manifest["campaign"] in ("27-public", "28-public"):   # the public games, a coach that thinks
            proxy_diagnostic24(vie=3600., delai=160., limite_octets=40_000_000)
        elif manifest["campaign"] in {"24-public", "25-public", "26-public", "26b-public"}:
            proxy_diagnostic24()
        else:
            asyncio.run(run(root,out,manifest,args.smoke,publish))
    except BaseException as exc:
        write_json(out/"failure.json",{"error":type(exc).__name__})
        raise
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=5)
        publish()


if __name__ == "__main__":
    main()
