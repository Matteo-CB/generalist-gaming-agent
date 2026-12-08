"""Phase 29, stage 1: what the engine does with the player's request, measured before any line of the agent.

The game takes a reply at the first point of its 200 ms grid after the reply arrives, so the player's call is
worth what it leaves of a grid step. This job plays no game. It starts the engine of the phase (same weights,
same wheels) under a few launch settings and, under each, sends the player's request in several shapes, alone and
while a coach-like request is in flight: the pictures it carries, where its stable text is written, whether the
head of the request was sent once on its own first (so that the engine holds a point to resume from at its end),
whether the reply is decoded under the command grammar. For every call it keeps the duration, the tokens read
from the cache and the tokens written; for the coach-like requests, their duration and their tokens a second.

Nothing here knows a game: the pictures are drawn at random and the texts are written for this file.
"""
import base64
import io
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

URL29 = "http://127.0.0.1:19010/v1/chat/completions"
MODELE29 = "phase11-qwen"
APPELS29 = 24                    # calls of the player in each cell
# launch settings: what is added to the engine's arguments, and what replaces the value of one of them
VARIANTES29 = (
    ("base", (), {}),
    ("priorite", ("--enable-priority-scheduling",), {}),
    ("priorite-morceaux-256", ("--enable-priority-scheduling",), {"--chunked-prefill-size": "256"}),
)
# shapes of the player's request: (pictures' long sides, stable text in the system message, head sent first, grammar)
FORMES29 = {
    "a27": ((160, 640), False, False, False),               # the request of Phase 27 as it is
    "une": ((640,), False, False, False),
    "une-512": ((512,), False, False, False),
    "une-384": ((384,), False, False, False),
    "une-grammaire": ((640,), False, False, True),
    "systeme": ((640,), True, False, False),
    "systeme-amorce": ((640,), True, True, False),
    "systeme-amorce-grammaire": ((640,), True, True, True),
}
PRIORITE_ACTEUR29, PRIORITE_COACH29 = 20, 0
# The texts of the requests, written for this file: the length of a real turn, no game behind them.
STABLE29 = (
    "Brief: Steer the ship between the falling rocks and collect the green crystals; each crystal is worth ten points "
    "and the run ends when a rock touches the ship.\nControls: Arrow keys move the ship. Space fires. Enter starts a run.\n"
    "NOTES from your coach:\nSCREEN: The ship is the white triangle near the bottom; rocks are the grey squares falling "
    "from the top; crystals are small green diamonds.\nLEARNED: Rocks fall straight down at a constant speed. Holding a "
    "direction moves the ship about 60 grid units per half second. Firing destroys small rocks only. After a game over "
    "Enter starts a new run at once.\nPLAN: Stay in the lower third, move sideways out of the column of the nearest rock, "
    "and pass under crystals when no rock is within 150 units above them.\n"
    "LESSONS from earlier failures in this game:\nDied at 140 points pinned against the left edge: keep at least 100 "
    "units from both edges. Died at 60 points chasing a crystal under a rock: let it go when a rock is above it.")
MOBILE29 = (
    "Game time: {k}2 s played, 5{k}0 s left.\nRecent inputs (oldest first):\n"
    "  t={k}0s: hold ArrowLeft 300 -> screen change while it ran: 2.1%\n"
    "  t={k}1s: hold ArrowRight+Space 400 -> screen change while it ran: 3.4%\n"
    "  t={k}1s: hold ArrowRight 300 -> screen change while it ran: 1.8%\n"
    "  t={k}2s: tap Space -> screen change while it ran: not seen yet\n"
    "The screenshot is NOW. Your commands:")
TOUR_COACH29 = (
    "Brief: Steer the ship between the falling rocks and collect the green crystals; each crystal is worth ten points.\n"
    "Controls: Arrow keys move the ship. Space fires. Enter starts a run.\nGame time: {k}5 s played, 5{k}0 s left.\n"
    "Score readings so far: 10s: 20, 20s: 60, 30s: 60\nRecent inputs (oldest first; in live mode they are what the fast "
    "player or a controller sent, not your ACT, which runs only when the player is stuck):\n"
    + "".join("  t=%ds: hold ArrowLeft 300 -> screen change while it ran: %d.%d%%\n" % (i, i % 4, i % 7) for i in range(1, 9))
    + "Screenshots: 12 s ago, 6 s ago, and NOW (last).")


def textes29(acteur, coach, regex):
    """What the job sends, as one file of the bundle: the two sets of instructions and the grammar of the agent,
    and the texts above."""
    return {"acteur": acteur, "coach": coach, "regex": regex, "stable": STABLE29, "mobile": MOBILE29, "tour_coach": TOUR_COACH29}


def arguments29(base, ajouts, remplacements):
    """The engine's arguments under one launch setting."""
    args = list(base)
    for nom, valeur in remplacements.items():
        if nom not in args:
            raise ValueError("Unknown engine argument: "+nom)
        args[args.index(nom)+1] = valeur
    return args+[a for a in ajouts if a not in args]


def image29(cote, graine):
    """A screenshot-like picture, 4:3, its long side `cote`: a dark field, coloured boxes, never twice the same."""
    import numpy as np
    from PIL import Image

    hasard = np.random.default_rng(graine)
    l, h = cote, max(16, round(cote*3/4))
    img = np.full((h, l, 3), (18, 20, 30), np.uint8)
    for _ in range(40):
        x, y = int(hasard.integers(0, l-8)), int(hasard.integers(0, h-8))
        w, t = int(hasard.integers(4, max(6, l//8))), int(hasard.integers(4, max(6, h//8)))
        img[y:y+t, x:x+w] = hasard.integers(30, 255, 3)
    tampon = io.BytesIO()
    Image.fromarray(img).save(tampon, format="JPEG", quality=90)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"+base64.b64encode(tampon.getvalue()).decode()}}


def requete_acteur29(textes, forme, k, priorite=None):
    """The body of one call of the player in this shape; k makes its pictures and its moving text new."""
    cotes, en_systeme, _, grammaire = FORMES29[forme]
    mobile = textes["mobile"].replace("{k}", str(k))
    systeme = textes["acteur"]+("\n\nTHIS GAME:\n"+textes["stable"] if en_systeme else "")
    texte = mobile if en_systeme else textes["stable"]+"\n"+mobile
    corps = {"model": MODELE29, "max_tokens": 96, "temperature": 0., "top_p": 1., "top_k": 1,
             "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True, "stop": ["\n"],
             "messages": [{"role": "system", "content": systeme},
                          {"role": "user", "content": [*(image29(c, 1000*k+c) for c in cotes), {"type": "text", "text": texte}]}]}
    if grammaire:
        corps["regex"] = textes["regex"]
    if priorite is not None:
        corps["priority"] = priorite
    return corps


def amorce29(textes, priorite=None):
    """The head of the player's request on its own (instructions and stable text, a one-word user turn, one token
    asked): after it the engine has read that head once to its end."""
    corps = {"model": MODELE29, "max_tokens": 1, "temperature": 0., "top_p": 1., "top_k": 1,
             "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True,
             "messages": [{"role": "system", "content": textes["acteur"]+"\n\nTHIS GAME:\n"+textes["stable"]},
                          {"role": "user", "content": [{"type": "text", "text": "Ready."}]}]}
    if priorite is not None:
        corps["priority"] = priorite
    return corps


def requete_coach29(textes, k, priorite=None):
    """A coach-like request: its instructions, three large pictures, a long turn, thinking on."""
    corps = {"model": MODELE29, "max_tokens": 2600, "temperature": .6, "top_p": .95, "top_k": 20, "skip_special_tokens": True,
             "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "medium"},
             "messages": [{"role": "system", "content": textes["coach"]},
                          {"role": "user", "content": [*(image29(1024, 7000+10*k+i) for i in range(3)),
                                                       {"type": "text", "text": textes["tour_coach"].replace("{k}", str(k))}]}]}
    if priorite is not None:
        corps["priority"] = priorite
    return corps


def poster29(ouvrir, corps, delai):
    """One call: what it cost and gave, or the error it ended on."""
    debut = time.perf_counter()
    ligne = {}
    try:
        requete = Request(URL29, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
        with ouvrir(requete, timeout=delai) as reponse:
            sortie = json.loads(reponse.read())
        usage = sortie.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        choix = sortie["choices"][0]
        message = choix.get("message") or {}
        ligne = {"entree": usage.get("prompt_tokens"), "cache": details.get("cached_tokens"),
                 "images": details.get("image_tokens"), "sortie": usage.get("completion_tokens"),
                 "fin": choix.get("finish_reason"), "reponse": str(message.get("content") or "")[:80]}
    except Exception as erreur:
        ligne = {"erreur": f"{type(erreur).__name__}: {erreur}"[:160]}
    ligne["ms"] = (time.perf_counter()-debut)*1000
    return ligne


class Charge29:
    """Coach-like requests one after another in a thread, while a cell of the player's calls is measured."""

    def __init__(self, ouvrir, textes, priorite):
        self.ouvrir, self.textes, self.priorite = ouvrir, textes, priorite
        self.lignes, self.fin = [], threading.Event()
        self.fil = threading.Thread(target=self._tourner, daemon=True)

    def _tourner(self):
        k = 0
        while not self.fin.is_set():
            k += 1
            self.lignes.append(poster29(self.ouvrir, requete_coach29(self.textes, k, self.priorite), 180))

    def __enter__(self):
        self.fil.start()
        time.sleep(1.5)                                      # the first request is in flight when the cell starts
        return self

    def __exit__(self, *_):
        self.fin.set()
        self.fil.join(200)


def cellule29(ouvrir, textes, forme, charge, priorites):
    """The calls of one shape under one load: every call, and the coach-like requests that ran beside them."""
    acteur, coach = priorites
    lignes, coachs = [], []
    if FORMES29[forme][2]:
        lignes.append({"amorce": True, **poster29(ouvrir, amorce29(textes, acteur), 30)})

    def serie():
        for k in range(APPELS29):
            lignes.append(poster29(ouvrir, requete_acteur29(textes, forme, k+1, acteur), 30))
    if charge:
        with Charge29(ouvrir, textes, coach) as fond:
            serie()
        coachs = fond.lignes
    else:
        serie()
    return {"forme": forme, "charge": bool(charge), "appels": lignes, "coach": coachs}


def resume29(cellule):
    """The middle, the ninth decile and the tokens of a cell, for the log of the job."""
    bons = [x for x in cellule["appels"] if "erreur" not in x and not x.get("amorce")]
    ms = sorted(x["ms"] for x in bons)
    if not ms:
        return {"forme": cellule["forme"], "charge": cellule["charge"], "erreurs": len(cellule["appels"])}
    moyenne = lambda cle: sum(x.get(cle) or 0 for x in bons)/len(bons)
    return {"forme": cellule["forme"], "charge": cellule["charge"], "n": len(ms), "p50": round(ms[len(ms)//2]),
            "p90": round(ms[min(len(ms)-1, int(.9*len(ms)))]), "entree": round(moyenne("entree")),
            "cache": round(moyenne("cache")), "images": round(moyenne("images")), "sortie": round(moyenne("sortie"), 1),
            "erreurs": len(cellule["appels"])-len(bons)-sum(bool(x.get("amorce")) for x in cellule["appels"]),
            "coach_n": len(cellule["coach"])}


def arreter29(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def calibrer29(manifest, out, serve, publish, *, ouvrir=None, arreter=arreter29, variantes=VARIANTES29):
    """Every launch setting in turn: start the engine, measure every shape alone then beside a coach-like
    request, stop the engine. What was measured is written and published after each setting."""
    ouvrir = ouvrir or build_opener(ProxyHandler({})).open
    textes = manifest.get("textes") or json.loads((Path(__file__).resolve().parent/"calibration29.json").read_bytes())
    rapport = {"revision": manifest["revision"], "moteur": manifest["engine"], "appels_par_cellule": APPELS29, "variantes": []}
    for nom, ajouts, remplacements in variantes:
        entree = {"variante": nom, "ajouts": list(ajouts), "remplacements": dict(remplacements), "cellules": []}
        rapport["variantes"].append(entree)
        proc = None
        debut = time.monotonic()
        try:
            proc = serve({**manifest, "arguments": arguments29(manifest["arguments"], ajouts, remplacements)}, out)
            entree["pret_s"] = round(time.monotonic()-debut, 1)
            priorites = (PRIORITE_ACTEUR29, PRIORITE_COACH29) if "--enable-priority-scheduling" in ajouts else (None, None)
            for k in range(3):                               # the engine's first calls are not measured
                poster29(ouvrir, requete_acteur29(textes, "a27", 900+k, priorites[0]), 60)
            for charge in (False, True):
                for forme in FORMES29:
                    cellule = cellule29(ouvrir, textes, forme, charge, priorites)
                    entree["cellules"].append(cellule)
                    print(json.dumps({"variante": nom, **resume29(cellule)}), flush=True)
        except Exception as erreur:
            entree["erreur"] = f"{type(erreur).__name__}: {erreur}"[:300]
            print(json.dumps({"variante": nom, "erreur": entree["erreur"]}), flush=True)
        finally:
            arreter(proc)
            journal = out/"sglang.log"
            if journal.is_file():
                journal.replace(out/f"sglang-{nom}.log")
            (out/"calibration.json").write_text(json.dumps(rapport, ensure_ascii=False)+"\n", encoding="utf-8")
            publish()
    return rapport
