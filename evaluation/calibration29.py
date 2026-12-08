"""Phase 29, stage 1: what the engine does with the player's request, measured before any line of the agent.

The game takes a reply at the first point of its 200 ms grid after the reply arrives, so the player's call is
worth what it leaves of a grid step. This job plays no game. It starts the engine of the phase (same weights,
same wheels) under a few launch settings and, under each, sends the player's request in several shapes, alone,
while a coach-like request is in flight, and while a heavy one is (ten thousand tokens the engine has never read,
as after a change of the coach's effort): the pictures it carries, where its stable text is written, whether the
reply is decoded under the command grammar. For every call it keeps the duration, the tokens read from the cache
and the tokens written; for the coach-like requests, their duration and their tokens a second.

A first run (the engine as it is, pictures of 640 at most) gave: one picture of 640 and the stable text in the
system message, 248 ms in the middle and 265 at the ninth decile alone, 273 and 293 beside a coach-like request,
against 298 and 408, then 324 and 435, for two pictures; 768 tokens read from the cache in every shape, the head
of the request sent first on its own included (that shape is gone from this file); replies of 9 tokens against 15
to 18 when the stable text is in the system message.

A second run (the real sizes) gave, alone, beside a coach-like request and beside a heavy one: the request of
Phase 27 (pictures of 1024 and 512), 445, 451 and 505 ms in the middle, 611 to 694 at the ninth decile; one
picture of 768, the stable text in the system message and the grammar, 254, 274 and 289 ms, 270 to 293 at the
ninth decile; 640 instead of 768, no faster. The two settings with the priority did not start: the engine
refuses it under its scheduling policy "lpm" (they are written here with "fcfs" since).

In the duel on real games that followed, the call lasted 308 ms in the middle and 433 at the ninth decile, not
293: one call in eight started within two seconds of a coach request and waited for the engine to read it (ninth
decile 1.1 s), and one in eight wrote more than twenty tokens (432 ms in the middle). The loads above start their
coach-like request before the cell and never meet its reading. Hence a fourth load, "relit": requests that are
all reading (ten thousand new tokens, a few tokens written), one after another; and shapes whose reply is held
to two commands.

A third run (on Modal's card of the same model; one job, so the cells compare) measured it: beside requests that
are all reading, the call of the chosen shape lasted 359 ms in the middle and 1 558 at the ninth decile (208 and
249 alone): a call that arrives while the engine reads a long request waits for that reading to end. The
priority changes nothing to it (283 and 1 559): it does not interrupt a reading under way. Reading in pieces of
256 tokens is worse on both sides: the player's own request is cut in four (430 ms alone, 473 at the ninth
decile) and the long reading lasts five seconds (ninth decile of the player's call: 5.4 s). A reply held to two
commands costs nothing and trims the tail a little (245 against 282 at the ninth decile beside a coach).
Hence the campaign "29-morceaux": pieces of 4096, 2048 and 1024 tokens, which leave the player's request (some
850 new tokens) in one piece, on the two shapes that matter, under every load.
It gave, for the chosen shape beside requests that are all reading (middle and ninth decile of the call, one job):
266 and 1 560 ms as the engine is launched (8192), 283 and 1 627 with pieces of 4096, 333 and 1 730 with 2048, 295
and 2 105 with 1024; alone and beside a coach, nothing moved. No size of the pieces lets the player's call in
during a reading: the engine keeps the launch settings of Phase 27, and what is left of the tail in a game (one
call in seven starts within two seconds of a coach request; a quarter of those last more than 800 ms) is the
price of one card for two readers.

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
# (The engine orders its requests by priority under the policies "fcfs" and "lof" only; it runs under "lpm".)
VARIANTES29 = (
    ("base", (), {}),
    ("priorite", ("--enable-priority-scheduling",), {"--schedule-policy": "fcfs"}),
    ("priorite-morceaux-256", ("--enable-priority-scheduling",), {"--schedule-policy": "fcfs", "--chunked-prefill-size": "256"}),
)
# 29-morceaux: the size of the pieces the engine reads a long request in (8192 tokens as it is launched)
MORCEAUX29 = (("base", (), {}),)+tuple((f"morceaux-{n}", (), {"--chunked-prefill-size": str(n)}) for n in (4096, 2048, 1024))
FORMES_MORCEAUX29 = ("a27", "systeme-768-grammaire")
# shapes of the player's request: (pictures' long sides, stable text in the system message, grammar)
FORMES29 = {
    "a27": ((512, 1024), False, False),                      # the request of Phase 27 as it is
    "une-1024": ((1024,), False, False),
    "une-640": ((640,), False, False),
    "systeme-1024": ((1024,), True, False),
    "systeme-768": ((768,), True, False),
    "systeme-640": ((640,), True, False),
    "systeme-768-grammaire": ((768,), True, True),
    "systeme-768-deux": ((768,), True, "regex_court"),      # the reply held to two commands
    "systeme-640-grammaire": ((640,), True, True),
    "systeme-512-grammaire": ((512,), True, True),
}
CHARGES29 = ("seul", "coach", "lourd", "relit")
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


def textes29(acteur, coach, regex, regex_court):
    """What the job sends, as one file of the bundle: the two sets of instructions and the grammar of the agent
    (whole, and held to two commands), and the texts above."""
    return {"acteur": acteur, "coach": coach, "regex": regex, "regex_court": regex_court, "stable": STABLE29,
            "mobile": MOBILE29, "tour_coach": TOUR_COACH29}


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
    cotes, en_systeme, grammaire = FORMES29[forme]
    mobile = textes["mobile"].replace("{k}", str(k))
    systeme = textes["acteur"]+("\n\nTHIS GAME:\n"+textes["stable"] if en_systeme else "")
    texte = mobile if en_systeme else textes["stable"]+"\n"+mobile
    corps = {"model": MODELE29, "max_tokens": 96, "temperature": 0., "top_p": 1., "top_k": 1,
             "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True, "stop": ["\n"],
             "messages": [{"role": "system", "content": systeme},
                          {"role": "user", "content": [*(image29(c, 1000*k+c) for c in cotes), {"type": "text", "text": texte}]}]}
    if grammaire:
        corps["regex"] = textes[grammaire if isinstance(grammaire, str) else "regex"]
    if priorite is not None:
        corps["priority"] = priorite
    return corps


def requete_coach29(textes, k, priorite=None, lourd=False, relit=False):
    """A coach-like request: its instructions, three large pictures, a long turn, thinking on. `lourd`: the turn
    opens on some ten thousand tokens that no earlier request held, as a conversation read again from its start.
    `relit`: that, and a few tokens written with no thinking: a request that is all reading."""
    corps = {"model": MODELE29, "max_tokens": 2600, "temperature": .6, "top_p": .95, "top_k": 20, "skip_special_tokens": True,
             "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "medium"},
             "messages": [{"role": "system", "content": textes["coach"]},
                          {"role": "user", "content": [*(image29(1024, 7000+10*k+i) for i in range(3)),
                                                       {"type": "text", "text": textes["tour_coach"].replace("{k}", str(k))}]}]}
    if lourd or relit:
        passe = "\n".join(f"Earlier turn {k}.{i}: "+textes["tour_coach"].replace("{k}", str((k+i) % 10)) for i in range(34))
        corps["messages"][1]["content"].insert(0, {"type": "text", "text": passe})
    if relit:
        corps.update(max_tokens=24, chat_template_kwargs={"enable_thinking": False, "preserve_thinking": True})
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

    def __init__(self, ouvrir, textes, priorite, charge="coach"):
        self.ouvrir, self.textes, self.priorite, self.charge = ouvrir, textes, priorite, charge
        self.lignes, self.fin = [], threading.Event()
        self.fil = threading.Thread(target=self._tourner, daemon=True)

    def _tourner(self):
        k = 0
        while not self.fin.is_set():
            k += 1
            self.lignes.append(poster29(self.ouvrir, requete_coach29(
                self.textes, k, self.priorite, self.charge == "lourd", self.charge == "relit"), 180))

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

    def serie():
        for k in range(APPELS29):
            lignes.append(poster29(ouvrir, requete_acteur29(textes, forme, k+1, acteur), 30))
    if charge != "seul":
        with Charge29(ouvrir, textes, coach, charge) as fond:
            serie()
        coachs = fond.lignes
    else:
        serie()
    return {"forme": forme, "charge": charge, "appels": lignes, "coach": coachs}


def resume29(cellule):
    """The middle, the ninth decile and the tokens of a cell, for the log of the job."""
    bons = [x for x in cellule["appels"] if "erreur" not in x]
    ms = sorted(x["ms"] for x in bons)
    if not ms:
        return {"forme": cellule["forme"], "charge": cellule["charge"], "erreurs": len(cellule["appels"])}
    moyenne = lambda cle: sum(x.get(cle) or 0 for x in bons)/len(bons)
    return {"forme": cellule["forme"], "charge": cellule["charge"], "n": len(ms), "p50": round(ms[len(ms)//2]),
            "p90": round(ms[min(len(ms)-1, int(.9*len(ms)))]), "entree": round(moyenne("entree")),
            "cache": round(moyenne("cache")), "images": round(moyenne("images")), "sortie": round(moyenne("sortie"), 1),
            "erreurs": len(cellule["appels"])-len(bons),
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


def environnement29(proc):
    """The environment the engine was started in (the first start prepares it: compilers, libraries, caches)."""
    brut = Path(f"/proc/{proc.pid}/environ").read_bytes()
    return dict(ligne.decode().split("=", 1) for ligne in brut.split(b"\0") if b"=" in ligne)


def relancer29(args, out, env, ouvrir, delai=900.):
    """The engine again under other arguments, in the environment of its first start: nothing is installed twice."""
    with (out/"sglang.log").open("wb") as journal:
        proc = subprocess.Popen(args, env=env, stdout=journal, stderr=subprocess.STDOUT, start_new_session=True)
    debut = time.monotonic()
    try:
        while time.monotonic()-debut < delai:
            if proc.poll() is not None:
                raise RuntimeError(f"SGLang exited ({proc.returncode})")
            try:
                with ouvrir(Request(URL29.rsplit("/v1/", 1)[0]+"/health"), timeout=2) as reponse:
                    if reponse.status == 200:
                        return proc
            except OSError:
                pass
            time.sleep(1.)
        raise TimeoutError("The engine did not come back")
    except BaseException:
        arreter29(proc)
        raise


def calibrer29(manifest, out, serve, publish, *, ouvrir=None, arreter=arreter29, variantes=None, formes=None,
               environnement=environnement29, relancer=relancer29):
    """Every launch setting in turn: start the engine, measure every shape alone, beside a coach-like request
    and beside a heavy one, stop the engine. What was measured is written and published after each setting."""
    ouvrir = ouvrir or build_opener(ProxyHandler({})).open
    morceaux = manifest.get("campaign") == "29-morceaux"
    variantes = variantes or (MORCEAUX29 if morceaux else VARIANTES29)
    formes = formes or (FORMES_MORCEAUX29 if morceaux else tuple(FORMES29))
    env = None
    textes = manifest.get("textes") or json.loads((Path(__file__).resolve().parent/"calibration29.json").read_bytes())
    rapport = {"revision": manifest["revision"], "moteur": manifest["engine"], "appels_par_cellule": APPELS29, "variantes": []}
    for nom, ajouts, remplacements in variantes:
        entree = {"variante": nom, "ajouts": list(ajouts), "remplacements": dict(remplacements), "cellules": []}
        rapport["variantes"].append(entree)
        proc = None
        debut = time.monotonic()
        try:
            args = arguments29(manifest["arguments"], ajouts, remplacements)
            if env is None:
                proc = serve({**manifest, "arguments": args}, out)
                env = environnement(proc)
            else:
                proc = relancer(args, out, env, ouvrir)
            entree["pret_s"] = round(time.monotonic()-debut, 1)
            priorites = (PRIORITE_ACTEUR29, PRIORITE_COACH29) if "--enable-priority-scheduling" in ajouts else (None, None)
            for k in range(3):                               # the engine's first calls are not measured
                poster29(ouvrir, requete_acteur29(textes, "a27", 900+k, priorites[0]), 60)
            for charge in CHARGES29:
                for forme in formes:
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
