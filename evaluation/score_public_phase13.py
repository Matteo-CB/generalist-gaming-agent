"""Local public-game measurements for the benchmark process only."""
from __future__ import annotations

import io
import math
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

from gga.scoring import floor_of, normalize
from gga.state import Hook, Reader, reader_js


# Public bundle anchors documented in GGA 101. Only the evaluator constructs a Game.
EXACT13 = {
    "off_line": ("Racing/off-line/web_build/src/js/script.js", (),
                 "return typeof score==='number'?{state:'playing',value:score}:{state:'loading',value:0}"),
    "asteroid_capitalist": ("Action/asteroid-capitalist/web_build/dist/app.js",
        (("var x={score:0};", "var x={score:0};globalThis.__phase13_counter=x;"),),
        "const counter=globalThis.__phase13_counter;"
        "return counter?{state:'playing',value:counter.score}:{state:'loading',value:0}"),
    "blarglike": ("Adventure/blarglike/web_build/html5game/Blarglike.js", (),
                  "const p=globalThis.global;"
                  "return p&&Number.isFinite(p.gmlplayer_floor)&&Number.isFinite(p.gmlplayer_nutrients)"
                  "?{state:'playing',value:p.gmlplayer_floor*p.gmlplayer_nutrients}:{state:'loading',value:0}"),
}
JEUX_SCORE13 = frozenset((*EXACT13, "cavebots"))


def installer_lecteurs13(racine: Path, *, lire_etages=False):
    from gga import readers
    from gga.spec import load_games

    jeux = load_games()
    manifest = dict((path.strip(), digest) for digest, path in
                    (line.split(None, 1) for line in (racine/"assets.sha256").read_text().splitlines() if line.strip()))
    try:
        import gga.readers.pause  # noqa: F401
    except ModuleNotFoundError as e:
        if e.name != "gga.readers.pause":
            raise
        pause = types.ModuleType("gga.readers.pause")
        pause.pause_input_script = lambda game_id: None
        pause.without_pause = lambda reader: reader
        sys.modules[pause.__name__] = pause
        readers.pause = pause
    for jeu, (path, edits, body) in EXACT13.items():
        if not jeux[jeu].published:
            raise ValueError(f"Reader outside published practice: {jeu}")
        declaration = ""
        if lire_etages and jeu == "blarglike":
            declaration = "let __ggaPhase13BFloorMax=0;"
            body = ("const p=globalThis.global;"
                    "if (!p||!Number.isFinite(p.gmlplayer_floor)||!Number.isFinite(p.gmlplayer_nutrients))"
                    "return {state:'loading',value:0};"
                    "__ggaPhase13BFloorMax=Math.max(__ggaPhase13BFloorMax,p.gmlplayer_floor);"
                    "return {state:'playing',value:p.gmlplayer_floor*p.gmlplayer_nutrients,"
                    "details:{floor_max:__ggaPhase13BFloorMax}};")
        hook = Hook(path, manifest[path], replace=edits, append=declaration+reader_js(body))
        hook.apply((racine/"assets"/path).read_bytes())
        readers.READERS[jeu] = Reader(jeu, (hook,))


def hud_cave13(jpeg):
    # The resource row occupies the fixed bottom band throughout active play.
    with Image.open(io.BytesIO(jpeg)) as im:
        w, h = im.size
        bas = np.asarray(im.convert("RGB").crop((0, round(h*.94), w, round(h*.99)))
                         .resize((800, 24))).astype(np.int16)
    cyan = (bas[..., 1] > 95) & (bas[..., 2] > 115) & (bas[..., 0] * 13 < 10 * bas[..., 1])
    zones = ((0,100), (250,350), (500,600))
    return all(np.count_nonzero(cyan[:, a:b]) >= 45 and 12 < bas[:, a:b].mean() < 75 for a,b in zones)


class ScoreCave13:
    """Estimate whole seconds from the visible battle HUD with transition bounds.

    Public games.json documents the active battle clock at 1:1 with game time.
    Sampled transition intervals are retained. A terminal screen without a read
    result cannot distinguish victory (600) and defeat; keep that uncertainty.
    """
    def __init__(self):
        self.last = None
        self.debut = None
        self.bas = 0.
        self.haut = 0.
        self.terminal_incertain = False
        self.captures = 0
        self.trous = 0
        self.transitions = []

    def observer(self, t, actif):
        if self.last is not None and t <= self.last[0]:
            return
        self.captures += 1
        ancien, actif_avant = self.last if self.last else (0., False)
        if self.last and t-ancien > 1.0:
            self.trous += 1
        if actif and not actif_avant:
            self.debut = (ancien, t)
            self.transitions.append(("joue", ancien, t))
        if actif_avant and not actif:
            self.terminal_incertain = True
            self.haut = max(self.haut, t-self.debut[0])
            self.transitions.append(("fin", ancien, t))
            self.debut = None
        if actif:
            self.bas = max(self.bas, t-self.debut[1])
            self.haut = max(self.haut, t-self.debut[0])
        self.last = t, actif

    def rapport(self, scoring, limite):
        if self.last is None:
            return {"source": "hud_visible", "raw": None, "normalized": None}
        haut = self.haut
        if self.last[1]:
            haut = max(haut, limite-self.debut[0])
        if self.terminal_incertain:
            haut = max(haut, scoring["reference"])
        bas = max(0, math.floor(self.bas))
        haut = max(bas, math.floor(haut))
        return enveloppe13(scoring, bas, haut, "hud_visible_intervalle", self.transitions,
                            self.captures, self.trous, self.terminal_incertain)


def enveloppe13(scoring, bas, haut, source, transitions=(), captures=None, trous=0, terminal=False):
    reference, direction, floor = scoring["reference"], scoring.get("direction", "maximize"), floor_of(scoring)
    s0, s1 = sorted(normalize(v, reference, direction, floor) for v in (bas, haut))
    return {"metric": scoring["metric"], "source": source, "raw": bas if bas == haut else None,
            "raw_bounds": [bas,haut], "normalized": s0 if s0 == s1 else None,
            "normalized_bounds": [s0,s1], "transitions": transitions,
            "captures": captures, "trous": trous, "terminal_incertain": terminal}


def score_jeu13(jeu, cave, limite):
    scoring = jeu.spec.scoring
    if cave is not None:
        return cave.rapport(scoring, limite)
    valeur = jeu.best_value
    if valeur is None or jeu.get_score() is None:
        return {"source":"lecteur_bundle_public", "raw":None, "normalized":None}
    resultat = enveloppe13(scoring, valeur, valeur, "lecteur_bundle_public")
    etage = ((jeu.reading or {}).get("details") or {}).get("floor_max")
    if type(etage) in (int,float) and math.isfinite(etage):
        resultat["floor_max"] = etage
    return resultat
