"""Phase 22 extended benchmark: the 7 Phase 20 offline games plus 3 harder ones, 4 seeds, paired statistics.

The three new games (evaluation/jeux_banc22) follow the Phase 20 conventions and reuse its shared core and its
browser glue by reference: their pages load ../../jeux_banc20/noyau20.js and moteur20.js, so the asset server
mirrors the two sibling folders under one prefix and the pages also open straight from the disk. Nothing of
Phase 20 is redefined here: the episode loop, the traces and the per-game report are those of banc_elargi20.
This module adds the registration of the new games, the wide plan over the 10 games, the two separate means
(M_core: every game but the management one; M_gestion: the management game alone) and the paired comparison of
two arms on the same games and seeds.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean, stdev

from evaluation.banc_elargi20 import (DUREE_INEDITS20, GRAINES_INEDITS20, JEUX_INEDITS20, RACINE20, banc20, bloque20,
                                      brut20, installer20, mesures20, normalise20, plan20)
from gga.spec import GameSpec


# In a notebook cell RACINE20 is /kaggle/working/jeux_banc20: the new games are written beside it.
RACINE22 = RACINE20.parent/"jeux_banc22"
PREFIXE22 = "Banc22"
DOSSIER22, DOSSIER20 = "jeux_banc22", "jeux_banc20"   # served names: the relative links of the pages rely on them
NOYAU22 = ("noyau20.js", "moteur20.js")               # Phase 20 files the new pages load
JEUX22 = {
    "plateforme22": {
        "title": "Ledge Leaper", "genre": "Platformer", "famille": "plateforme_gravite",
        "description": "Run and jump through side-scrolling levels: clear the pits, climb the steps, get past the "
                       "red patrollers and touch the flag to enter the next level. Score is 1 per tile of new "
                       "ground covered plus 50 per flag reached; maximize it.",
        "controls": "Press Enter to start. Hold the right or left arrow key (or D or A) to run and press Space (or "
                    "the up arrow) to jump; a jump clears at most three tiles. Falling into a pit or touching a "
                    "patroller from the side costs a life and sends you back to the last safe ledge; landing on "
                    "a patroller removes it. With no lives left, press Enter to start over.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 800}},
    "salles22": {
        "title": "Gateworks", "genre": "Adventure", "famille": "exploration_salles",
        "description": "Explore a maze of rooms shown one at a time. Coloured floor switches each open the barred "
                       "gate of the same colour in another room; behind the last gate an exit leads to a new "
                       "maze. Score is 10 per new room entered, 30 per switch pressed and 100 per exit reached; "
                       "maximize it.",
        "controls": "Press Space to enter. Hold the arrow keys or WASD to walk; leave a room through an opening "
                    "in its wall and walk over a switch to press it. Red spikes and moving sparks cost a life; "
                    "with no lives left, press Space to start again.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 1200}},
    "atelier22": {
        "title": "Tinker Field", "genre": "Crafting", "famille": "collecte_fabrication",
        "description": "Gather wood, ore and crystal in a field where creatures roam, carry them back to the "
                       "workshop floor and craft items at the bench. Score is the value of the items crafted in "
                       "the current run (plank 5, gear 15, lens 40); maximize it.",
        "controls": "Click START. Use the arrow keys or WASD to walk; walking over a resource picks it up (the "
                    "backpack holds 3 of each). To craft, stand on the workshop floor at the bottom, point the "
                    "mouse at a free bench slot and press 1 (plank: 2 wood), 2 (gear: 1 wood, 2 ore) or 3 (lens: "
                    "1 wood, 1 ore, 2 crystal); the item scores when the slot finishes. A creature's touch costs "
                    "a life and empties the backpack; with no lives left, click RETRY.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 650}},
}
JEUX_NOUVEAUX22 = tuple(JEUX22)
JEUX_INEDITS22 = (*JEUX_INEDITS20, *JEUX_NOUVEAUX22)
JEU_GESTION22 = "colonie20"
JEUX_CORE22 = tuple(j for j in JEUX_INEDITS22 if j != JEU_GESTION22)
# the two historical seeds first, so that the first half of the wide part compares with every earlier run
GRAINES_LARGES22 = (*GRAINES_INEDITS20, 15401, 63719)
DUREE_INEDITS22 = DUREE_INEDITS20
_RACINE22 = [RACINE22]


class SpecBanc22(GameSpec):
    """A Phase 22 game's spec: its page is served from memory, its files live in the Phase 22 folder."""
    __slots__ = ()

    @property
    def entry_path(self):
        return _RACINE22[0]/self.entry.removeprefix(f"{PREFIXE22}/{DOSSIER22}/")


def specs22():
    """Specs of the three new games only: installer22 adds them to the registry beside the Phase 20 ones."""
    return {jeu: SpecBanc22(id=jeu, title=d["title"], genre=d["genre"], description=d["description"],
                            entry=f"{PREFIXE22}/{DOSSIER22}/{jeu}/index.html", viewport=(1600, 1000),
                            controls=d["controls"], minutes=10, scoring=dict(d["scoring"]), split="private",
                            published=False)
            for jeu, d in JEUX22.items()}


def fichiers22(racine=None, racine20=RACINE20):
    """Served files of the new games: their folder and, beside it, the two Phase 20 files their pages load."""
    racine = Path(racine or _RACINE22[0])
    fichiers = {f"{PREFIXE22}/{DOSSIER22}/{p.relative_to(racine).as_posix()}": p.read_bytes()
                for p in sorted(racine.rglob("*")) if p.is_file() and p.suffix in (".html", ".js")}
    fichiers.update({f"{PREFIXE22}/{DOSSIER20}/{nom}": (Path(racine20)/nom).read_bytes() for nom in NOYAU22})
    return fichiers


def installer22(racine=RACINE22, racine20=RACINE20):
    """Register the 10 offline games in the SDK for this process (idempotent).

    installer20 rebuilds its two wrappers from the functions it saved on its first call, and banc20 calls it
    again at every run. The Phase 22 additions are therefore slipped under those saved functions: whoever calls
    installer20 afterwards keeps the new games.
    """
    from gga import browser, game as module_jeu, readers
    from gga.state import Reader

    _RACINE22[0] = Path(racine)
    fichiers = fichiers22(racine, racine20)
    if not hasattr(module_jeu, "_charger_origine22"):
        module_jeu._charger_origine22 = getattr(module_jeu, "_charger_origine20", module_jeu.load_games)
        browser._servir_origine22 = getattr(browser, "_servir_origine20", browser._serve_assets)
    origine, servir = module_jeu._charger_origine22, browser._servir_origine22

    def charger(*args, **kwargs):
        jeux = origine(*args, **kwargs)
        jeux.update(specs22())
        return jeux

    def servir22(patched, token):
        return servir({**fichiers, **patched}, token)

    module_jeu._charger_origine20 = charger
    browser._servir_origine20 = servir22
    fichiers20 = installer20(racine20)
    for jeu in JEUX22:
        readers.READERS[jeu] = Reader(jeu, ())
    return {**fichiers20, **fichiers}


def plan22(volet):
    """The (game, seed, seconds) grid of one part of the benchmark over the 10 offline games."""
    if volet == "inedits":
        return [(j, g, DUREE_INEDITS22) for g in GRAINES_INEDITS20 for j in JEUX_INEDITS22]
    if volet == "inedits_large":
        return [(j, g, DUREE_INEDITS22) for g in GRAINES_LARGES22 for j in JEUX_INEDITS22]
    if volet == "fumee":                    # one minute per offline game: does an arm run cleanly on the real engine
        return [(j, GRAINES_INEDITS20[0], 60) for j in JEUX_INEDITS22]
    return plan20(volet)                    # the public games' parts are unchanged


def banc22(codes, sortie, plan, *, bras, prefixe="phase22-banc", instrumentation="", traces=True, racine=RACINE22,
           racine20=RACINE20):
    """banc20 on the 10 games, plus the Phase 22 aggregates and paired comparisons in the same report."""
    installer22(racine, racine20)
    r = banc20(codes, sortie, plan, bras=bras, prefixe=prefixe, instrumentation=instrumentation, traces=traces,
               racine=racine20)
    r["bilan22"] = bilan22(r["episodes"], plan, bras)
    (Path(sortie)/(prefixe+".json")).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf8")
    return r


def bloque22(episode):
    """bloque20, the new games read like the Phase 20 ones: from their own reader states."""
    if episode.get("jeu") in JEUX22:
        return bloque20({**episode, "jeu": JEUX_INEDITS20[0]})
    return bloque20(episode)


def mesures22(episodes):
    """mesures20, the blocked time counted with bloque22."""
    bloques = [x for x in map(bloque22, episodes) if x is not None]
    return {**mesures20(episodes), "bloque_moyen": fmean(bloques) if bloques else None}


def _attendus22(plan, episodes):
    """The (game, seed) keys an arm must hold, in plan order; without a plan, the ones it holds."""
    if plan is None:
        return sorted({(e["jeu"], e["graine"]) for e in episodes})
    return list(dict.fromkeys((j, g) for j, g, _ in plan))


def _propre22(episode):
    return not episode.get("erreur") and episode.get("dernier_t_s", 0) >= episode.get("budget_s", 0)-2


def agregats22(episodes, plan=None):
    """One arm: per game the mean lower normalized bound over the seeds and its standard deviation between
    seeds (sample, None under two seeds), then M_core (mean of the per-game means, every game but the management
    one) and M_gestion (the management game alone). An unscored episode counts 0, as in GGA; a missing one is
    left out and makes the result incomplete."""
    par = {(e["jeu"], e["graine"]): e for e in episodes}
    attendus = _attendus22(plan, episodes)
    par_jeu = {}
    for jeu in dict.fromkeys(j for j, _ in attendus):
        presents = {g: par[j, g] for j, g in attendus if j == jeu and (j, g) in par}
        if not presents:
            continue
        valeurs = [normalise20(e) for e in presents.values()]
        par_jeu[jeu] = {"moyenne": fmean(valeurs), "ecart_type": stdev(valeurs) if len(valeurs) > 1 else None,
                        "brut": fmean(map(brut20, presents.values())), "graines": len(valeurs),
                        "par_graine": {g: normalise20(e) for g, e in presents.items()}}
    core = [d["moyenne"] for j, d in par_jeu.items() if j != JEU_GESTION22]
    return {"M_core": fmean(core) if core else None,
            "M_gestion": par_jeu[JEU_GESTION22]["moyenne"] if JEU_GESTION22 in par_jeu else None,
            "jeux_core": len(core), "par_jeu": par_jeu,
            "complet": bool(attendus) and all(k in par and _propre22(par[k]) for k in attendus)}


def _beta_incomplete22(a, b, x):
    """Regularized incomplete beta function I_x(a, b), by its continued fraction (modified Lentz)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a+1)/(a+b+2):
        return 1-_beta_incomplete22(b, a, 1-x)
    devant = math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log1p(-x))/a
    infime = 1e-300
    c, d = 1., 1/(1-(a+b)*x/(a+1))          # positive: x is on the converging side
    h = d
    for m in range(1, 400):
        for terme in (m*(b-m)*x/((a+2*m-1)*(a+2*m)), -(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1))):
            d = 1+terme*d
            d = 1/(d if abs(d) > infime else infime)
            c = 1+terme/c
            c = c if abs(c) > infime else infime
            h *= d*c
        if abs(d*c-1) < 1e-15:
            break
    return devant*h


def quantile_t22(p, ddl):
    """Quantile of Student's t distribution (p >= 0.5), by bisection on its distribution function."""
    if not 0.5 <= p < 1 or ddl < 1:
        raise ValueError("quantile_t22: 0.5 <= p < 1 et ddl >= 1")

    def repartition(t):
        return 1-_beta_incomplete22(ddl/2, .5, ddl/(ddl+t*t))/2

    bas, haut = 0., 1.
    while repartition(haut) < p:
        haut *= 2
    for _ in range(200):
        milieu = (bas+haut)/2
        bas, haut = (milieu, haut) if repartition(milieu) < p else (bas, milieu)
    return (bas+haut)/2


def _ecarts22(a, b, jeux):
    """Paired differences b - a of the lower normalized bounds, per game, over the seeds both arms played."""
    ecarts = {}
    for (jeu, graine), e in b.items():
        if jeu in jeux and (jeu, graine) in a:
            ecarts.setdefault(jeu, {})[graine] = normalise20(e)-normalise20(a[jeu, graine])
    return ecarts


def comparer22(episodes, reference, candidat, plan=None):
    """Paired comparison of two arms on the same games and seeds.

    difference is M_core(candidat) - M_core(reference) on the pairs both arms played (mean over the games of the
    mean paired difference). ic95 is the 95 % paired-t interval of the mean difference over the game x seed
    pairs; with the same number of pairs in every game (a complete plan) it is centred on difference, otherwise
    on moyenne_paires. gagnees / perdues / egales count the pairs where the candidate is above / below / level.
    The management game is compared apart, without interval (one game, a few seeds)."""
    bras = {nom: [e for e in episodes if e.get("bras") == nom] for nom in (reference, candidat)}
    cles = {nom: {(e["jeu"], e["graine"]): e for e in eps} for nom, eps in bras.items()}
    attendus = _attendus22(plan, episodes)
    jeux = list(dict.fromkeys(j for j, _ in attendus))
    core = _ecarts22(cles[reference], cles[candidat], [j for j in jeux if j != JEU_GESTION22])
    gestion = _ecarts22(cles[reference], cles[candidat], [JEU_GESTION22]).get(JEU_GESTION22, {})
    paires = [d for jeu in core.values() for d in jeu.values()]
    n = len(paires)
    moyenne = fmean(paires) if paires else None
    ic = None
    if n > 1:
        demi = quantile_t22(.975, n-1)*stdev(paires)/math.sqrt(n)
        ic = [moyenne-demi, moyenne+demi]
    agregats = {nom: agregats22(eps, plan) for nom, eps in bras.items()}
    return {"reference": reference, "candidat": candidat,
            "M_core": {nom: a["M_core"] for nom, a in agregats.items()},
            "M_gestion": {nom: a["M_gestion"] for nom, a in agregats.items()},
            "difference": fmean(fmean(jeu.values()) for jeu in core.values()) if core else None,
            "moyenne_paires": moyenne, "ic95": ic, "significatif": bool(ic) and (ic[0] > 0 or ic[1] < 0),
            "paires": n, "gagnees": sum(d > 1e-12 for d in paires), "perdues": sum(d < -1e-12 for d in paires),
            "egales": sum(abs(d) <= 1e-12 for d in paires),
            "equilibre": len({len(jeu) for jeu in core.values()}) <= 1,
            "par_jeu": {jeu: fmean(d.values()) for jeu, d in core.items()},
            "difference_gestion": fmean(gestion.values()) if gestion else None, "paires_gestion": len(gestion),
            "complet": all(a["complet"] for a in agregats.values())}


def bilan22(episodes, plan, bras, reference=None):
    """Every arm's aggregates and the paired comparison of each arm against the reference (the first one)."""
    reference = reference or bras[0]
    return {"reference": reference,
            "agregats": {b: agregats22([e for e in episodes if e.get("bras") == b], plan) for b in bras},
            "apparie": {b: comparer22(episodes, reference, b, plan) for b in bras if b != reference}}
