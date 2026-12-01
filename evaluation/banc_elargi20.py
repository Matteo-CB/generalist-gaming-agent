"""Phase 20 extended benchmark: long uncapped episodes on the 4 public games and 7 new offline games.

The new games are small canvas pages (evaluation/jeux_banc20) played through the real SDK: the same Chromium
page driver, the same 20 fps clock and 200 ms decision grid, the same seeded Math.random and the same trusted
reader contract (gga/state.py). They are registered at run time, without touching the competition files: the
registry gains their specs, the asset server serves their files from memory, and each page sets its own reader.
Like the hidden games, they are unpublished: the agent sees only their description and controls.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import closing
from pathlib import Path
from statistics import fmean, median

from evaluation.phase13_gpu import INSTRUMENTATION13, REPO, percentiles13
from evaluation.phase14_banc import INSTRUMENTATION14, TraceEpisode14
from evaluation.score_public_phase13 import JEUX_SCORE13, ScoreCave13, hud_cave13, installer_lecteurs13, score_jeu13
from outils.tracer_html import tracer_html
from gga.agent_worker import AgentWorker
from gga.game import Game
from gga.spec import GameSpec


# In a notebook cell there is no __file__: the cell writes the game files under /kaggle/working first.
RACINE20 = (Path(__file__).resolve().parent if "__file__" in globals() else Path("/kaggle/working"))/"jeux_banc20"
PREFIXE20 = "Banc20"
JEUX20 = {
    "esquive20": {
        "title": "Meteor Drift", "genre": "Action", "famille": "arcade_esquive",
        "description": "Pilot a small craft through an endless meteor shower and collect the green energy cells "
                       "that appear for a few seconds. Score is the points from collected cells; maximize it.",
        "controls": "Press Enter to launch. Use the arrow keys or WASD to fly in any direction. A meteor hit costs "
                    "a shield; with no shields left the run ends and Enter launches a new craft.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 400}},
    "donjon20": {
        "title": "Crypt Keys", "genre": "Adventure", "famille": "grille_donjon",
        "description": "Explore a turn-based crypt: pick up the key, open the matching door and take the stairs "
                       "down; gems along the way add to the score. Score is 10 per level descended plus 1 per gem; "
                       "maximize it.",
        "controls": "Press any key to enter. Each arrow key press moves one tile; walls block. Walking onto the key "
                    "picks it up and walking into the door while carrying it opens the door. Monsters move after "
                    "you; touching one costs health, and with no health left press Space to start again.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 100}},
    "caisses20": {
        "title": "Crate Garden", "genre": "Puzzle", "famille": "puzzle_sokoban",
        "description": "Push every crate onto a marked plot to tidy the garden, then move on to the next garden. "
                       "Score is 50 per tidy garden plus 10 per crate currently on a plot; maximize it.",
        "controls": "Click BEGIN. The arrow keys move one tile; walking into a crate pushes it if the tile behind "
                    "it is free. Crates cannot be pulled. Press R to restart the current garden.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 600}},
    "colonie20": {
        "title": "Hollow Outpost", "genre": "Strategy", "famille": "gestion_souris",
        "description": "Mine gold from crystal deposits and defend your core from creatures that walk in from the "
                       "right. Score is the total gold mined; maximize it.",
        "controls": "Click to begin. Point at a tile and press 1 to build a drill (only on a crystal, 20 gold) or "
                    "2 to build a turret (40 gold), or click DRILL or TURRET at the bottom and then click a tile. "
                    "Drills mine gold over time; turrets shoot nearby creatures. If the core is overrun, click to "
                    "rebuild.",
        "scoring": {"metric": "gold", "direction": "maximize", "reference": 2500}},
    "menus20": {
        "title": "Star Catcher Deluxe", "genre": "Arcade", "famille": "menus_multi_ecrans",
        "description": "A small arcade game behind several menus: catch falling stars in a basket and avoid bombs. "
                       "Score is the stars caught in the current run (hard mode counts double); maximize it.",
        "controls": "Use the mouse to pick menu buttons. During play the left and right arrow keys move the "
                    "basket. Three bombs end the run.",
        "scoring": {"metric": "stars", "direction": "maximize", "reference": 150}},
    "tir20": {
        "title": "Range Runner", "genre": "Action", "famille": "tir_visee",
        "description": "A top-down shooting range full of moving drones that shoot back. Score is 10 per drone "
                       "destroyed; maximize it.",
        "controls": "Press Space to start. WASD or the arrow keys move, the mouse aims and the left mouse button "
                    "fires (hold it to keep firing). Crates block shots. Three hits end the run; press Space to "
                    "run again.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 500}},
    "inverse20": {
        "title": "Odd Compass", "genre": "Arcade", "famille": "controles_caches",
        "description": "Guide a glowing orb onto the green pad, again and again, while red spikes patrol the "
                       "field. Score is 10 per pad reached; maximize it.",
        "controls": "Press X to start. The arrow keys steer the orb; X gives a short dash. Touching a spike costs "
                    "a life; after three, press X to try again.",
        "scoring": {"metric": "points", "direction": "maximize", "reference": 300}},
}
JEUX_PUBLICS20 = tuple(sorted(JEUX_SCORE13))
JEUX_INEDITS20 = tuple(JEUX20)
GRAINES_ENDURANCE20 = (27449, 50321, 73019, 90863)
GRAINES_INEDITS20 = (40507, 82211)
# the wide part: the two seeds above first, so its first half compares with every earlier run
GRAINES_LARGES20 = (*GRAINES_INEDITS20, 15401, 63719)
DUREE_ENDURANCE20 = 300
DUREE_INEDITS20 = 180
_RACINE = [RACINE20]


class SpecBanc20(GameSpec):
    """A new game's spec: its page is served from memory, its files live in the benchmark folder."""
    __slots__ = ()

    @property
    def entry_path(self):
        return _RACINE[0]/self.entry.removeprefix(PREFIXE20+"/")


def specs20():
    return {jeu: SpecBanc20(id=jeu, title=d["title"], genre=d["genre"], description=d["description"],
                            entry=f"{PREFIXE20}/{jeu}/index.html", viewport=(1600, 1000), controls=d["controls"],
                            minutes=10, scoring=dict(d["scoring"]), split="private", published=False)
            for jeu, d in JEUX20.items()}


def fichiers20(racine=None):
    racine = Path(racine or _RACINE[0])
    return {f"{PREFIXE20}/{p.relative_to(racine).as_posix()}": p.read_bytes()
            for p in sorted(racine.rglob("*")) if p.is_file() and p.suffix in (".html", ".js")}


def installer20(racine=RACINE20):
    """Register the new games in the SDK for this process (idempotent); the public readers are installed too."""
    from gga import browser, game as module_jeu, readers
    from gga.state import Reader

    _RACINE[0] = Path(racine)
    installer_lecteurs13(REPO, lire_etages=True)
    fichiers = fichiers20(racine)
    if not hasattr(module_jeu, "_charger_origine20"):
        module_jeu._charger_origine20 = module_jeu.load_games
        browser._servir_origine20 = browser._serve_assets
    origine, servir = module_jeu._charger_origine20, browser._servir_origine20

    def charger(*args, **kwargs):
        jeux = origine(*args, **kwargs)
        jeux.update(specs20())
        return jeux

    def servir20(patched, token):
        return servir({**fichiers, **patched}, token)

    module_jeu.load_games = charger
    browser._serve_assets = servir20
    for jeu in JEUX20:
        readers.READERS[jeu] = Reader(jeu, ())
    return fichiers


def score_ep20(game_id, seed, agent_path, logs, *, secondes, observateur=None):
    """One episode through the SDK, as the frozen score_ep13, plus the reader's details, the time per reader
    state, the harness-side SDK age of every reply and the uncapped raw score."""
    os.environ["GGA_SEED"] = str(seed)
    cave = ScoreCave13() if game_id == "cavebots" else None
    observations = refus = actives = 0
    ages, phases, snapshot = [], {}, {}
    dernier_ptr = None
    last = 0.
    d0 = time.perf_counter()
    with closing(AgentWorker(str(agent_path), log_path=str(logs))) as agent:
        jeu = Game(game_id)
        try:
            jeu.initialize({"minutes": secondes/60, "wall_s": secondes+85})
            outils = jeu.tools()
            while not jeu.is_terminal():
                o = jeu.get_observation()
                if jeu.is_terminal() or o.info.get("remaining_s") == 0:
                    break
                last = o.elapsed_s
                held = o.held or {}
                ptr = held.get("pointer")
                actives += bool(held.get("keys") or held.get("buttons") or ptr is not None and dernier_ptr not in (None, ptr))
                dernier_ptr = ptr
                observations += 1
                a = agent.step(o, outils)
                phases[a.meta.get("phase", "autre")] = phases.get(a.meta.get("phase", "autre"), 0)+1
                snapshot = a.meta.get("banc_phase13", snapshot)
                if cave and o.image:
                    cave.observer(o.elapsed_s, hud_cave13(o.image))
                recette = jeu.handle_tool(a.tool, a.params)
                refus += recette.get("ok") is False or recette.get("accepted") is False
                if a.tool != "skip" and isinstance(recette.get("frame"), int) and isinstance(getattr(o, "frame", None), int):
                    ages.append(50*(recette["frame"]-o.frame))
                if observateur is not None:
                    observateur(o, a, recette, score_jeu13(jeu, cave, last) if cave else jeu.best_value, snapshot)
        finally:
            jeu.stop()
        score = score_jeu13(jeu, cave, secondes)
        rendu = jeu.render_stats or {}
        lecture = jeu.reading if isinstance(getattr(jeu, "reading", None), dict) else {}
    return {"jeu": game_id, "graine": seed, "budget_s": secondes, "dernier_t_s": last,
            "duree_murale_s": time.perf_counter()-d0, "observations": observations,
            "taux_actif": actives/max(1, observations), "refus_sdk": refus, "phases": phases, "stats": snapshot,
            "score_local": score, "ages_sdk_ms": percentiles13(ages), "reponses_jouees": len(ages),
            "details": lecture.get("details") if isinstance(lecture.get("details"), dict) else {},
            "rendu": {k: rendu.get(k) for k in ("state_s", "speed", "best_by_minute", "game_s", "wall_capped_s",
                                                 "observer_failures", "reader_lost", "hangs")}}


def plan20(volet):
    """The (game, seed, seconds) grid of one part of the benchmark."""
    if volet == "endurance":
        return [(j, g, DUREE_ENDURANCE20) for g in GRAINES_ENDURANCE20 for j in JEUX_PUBLICS20]
    if volet == "inedits":
        return [(j, g, DUREE_INEDITS20) for g in GRAINES_INEDITS20 for j in JEUX_INEDITS20]
    if volet == "inedits_large":
        return [(j, g, DUREE_INEDITS20) for g in GRAINES_LARGES20 for j in JEUX_INEDITS20]
    if volet == "fumee":                    # one minute per new game: does an arm run cleanly on the real engine
        return [(j, GRAINES_INEDITS20[0], 60) for j in JEUX_INEDITS20]
    raise ValueError(volet)


def banc20(codes, sortie, plan, *, bras, prefixe="phase20-banc", instrumentation="", traces=True, racine=RACINE20):
    """Every arm on every (game, seed, seconds) of the plan, arms rotated, report rewritten after each episode."""
    installer20(racine)
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    sources = sortie/(prefixe+"-agents")
    sources.mkdir(exist_ok=True)
    if set(codes) != set(bras):
        raise ValueError("Les bras doivent correspondre aux sources.")
    for b in bras:
        (sources/f"{b}.py").write_text(codes[b]+INSTRUMENTATION13+INSTRUMENTATION14+instrumentation, encoding="utf8")
    r = {"plan": [list(p) for p in plan], "bras": list(bras), "episodes": []}
    fichier = sortie/(prefixe+".json")
    for i, (jeu, graine, secondes) in enumerate(plan):
        rotation = i % len(bras)
        for b in bras[rotation:]+bras[:rotation]:
            stem = f"{prefixe}-{b}-{jeu}-{graine}"
            print(f"Banc20 {jeu} / {b} / {graine} / {secondes} s", flush=True)
            trace = sortie/(stem+".jsonl")
            try:
                if traces:
                    with trace.open("w", encoding="utf8") as f:
                        episode = score_ep20(jeu, graine, sources/f"{b}.py", sortie/(stem+".log"), secondes=secondes,
                                             observateur=TraceEpisode14(f))
                    with trace.open(encoding="utf8") as f:
                        tracer_html((json.loads(l) for l in f), sortie/(stem+".html"), titre=stem)
                else:
                    episode = score_ep20(jeu, graine, sources/f"{b}.py", sortie/(stem+".log"), secondes=secondes)
            except Exception as e:
                episode = {"jeu": jeu, "graine": graine, "budget_s": secondes, "erreur": f"{type(e).__name__}: {e}"[:500]}
            episode["bras"] = b
            episode["latences"] = {k: percentiles13(v) for k, v in episode.get("stats", {}).items() if k.endswith("_ms")}
            r["episodes"].append(episode)
            print(json.dumps({k: v for k, v in episode.items() if k not in ("stats", "rendu")}, ensure_ascii=False),
                  flush=True)
            fichier.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf8")
    r["comparaison"] = comparer20(r["episodes"], plan, bras)
    fichier.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf8")
    return r


def normalise20(episode):
    """Lower normalized bound; an episode the reader never scored (never left the menus) counts 0, as in GGA."""
    bornes = (episode.get("score_local") or {}).get("normalized_bounds")
    return float(bornes[0]) if bornes else 0.


def brut20(episode):
    bornes = (episode.get("score_local") or {}).get("raw_bounds")
    return float(bornes[0]) if bornes and bornes[0] is not None else 0.


def bloque20(episode):
    """Share of game time on menu or game-over screens: the reader's own states for the new games, the agent's
    semantic states for the public games (their readers report playing throughout)."""
    if episode.get("jeu") in JEUX20:
        etats = (episode.get("rendu") or {}).get("state_s") or {}
        total = sum(etats.values())
        return (etats.get("menu", 0)+etats.get("terminal", 0))/total if total else None
    etats = episode.get("stats", {}).get("etats_banc19") or {}
    total = sum(etats.values())
    return (etats.get("MENU", 0)+etats.get("GAME_OVER", 0))/total if total else None


def vies20(episode):
    """Runs played and the first run against the best one: the progression across lives."""
    d = episode.get("details") or {}
    runs = list(d.get("runs") or ())
    if not runs and "deaths" not in d:
        p19 = episode.get("stats", {}).get("phase19") or {}
        vies = p19.get("vies_acteur") or []
        return {"morts": len(vies) or None, "premiere": None, "meilleure": None}
    courant = (episode.get("score_local") or {}).get("raw_bounds") or [None]
    return {"morts": d.get("deaths"), "premiere": runs[0] if runs else courant[0],
            "meilleure": max([*runs, *(x for x in courant[:1] if x is not None)], default=None)}


def comparer20(episodes, plan, bras, reference=None):
    """Per game and per family, each arm's mean lower normalized bound and uncapped raw score, paired against
    the reference arm (the first one) seed by seed."""
    reference = reference or bras[0]
    par = {(e["bras"], e["jeu"], e["graine"]): e for e in episodes}
    attendu = {(b, j, g) for b in bras for j, g, _ in plan}
    complet = attendu <= par.keys() and not any(
        par[k].get("erreur") or par[k].get("dernier_t_s", 0) < par[k].get("budget_s", 0)-2 for k in attendu)
    jeux = sorted({j for j, _, _ in plan})
    graines = {j: sorted({g for jj, g, _ in plan if jj == j}) for j in jeux}
    par_jeu = {}
    for j in jeux:
        ligne = {}
        for b in bras:
            presents = [par[b, j, g] for g in graines[j] if (b, j, g) in par]
            ligne[b] = {"normalise": fmean(map(normalise20, presents)) if presents else None,
                        "brut": fmean(map(brut20, presents)) if presents else None,
                        "par_graine": {g: [normalise20(par[b, j, g]), brut20(par[b, j, g])]
                                       for g in graines[j] if (b, j, g) in par},
                        "bloque": [bloque20(e) for e in presents], "vies": [vies20(e) for e in presents]}
        par_jeu[j] = ligne
    familles = {"publics": [j for j in jeux if j in JEUX_SCORE13], "inedits": [j for j in jeux if j in JEUX20]}
    resume = {}
    for nom, membres in familles.items():
        if not membres:
            continue
        moyennes = {b: fmean(par_jeu[j][b]["normalise"] or 0. for j in membres) for b in bras}
        resume[nom] = {"moyennes": moyennes,
                       "ecarts_vs_reference": {b: moyennes[b]-moyennes[reference] for b in bras if b != reference},
                       "jeux_battus": {b: [j for j in membres if (par_jeu[j][b]["normalise"] or 0.)
                                           > (par_jeu[j][reference]["normalise"] or 0.)] for b in bras if b != reference},
                       "jeux_battus_bruts": {b: [j for j in membres if (par_jeu[j][b]["brut"] or 0.)
                                                 > (par_jeu[j][reference]["brut"] or 0.)] for b in bras if b != reference}}
    return {"complet": complet, "reference": reference, "par_jeu": par_jeu, "familles": resume}


def mesures20(episodes):
    """Pooled technical measures of one arm: refusals, strict replies, SDK age, blocked time, lives."""
    stats = [e.get("stats", {}) for e in episodes]
    compteurs = [s.get("compteurs", {}) for s in stats]

    def somme(nom):
        return sum(c.get(nom, 0) for c in compteurs)

    ages = [e["ages_sdk_ms"]["p50"] for e in episodes if (e.get("ages_sdk_ms") or {}).get("p50") is not None]
    bloques = [x for x in map(bloque20, episodes) if x is not None]
    p19 = [s.get("phase19") or {} for s in stats]
    pilote = sum(c.get("pilote_decisions19", 0) for c in compteurs)
    jouees = sum(e.get("reponses_jouees", 0) for e in episodes)
    return {"episodes": len(episodes), "erreurs": sum(bool(e.get("erreur")) for e in episodes),
            "refus": somme("refus")+sum(e.get("refus_sdk", 0) for e in episodes),
            "reponses": somme("reponses"), "macros_strictes": somme("macros_strictes"),
            "fraction_strictes": somme("macros_strictes")/max(1, somme("reponses")),
            "age_sdk_p50_ms_median": median(ages) if ages else None,
            "age_sdk_p95_ms_max": max((e["ages_sdk_ms"]["p95"] for e in episodes
                                       if (e.get("ages_sdk_ms") or {}).get("p95") is not None), default=None),
            "bloque_moyen": fmean(bloques) if bloques else None,
            "decisions_controleur": pilote, "part_controleur": pilote/jouees if jouees else None,
            "controleurs_valides": sum(c.get("pilotes_valides19", 0) for c in compteurs),
            "syntheses": sum(c.get("syntheses19", 0) for c in compteurs),
            "vitesse_min": min(((e.get("rendu") or {}).get("speed") or 1.) for e in episodes) if episodes else None,
            "phase19_presente": any(p19)}
