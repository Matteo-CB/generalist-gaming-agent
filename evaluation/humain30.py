"""Phase 30, step 1: the human reference of the development bench.

On Kaggle a game is worth the agent's best raw value against what a person reached in ten minutes, floored at
what doing nothing reaches. The bench of Phases 27 to 29 took as reference the best of random input in three
minutes: its scores (0.5 to 1.0 a game) said nothing of the leaderboard's (about 0.09 a hidden game), and the
gain Phase 29 measured on it was worth nothing there. Here a person plays each game of the bench once, for ten
minutes, and that value becomes the game's reference.

The page is the one the agents play: the test set's files and score reader as evaluation.openjam27 prepares them
(nothing of them is stored in this repository), served over HTTP on the loopback interface, with the seeded
Math.random and the best-value clock of the bench job (CLOCK_JS of evaluation.bench_hf_rtx6000) and a view of
1600 x 1000. The player is told what an agent is told, the game's description and its controls, and nothing
else; the time left is written in the window's title, never on the page. One browser a game, on an empty
profile: nothing a game stores reaches the next one. The page stays the game's: a link that leads elsewhere does
nothing, a window the game opens is closed, and nothing is fetched from outside this computer.

A game is played once and cold: its first ten minutes are the reference, as an agent's episode is its first
contact with the game. A game the player stopped, or set aside as broken, gives no reference; a game whose page
does not load is set aside without stopping the session.

The games, by rules written on 2026-12-09, before anyone played one: of the test set's fifty-four games, those
whose score reader lived in the bench's harness when Phase 28 calibrated it (idle and random input, 180 s), less
the competition's own public game. Forty are the bench: the twenty of Phase 28 (COEUR30), then twenty more
(SUITE30), kinds mixed so that a player who stops early leaves a balanced bench, the five whose reader gave no
number under one of the random runs last. Nine stay in reserve (RESERVE30): the seven the test set flags as
trivial against its own reference, and two that score by themselves.

    python -m evaluation.humain30 jouer <prepared folder> <output folder> <player> [game ...] [--moitie 1|2]
    python -m evaluation.humain30 essai <prepared folder> [game] [--secondes N]
    python -m evaluation.humain30 bilan <output folder>

Two players may share the bench (`--moitie 1` for one, `--moitie 2` for the other): both play its first six
games, one of each kind, which tells how far two people's references are apart, and each plays one game in two
of the thirty-four others. Without the option a player is given every game.

`essai` plays the competition's public game for a minute and keeps nothing: it is there to check the window, the
sound and the keyboard before a real game.
"""
import argparse
import html
import json
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from evaluation.bench_hf_rtx6000 import CLOCK_JS, H, W
from evaluation.openjam27 import normaliser, servir

VUE30 = (W, H)                   # the agents' view in the bench job: 1600 x 1000
SECONDES30 = 600
GRAINE30 = 40507                 # the first seed of the bench's duels
PORT30 = 19130
CHARGEMENT_MS30 = 60000          # what a page is given to load and show its score reader
JEU_ESSAI30 = "off_line"
COEUR30 = ("far_from_ground_control", "terraform", "super_section", "nine_lives", "super_bunny", "lovely_drive",
           "unicorn_castle_defense", "rainbow_right_there", "glitched_15", "reverse_ground_battle", "bridge_the_gap",
           "theos_escape", "lazer_car", "captain_katamov", "sciara_of_colors", "sopwith_back", "hyperspace",
           "lost_parents", "junojs", "dive_and_pick")
SUITE30 = ("gauntlet_13c", "cat_out", "stay_off_the_line", "backspace_figadore", "shapeblocks", "roads",
           "starship_toggle", "gravity_golf", "domination", "pulse", "rainbow_dash", "protect_the_base", "deserter",
           "ranger_down", "star_crasher", "rogue_reversal", "road_frogger", "master_13k_suns", "falling_down",
           "radius_raid")
BANC30 = (*COEUR30, *SUITE30)
COMMUNS30 = 6                    # games both players of a shared bench play
RESERVE30 = ("tir", "bittrip", "goblin_tower", "blast_13kb", "space_invaders_reimagined", "fat_kids_trampoline",
             "petty_kingdoms", "glitch_blob", "unicorns_trial")
ECARTES30 = {"off_line": "one of the competition's four public games",
             "dodge_that_shit": "its reader gave no state in the bench's harness",
             "refuel_factory": "its reader gave no state in the bench's harness",
             "boing_kat": "its reader gave no state in the bench's harness",
             "backout": "its reader stayed in the loading state"}
LECTEUR30 = "__ggaGroundTruthRead"
# Before any script of the page. A browser shortcut must not end a game (Ctrl+W closes an application window, F5
# reloads it): its default action is cancelled, and the game still receives the key. The frames drawn are
# counted, to tell afterwards at what rate the player saw the game.
GARDE_JS = """
() => {
  addEventListener('keydown', e => {
    const k = (e.key || '').toLowerCase();
    if (((e.ctrlKey || e.metaKey) && k.length === 1 && 'wrtnpsfdhjlogu+-=0'.includes(k))
        || (e.altKey && (k === 'arrowleft' || k === 'arrowright' || k === 'home'))
        || ['f1', 'f3', 'f5', 'f6', 'f7', 'f10', 'f11', 'f12'].includes(k)) e.preventDefault();
  }, true);
  globalThis.__images30 = 0;
  const compter = () => { globalThis.__images30++; requestAnimationFrame(compter); };
  requestAnimationFrame(compter);
}
"""
# One reading of the page. A document loaded in the middle of a game (a game that reloads its page to start
# again) has lost the clock's start: it is given back, so that the deadline stays the game's own.
SONDE_JS = """
({ecoule, titre}) => {
  if (globalThis.ggaBenchStart == null && typeof globalThis.__ggaGroundTruthRead === 'function')
    globalThis.ggaBenchStart = performance.now() - ecoule;
  if (document.title !== titre) document.title = titre;
  const s = globalThis.ggaBenchScore;
  return s ? {brut: s.raw, etats: Object.keys(s.states), origine: performance.timeOrigin,
              images: globalThis.__images30 ?? null} : null;
}
"""
MESURE_JS = ("() => [innerWidth, innerHeight, outerWidth, outerHeight, screen.availWidth, screen.availHeight, "
             "screen.availLeft || 0, screen.availTop || 0]")
STYLE30 = ("body{margin:0;background:#14161a;color:#e8e8e8;font:22px/1.5 system-ui,Segoe UI,sans-serif}"
           "main{max-width:1100px;margin:60px auto;padding:0 40px}h1{font-size:34px;margin:0 0 8px}"
           ".rang{color:#8a93a0;font-size:20px}.carte{background:#1e2228;border-radius:12px;padding:22px 28px;"
           "margin:22px 0}.carte h2{font-size:18px;letter-spacing:.08em;text-transform:uppercase;color:#8a93a0;"
           "margin:0 0 8px}ul{margin:8px 0 0;padding-left:26px}li{margin:4px 0}button{font:inherit;padding:14px 34px;"
           "border-radius:10px;border:0;margin-right:16px;cursor:pointer}button.oui{background:#3fb950;color:#06210c;"
           "font-weight:600}button.non{background:#30363d;color:#e8e8e8}textarea{width:100%;height:90px;font:inherit;"
           "background:#0f1115;color:#e8e8e8;border:1px solid #30363d;border-radius:8px;padding:10px;"
           "box-sizing:border-box}.score{font-size:64px;font-weight:700;margin:6px 0}label{display:block;margin:12px 0}")


def ordre30(faits=(), jeux=()):
    """The games left to play, in the bench's order. `jeux` asks for some of them (a reserve game is played
    only when asked for); a game already played is never given again."""
    faits = set(faits)
    if jeux:
        inconnus = [j for j in jeux if j not in (*BANC30, *RESERVE30)]
        if inconnus:
            raise ValueError("Not a game of the bench: "+", ".join(inconnus))
        return [j for j in (*BANC30, *RESERVE30) if j in jeux and j not in faits]
    return [j for j in BANC30 if j not in faits]


def moitie30(moitie):
    """The games of one of the two players who share the bench: the first COMMUNS30, then one in two of the rest."""
    if moitie not in (1, 2):
        raise ValueError("A shared bench has two halves: 1 and 2")
    return (*BANC30[:COMMUNS30], *BANC30[COMMUNS30:][moitie-1::2])


def fenetre30(aw, ah, dw, dh, gauche=0, haut=0, vue=VUE30):
    """(scale, bounds) of a window that shows the page at the agents' view on a screen whose work area is
    aw x ah, the window's frame taking dw x dh around the page. The scale is 1 when the page fits; the frame's
    invisible side border (half of dw) may hang past the work area's edges."""
    echelle = min(1., aw/vue[0], (ah+dw/2-dh)/vue[1])
    largeur, hauteur = round(vue[0]*echelle)+dw, round(vue[1]*echelle)+dh
    return echelle, {"left": gauche+(aw-largeur)//2, "top": haut, "width": largeur, "height": hauteur}


def depart30():
    return {"brut": None, "etats": set(), "progres": {}, "origine": None, "documents": 0, "images": {}}


def fusion30(etat, lecture, t):
    """Fold one reading of the page, taken t seconds into the game, into the game's running state: the best value
    over every document the game loaded (a reloaded page counts its own best from nothing again), the reader's
    states, the frames drawn, and the best value so far at each half minute."""
    if lecture:
        if lecture["origine"] != etat["origine"]:
            etat["origine"], etat["documents"] = lecture["origine"], etat["documents"]+1
        brut = lecture.get("brut")
        if isinstance(brut, (int, float)) and not isinstance(brut, bool) and (etat["brut"] is None or brut > etat["brut"]):
            etat["brut"] = brut
        etat["etats"].update(lecture.get("etats") or ())
        if lecture.get("images") is not None:
            etat["images"][lecture["origine"]] = lecture["images"]
    etat["progres"][int(t//30)] = etat["brut"]
    return etat


def titre30(reste):
    reste = max(0, int(reste+.999))
    return f"{reste//60:02d}:{reste%60:02d} restantes"


def page_consigne30(jeu, spec, rang, total, secondes, deja=None):
    """What the player reads before a game: what an agent is given, and the rules of the measure."""
    minutes = (f"{secondes//60} minute{'s' if secondes > 60 else ''}" if secondes % 60 == 0 else f"{secondes} secondes")
    vu = "" if not deja else (f"<p class='rang'>Tu as d&eacute;j&agrave; vu ce jeu {deja:.0f} s dans une partie "
                              "interrompue : la r&eacute;f&eacute;rence le notera.</p>")
    return (f"<!doctype html><meta charset='utf-8'><title>Banc humain - consigne</title><style>{STYLE30}</style><main>"
            f"<p class='rang'>Jeu {rang} sur {total}</p><h1>Lis, puis joue {minutes}</h1>{vu}"
            f"<div class='carte'><h2>Description</h2>{html.escape(spec['description'])}</div>"
            f"<div class='carte'><h2>Commandes</h2>{html.escape(spec['controls'])}</div>"
            "<div class='carte'><h2>R&egrave;gles</h2><ul>"
            f"<li>Une seule partie de {minutes}, sans pause et sans entra&icirc;nement avant : c'est ta "
            "d&eacute;couverte du jeu qui sert de r&eacute;f&eacute;rence.</li>"
            "<li>Le but est le meilleur score atteint pendant ce temps ; si tu perds, relance et continue.</li>"
            "<li>Le chrono part quand le jeu est charg&eacute;. Le temps restant est dans la barre de titre de la "
            "fen&ecirc;tre.</li>"
            "<li>&Agrave; la fin du temps, le jeu se ferme tout seul et le score lu s'affiche.</li></ul></div>"
            "<button class='oui' id='commencer' onclick=\"globalThis.choix30={choix:'commencer'}\">Commencer</button>"
            "<button class='non' id='arreter' onclick=\"globalThis.choix30={choix:'arreter'}\">Arr&ecirc;ter la "
            "session</button></main>")


def page_resultat30(partie, reste):
    """What the player reads after a game: the value read, and how to set the game aside."""
    brut = partie["brut"]
    lu = "aucun score lu" if brut is None else f"{brut:g}"
    suite = (f"Jeu suivant ({reste} restant{'s' if reste > 1 else ''})" if reste else "Terminer")
    return (f"<!doctype html><meta charset='utf-8'><title>Banc humain - r&eacute;sultat</title><style>{STYLE30}</style>"
            "<main><p class='rang'>Temps &eacute;coul&eacute;</p><h1>Meilleur score lu par l'outil</h1>"
            f"<div class='score'>{lu}</div>"
            "<div class='carte'><h2>Un probl&egrave;me ?</h2>Si ce score ne correspond pas &agrave; ce que le jeu "
            "affichait, si le jeu est rest&eacute; bloqu&eacute; ou si les commandes d&eacute;crites &eacute;taient "
            "fausses, dis-le ici."
            "<label><input type='checkbox' id='ecartee'> Ne pas compter cette partie comme r&eacute;f&eacute;rence"
            "</label><textarea id='note' placeholder='Note libre (facultatif)'></textarea></div>"
            "<button class='oui' id='suivant' onclick=\"globalThis.choix30={choix:'suivant',"
            "ecartee:document.getElementById('ecartee').checked,note:document.getElementById('note').value}\">"
            f"{suite}</button>"
            "<button class='non' id='arreter' onclick=\"globalThis.choix30={choix:'arreter',"
            "ecartee:document.getElementById('ecartee').checked,note:document.getElementById('note').value}\">"
            "Arr&ecirc;ter l&agrave;</button></main>")


def ecrire30(chemin, donnees):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    provisoire = chemin.with_suffix(".tmp")
    provisoire.write_text(json.dumps(donnees, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    provisoire.replace(chemin)


def parties30(dossier):
    """Of one player's folder: {game: its complete game}, {game: seconds seen in interrupted games} and the games
    whose page did not load."""
    faites, vues, pannes = {}, {}, set()
    for f in sorted(Path(dossier).glob("*.json")):
        partie = json.loads(f.read_bytes())
        if partie.get("statut") == "complete":
            faites[partie["jeu"]] = partie
        elif partie.get("statut") == "panne":
            pannes.add(partie["jeu"])
        else:
            vues[partie["jeu"]] = vues.get(partie["jeu"], 0.)+float(partie.get("joue_s") or 0.)
    return faites, vues, pannes


def _choix(page, pilote, etape):
    """The button the player clicked on a page of the tool; None when the window was closed instead."""
    from playwright.sync_api import Error

    try:
        if pilote is not None:
            getattr(pilote, etape)(page)
        page.wait_for_function("globalThis.choix30", timeout=0)
        return page.evaluate("globalThis.choix30")
    except Error:
        return None


def ouvrir30(p, profil):
    """An application window (no tab strip, no address bar: the page's title is the window's) on an empty profile,
    sized so that the page is the agents' view; (context, page, scale of the page on the screen). The browser
    speaks English, as the bench job's does, and never offers to translate a page: its bubble would cover the game."""
    (Path(profil)/"Default").mkdir(parents=True, exist_ok=True)
    (Path(profil)/"Default"/"Preferences").write_text(json.dumps({"translate": {"enabled": False}}), encoding="utf-8")
    contexte = p.chromium.launch_persistent_context(
        profil, headless=False, no_viewport=True, chromium_sandbox=True, locale="en-US",
        ignore_default_args=["--enable-automation"],
        args=["--app=data:text/html,<title>Banc humain</title>", "--window-position=0,0", "--lang=en-US",
              f"--window-size={VUE30[0]+16},{VUE30[1]+39}", "--disable-features=Translate,TranslateUI"])
    page = contexte.pages[0] if contexte.pages else contexte.wait_for_event("page")
    cdp = contexte.new_cdp_session(page)
    iw, ih, ow, oh, aw, ah, gauche, haut = page.evaluate(MESURE_JS)
    _, bornes = fenetre30(aw, ah, ow-iw, oh-ih, gauche, haut)
    fenetre = cdp.send("Browser.getWindowForTarget")["windowId"]
    cdp.send("Browser.setWindowBounds", {"windowId": fenetre, "bounds": {"windowState": "normal"}})
    cdp.send("Browser.setWindowBounds", {"windowId": fenetre, "bounds": bornes})
    page.wait_for_timeout(400)
    iw, ih = page.evaluate(MESURE_JS)[:2]
    echelle = 1.
    if (iw, ih) != VUE30:                                    # the screen is too small: the page is drawn smaller
        echelle = min(1., iw/VUE30[0], ih/VUE30[1])
        cdp.send("Emulation.setDeviceMetricsOverride", {"width": VUE30[0], "height": VUE30[1], "deviceScaleFactor": 0,
                                                         "mobile": False, "scale": echelle})
        if tuple(page.evaluate(MESURE_JS)[:2]) != VUE30:
            raise RuntimeError("The page could not be given the agents' view of %d x %d" % VUE30)
    return contexte, page, echelle


def garder30(contexte, page, base):
    """Keep the window on the game: a request to another site is refused (a link the player clicked answers 204,
    which leaves the page where it is), and any window the game opens is closed at once."""
    from playwright.sync_api import Error

    def ailleurs(route):
        try:
            ici = route.request.is_navigation_request() and route.request.frame == page.main_frame
        except Error:                                        # the first request of a window the game is opening
            ici = False
        try:
            route.fulfill(status=204) if ici else route.abort()
        except Error:                                        # the window that asked is already closed
            pass

    contexte.route(re.compile(r"^(?!%s/|data:|blob:|about:)" % re.escape(base)), ailleurs)
    contexte.on("page", lambda autre: autre.close() if autre != page else None)


def jouer30(p, base, jeu, spec, dossier, joueur, *, rang=1, total=1, reste=0, secondes=SECONDES30, deja=None,
            pilote=None):
    """One game: the brief, the game for `secondes`, the result. Writes the game's file as soon as its time is up
    and returns "suivant" or "arreter" (the player's choice, or a closed window)."""
    from playwright.sync_api import Error

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profil:
        contexte, page, echelle = ouvrir30(p, profil)
        try:
            page.set_content(page_consigne30(jeu, spec, rang, total, secondes, deja))
            choix = _choix(page, pilote, "consigne")
            if not choix or choix["choix"] != "commencer":
                return "arreter"
            contexte.add_init_script(f"({CLOCK_JS})({json.dumps({'seed': GRAINE30, 'seconds': secondes})})")
            contexte.add_init_script(f"({GARDE_JS})()")
            garder30(contexte, page, base)
            quand = datetime.now(timezone.utc).isoformat(timespec="seconds")
            etat, t, erreur, charge = depart30(), 0., "", False
            try:
                page.goto(f"{base}/{spec['entry']}", wait_until="load", timeout=CHARGEMENT_MS30)
                page.wait_for_function(f"typeof globalThis.{LECTEUR30} === 'function'", timeout=CHARGEMENT_MS30)
                page.evaluate("globalThis.ggaBenchStart = performance.now()")
                debut, charge = time.monotonic(), True
                while t < secondes:
                    try:
                        fusion30(etat, page.evaluate(SONDE_JS, {"ecoule": t*1000, "titre": titre30(secondes-t)}), t)
                    except Error:
                        if page.is_closed():
                            raise
                        fusion30(etat, None, t)              # the page is loading a document: read at the next turn
                    if pilote is not None:
                        pilote.jeu(page, t)
                    page.wait_for_timeout(200)
                    t = time.monotonic()-debut
                try:
                    fusion30(etat, page.evaluate(SONDE_JS, {"ecoule": secondes*1000, "titre": titre30(0)}), secondes-.001)
                except Error:
                    if page.is_closed():
                        raise
                complete = True
            except Error as e:
                complete, erreur = False, str(e).splitlines()[0][:300]
            partie = {"jeu": jeu, "joueur": joueur, "statut": "complete" if complete else "interrompue",
                      "debut_utc": quand, "secondes": secondes, "joue_s": round(min(t, secondes), 1),
                      "graine": GRAINE30, "brut": etat["brut"], "etats": sorted(etat["etats"]),
                      "progres_30s": {str(k): v for k, v in sorted(etat["progres"].items())},
                      "documents": etat["documents"], "vue": list(VUE30), "echelle": round(echelle, 4),
                      "images_s": round(sum(etat["images"].values())/max(1., min(t, secondes)), 1),
                      "ecartee": False, "note": ""}
            if not complete:
                partie["erreur"] = erreur
                if not charge and not page.is_closed():      # the page never loaded: no clock ran, the session goes on
                    partie["statut"] = "panne"
                    ecrire30(Path(dossier)/f"{jeu}.panne.json", partie)
                    return "suivant"
                n = len(list(Path(dossier).glob(f"{jeu}.interrompue-*.json")))
                ecrire30(Path(dossier)/f"{jeu}.interrompue-{n+1}.json", partie)
                return "arreter"
            ecrire30(Path(dossier)/f"{jeu}.json", partie)
            try:
                page.goto("about:blank")
                page.set_content(page_resultat30(partie, reste))
            except Error:
                return "arreter"
            choix = _choix(page, pilote, "resultat")
            if choix and (choix.get("ecartee") or choix.get("note")):
                partie["ecartee"], partie["note"] = bool(choix.get("ecartee")), str(choix.get("note") or "")[:2000]
                ecrire30(Path(dossier)/f"{jeu}.json", partie)
            return choix["choix"] if choix else "arreter"
        finally:
            try:
                contexte.close()
            except Error:
                pass


def session30(prepare, sortie, joueur, jeux=(), *, secondes=SECONDES30, pilote=None, port=PORT30):
    """Play the games left to this player, one after the other, until none is left or the player stops."""
    from playwright.sync_api import sync_playwright

    if not re.fullmatch(r"[a-z0-9_-]{1,32}", joueur):
        raise ValueError("A player's name is made of lowercase letters, digits, - and _")
    prepare, dossier = Path(prepare).resolve(), Path(sortie).resolve()/joueur
    specs = json.loads((prepare/"jeux.json").read_bytes())
    faites, vues, pannes = parties30(dossier)
    a_jouer = ordre30({*faites, *pannes}, jeux)
    absents = [j for j in a_jouer if j not in specs]
    if absents:
        raise ValueError("Not in the prepared folder: "+", ".join(absents))
    avant = sum(j in (jeux or BANC30) for j in faites)
    serveur = servir(prepare, port)
    jouees = []
    try:
        with sync_playwright() as p:
            for i, jeu in enumerate(a_jouer):
                suite = jouer30(p, f"http://127.0.0.1:{port}", jeu, specs[jeu], dossier, joueur, rang=avant+i+1,
                                total=avant+len(a_jouer), reste=len(a_jouer)-i-1, secondes=secondes,
                                deja=vues.get(jeu), pilote=pilote)
                if (dossier/f"{jeu}.json").exists():
                    jouees.append(jeu)
                if suite != "suivant":
                    break
    finally:
        serveur.shutdown()
    return jouees


def reference30(valeurs):
    """A game's reference from its players' values: their mean. Kaggle's reference is one person's ten minutes,
    of a skill nobody published; two people average one's luck out."""
    valeurs = [float(v) for v in valeurs if v is not None]
    return fmean(valeurs) if valeurs else None


def bilan30(sortie):
    """Per game, each player's value, the games set aside and the reference; in the bench's order."""
    if not Path(sortie).is_dir():
        return {}
    joueurs = {d.name: parties30(d)[0] for d in sorted(Path(sortie).iterdir()) if d.is_dir()}
    bilan = {}
    for jeu in (*BANC30, *RESERVE30):
        parties = {j: faites[jeu] for j, faites in joueurs.items() if jeu in faites}
        if not parties:
            continue
        comptees = {j: p["brut"] for j, p in parties.items() if not p.get("ecartee") and p["brut"] is not None}
        bilan[jeu] = {"joueurs": {j: p["brut"] for j, p in parties.items()},
                      "ecartees": sorted(j for j, p in parties.items() if p.get("ecartee")),
                      "sans_lecture": sorted(j for j, p in parties.items() if p["brut"] is None),
                      "notes": {j: p["note"] for j, p in parties.items() if p.get("note")},
                      "reference": reference30(comptees.values())}
    return bilan


def score30(brut, reference, repos=0.):
    """Kaggle's rule (gga.scoring.normalize for a value to maximize): (raw - floor) / (reference - floor), held
    in [0, 1], the floor being what the idle agent reaches. None when the reference does not exceed the floor."""
    if reference is None:
        return None
    return normaliser(brut, {"reference": float(reference), "idle": float(repos or 0.)})[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commandes = parser.add_subparsers(dest="commande", required=True)
    jouer = commandes.add_parser("jouer")
    jouer.add_argument("prepare", type=Path)
    jouer.add_argument("sortie", type=Path)
    jouer.add_argument("joueur")
    jouer.add_argument("jeux", nargs="*")
    jouer.add_argument("--secondes", type=int, default=SECONDES30)
    jouer.add_argument("--moitie", type=int, choices=(1, 2))
    essai = commandes.add_parser("essai")
    essai.add_argument("prepare", type=Path)
    essai.add_argument("jeu", nargs="?", default=JEU_ESSAI30)
    essai.add_argument("--secondes", type=int, default=60)
    bilan = commandes.add_parser("bilan")
    bilan.add_argument("sortie", type=Path)
    args = parser.parse_args(argv)
    if args.commande == "jouer":
        if args.secondes != SECONDES30:
            raise SystemExit("A reference game lasts %d s; use `essai` for a shorter one." % SECONDES30)
        if args.moitie and args.jeux:
            raise SystemExit("Name the games or take a half of the bench, not both.")
        jeux = moitie30(args.moitie) if args.moitie else tuple(args.jeux)
        jouees = session30(args.prepare, args.sortie, args.joueur, jeux)
        faites, _, pannes = parties30(args.sortie/args.joueur)
        print(f"{len(jouees)} partie(s) jouee(s) ; {sum(j in (jeux or BANC30) for j in faites)} sur "
              f"{len(jeux or BANC30)} pour {args.joueur}."+(f" Pages non chargees : {sorted(pannes)}." if pannes else ""))
    elif args.commande == "essai":
        from playwright.sync_api import sync_playwright

        prepare = args.prepare.resolve()
        spec = json.loads((prepare/"jeux.json").read_bytes())[args.jeu]
        serveur = servir(prepare, PORT30)
        try:
            with tempfile.TemporaryDirectory() as dossier, sync_playwright() as p:
                jouer30(p, f"http://127.0.0.1:{PORT30}", args.jeu, spec, dossier, "essai", secondes=args.secondes)
                for f in Path(dossier).glob("*.json"):
                    partie = json.loads(f.read_bytes())
                    print(json.dumps({k: partie[k] for k in ("statut", "joue_s", "brut", "etats", "documents",
                                                             "echelle", "images_s")}, ensure_ascii=False))
        finally:
            serveur.shutdown()
    else:
        bilan = bilan30(args.sortie)
        if not bilan:
            print("Aucune partie complete pour l'instant.")
            return
        ecrire30(args.sortie/"references30.json", bilan)
        for jeu, ligne in bilan.items():
            reference = "-" if ligne["reference"] is None else f"{ligne['reference']:g}"
            print(f"{jeu:28s} reference {reference:>10s}  {ligne['joueurs']}"
                  + (f"  ecartees {ligne['ecartees']}" if ligne["ecartees"] else ""))
        print(f"{sum(bilan[j]['reference'] is not None for j in BANC30 if j in bilan)} jeu(x) du banc avec une "
              f"reference sur {len(BANC30)}.")


if __name__ == "__main__":
    main()
