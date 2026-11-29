"""Regression tests for Phase 18. The first block covers the engine probe; none of them needs a GPU."""
import base64
import io
import json
import random
import types

import pytest
from PIL import Image

pytest.importorskip("gga.protocol")
from gga.protocol import validate

import agent.phase14 as phase14
import evaluation.phase18_sonde as sonde18
from notebooks.generer_phase11 import corps11
from notebooks.generer_phase18 import BLOCS_SONDE18, MOTEURS18


def jpeg(taille=(1600, 1000), couleur=(20, 30, 40)):
    tampon = io.BytesIO()
    Image.new("RGB", taille, couleur).save(tampon, format="JPEG")
    return tampon.getvalue()


class FluxFactice:
    """Server-sent events of one streamed completion, split so the plan closes before the reply ends."""

    def __init__(self, fragments, fin="stop"):
        lignes = []
        for i, fragment in enumerate(fragments):
            dernier = i == len(fragments)-1
            lignes += [b"data: "+json.dumps({"choices": [{"delta": {"content": fragment},
                                                           "finish_reason": fin if dernier else None}]}).encode(), b""]
        lignes += [b"data: "+json.dumps({"choices": [], "usage": {
            "prompt_tokens": 900, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 640}}}).encode(),
            b"", b"data: [DONE]", b""]
        self.lignes = lignes

    def __enter__(self):
        return iter(self.lignes)

    def __exit__(self, *exc):
        return False


def test_sonde_centiles_nearest_rank():
    assert sonde18.centiles18([]) == {"n": 0, "p50": None, "p95": None, "max": None}
    serie = sonde18.centiles18([float(v) for v in range(1, 21)]+[None])
    assert serie == {"n": 20, "p50": 10., "p95": 19., "max": 20.}


def test_sonde_scripted_inputs_are_legal_sdk_actions():
    rng = random.Random(1)
    for tour in range(60):
        outil, params = sonde18.geste18(tour, 1600, 1000, rng)
        assert validate(outil, params, 1600, 1000) == params


def test_sonde_render_keeps_ratio_and_long_side():
    image = Image.new("RGB", (1600, 1000), (5, 5, 5))
    for cote in sonde18.COTES18:
        url = sonde18.rendre18(image, cote, grille=True)
        assert url.startswith("data:image/jpeg;base64,")
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as vue:
            assert vue.size == (cote, round(cote*1000/1600))


def test_sonde_markers_are_reproducible_and_inside_the_frame():
    image = Image.new("RGB", (1600, 1000), (30, 60, 90))
    marquee, verite = sonde18.baliser18(image, random.Random(7))
    encore, pareil = sonde18.baliser18(image, random.Random(7))
    assert verite == pareil and marquee.tobytes() == encore.tobytes()
    assert image.tobytes() != marquee.tobytes()
    assert 0 <= verite["x"] <= 999 and 0 <= verite["y"] <= 999
    x, y = round(verite["x"]*1599/999), round(verite["y"]*999/999)
    assert marquee.getpixel((x, y)) == (255, 0, 255)
    assert set(verite["codes"]) == {"petit", "moyen"}
    assert all(len(c["code"]) == 5 and set(c["code"]) <= set(sonde18.ALPHABET18) for c in verite["codes"].values())
    assert verite["codes"]["petit"]["hauteur_px"] < verite["codes"]["moyen"]["hauteur_px"]


def test_sonde_stream_times_the_closed_plan_before_the_full_reply():
    ouverture = types.SimpleNamespace(open=lambda requete, timeout: FluxFactice(
        ['{"plan":', '["ArrowLeft"]', ',"see":"wall ahead"}']))
    mesure = sonde18.flux18(ouverture, "http://127.0.0.1:1/v1/chat/completions", {"model": "m"}, phase14)
    assert mesure["plan_tot"] == ["ArrowLeft"] and mesure["finish"] == "stop"
    assert mesure["premier_token_ms"] <= mesure["plan_ms"] <= mesure["complet_ms"]
    assert (mesure["tokens_prompt"], mesure["tokens_cache"], mesure["tokens_sortie"]) == (900, 640, 12)
    assert json.loads(mesure["texte"]) == {"plan": ["ArrowLeft"], "see": "wall ahead"}


def test_sonde_witness_engine_only_opens_a_second_running_request(tmp_path, monkeypatch):
    monkeypatch.setattr(sonde18.SGLangSonde18, "_trace", lambda self, phase, message: None)
    serveur = sonde18.SGLangSonde18(MOTEURS18[0], delai=10)
    reference = sonde18.SGLangLocal13(delai=10)
    brouillon = tmp_path/"draft"
    args = serveur._arguments(tmp_path/"venv", tmp_path, brouillon)
    attendus = reference._arguments(tmp_path/"venv", tmp_path, brouillon)

    def valeurs(liste, drapeau):
        i = liste.index(drapeau)
        j = next((k for k in range(i+1, len(liste)) if liste[k].startswith("--")), len(liste))
        return liste[i+1:j]

    assert valeurs(args, "--max-running-requests") == ["2"]
    assert valeurs(args, "--cuda-graph-max-bs-decode") == ["2"]
    assert valeurs(args, "--cuda-graph-bs-decode") == ["1", "2"]
    inchanges = [d for d in attendus if d.startswith("--") and d not in (
        "--max-running-requests", "--cuda-graph-max-bs-decode", "--cuda-graph-bs-decode")]
    assert all(valeurs(args, d) == valeurs(attendus, d) for d in inchanges)
    assert [d for d in args if d.startswith("--")] == [d for d in attendus if d.startswith("--")]


def test_sonde_challenger_engine_uses_its_own_head_and_token_map(tmp_path, monkeypatch):
    monkeypatch.setattr(sonde18.SGLangSonde18, "_trace", lambda self, phase, message: None)
    monkeypatch.setattr(sonde18.SGLangSonde18, "_fichier", lambda self, motif, contexte: tmp_path/contexte/motif)
    serveur = sonde18.SGLangSonde18(MOTEURS18[1], delai=10)
    avec = serveur._arguments(tmp_path/"venv", tmp_path, sonde18.NATIF18)
    sans = serveur._arguments(tmp_path/"venv", tmp_path, None)
    assert "--speculative-draft-model-path" not in avec and "--speculative-algorithm" in avec
    assert avec[avec.index("--speculative-token-map")+1] == str(tmp_path/"pennyroyal-v312"/"flash-next-64k.pt")
    assert avec[avec.index("--quantization")+1] == "modelopt_fp4"
    assert not any(d.startswith("--speculative") for d in sans)
    assert sans[sans.index("--max-running-requests")+1] == "2"


def test_sonde_notebook_cell_compiles_once_flattened():
    corps = "\n".join(corps11(chemin, imports) for chemin, imports in BLOCS_SONDE18)
    compile(corps, "sonde18.py", "exec")
    assert "from outils." not in corps and "class SGLangSonde18(SGLangLocal13)" in corps


class JeuFactice:
    """Minimal game double: one frame every grid point, colour changing with the inputs received."""
    recus = []

    def __init__(self, jeu):
        self.jeu, self.t, self.fin = jeu, 0., False

    def initialize(self, config):
        self.limite = 60*config["minutes"]

    def is_terminal(self):
        return self.fin or self.t >= self.limite

    def get_observation(self):
        self.t += .2
        info = {"width": 1600, "height": 1000, "remaining_s": self.limite-self.t,
                "description": "Reach the exit.", "controls": "Use ArrowLeft, ArrowRight or Space. Click to interact."}
        return types.SimpleNamespace(image=jpeg(couleur=(int(self.t*5) % 255, 40, 90)), elapsed_s=self.t, info=info,
                                     program_left_s=0.)

    def handle_tool(self, outil, params):
        JeuFactice.recus.append((self.jeu, outil))
        return {"ok": True}

    def stop(self):
        self.fin = True


def serveur_factice():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Reponse(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            corps = b"sglang:cache_hit_rate 0.5\nsglang:num_running_reqs 1\n"
            self.send_response(200)
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_POST(self):
            demande = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            schema = (demande.get("response_format") or {}).get("json_schema", {}).get("name")
            texte = {"plan_legal": '{"plan":["continue"],"see":"door on the right"}', "point": '{"x":500,"y":500}',
                     "code": '{"code":"AAAAA"}', "scene": '{"state":"MENU","texts":["PLAY"],"player":"none"}',
                     None: "STATE: PLAYING" if not demande.get("stream") else "wait"}[schema]
            usage = {"prompt_tokens": 800, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 400}}
            if demande.get("stream"):
                morceaux = [texte[:9], texte[9:]]
                corps = b"".join(b"data: "+json.dumps({"choices": [{"delta": {"content": m}, "finish_reason":
                                 "stop" if i else None}]}).encode()+b"\n\n" for i, m in enumerate(morceaux))
                corps += b"data: "+json.dumps({"choices": [], "usage": usage}).encode()+b"\n\ndata: [DONE]\n\n"
                type_mime = "text/event-stream"
            else:
                corps = json.dumps({"choices": [{"message": {"content": texte}, "finish_reason": "stop"}],
                                    "usage": usage}).encode()
                type_mime = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", type_mime)
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

    return ThreadingHTTPServer(("127.0.0.1", 0), Reponse)


def test_sonde_full_run_against_doubles(tmp_path, monkeypatch):
    import sys
    import threading
    from time import monotonic

    from gga.protocol import tools
    from notebooks.generer_phase14b import agent_phase14b_code

    ref = types.ModuleType("agent_ref18_test")
    monkeypatch.setitem(sys.modules, ref.__name__, ref)
    exec(compile(agent_phase14b_code(), "agent_ref18_test.py", "exec"), ref.__dict__)
    http = serveur_factice()
    threading.Thread(target=http.serve_forever, daemon=True).start()
    liberes = []

    def demarrer(self):
        self.PORT, self.demarrage_s, self.mode_actif, self.ram13 = http.server_address[1], 12.5, "mtp", {"apres": {}}
        return self

    monkeypatch.setattr(sonde18.SGLangSonde18, "demarrer", demarrer)
    monkeypatch.setattr(sonde18.SGLangSonde18, "liberer18", lambda self: liberes.append(self.config18["nom"]))
    monkeypatch.setattr(sonde18.SGLangSonde18, "aide18", lambda self, sortie: None)
    JeuFactice.recus = []
    try:
        etat = sonde18.sonder18(list(MOTEURS18), ref, tools, JeuFactice, ["alpha", "beta"], tmp_path, monotonic())
    finally:
        http.shutdown()
    assert liberes == [m["nom"] for m in MOTEURS18]
    assert len(etat["captures"]) == 6 and {f["jeu"] for f in etat["captures"]} == {"alpha", "beta"}
    assert all(instant <= f["t_s"] < instant+.25 for instant, f in zip(sonde18.INSTANTS18, etat["captures"][:3]))
    assert {outil for _, outil in JeuFactice.recus} <= {"press_key", "click"}
    ecrit = json.loads((tmp_path/"phase18-sonde.json").read_text(encoding="utf8"))
    assert ecrit["moteurs"].keys() == etat["moteurs"].keys()
    for nom, bilan in etat["moteurs"].items():
        assert "erreur" not in bilan, (nom, bilan.get("erreur"))
        assert bilan["demarrage_s"] == 12.5
        for cote in ("576", "768", "1024"):
            mesure = bilan["latences"][cote]
            assert mesure["plan_ms"]["n"] == 12 and mesure["macros_strictes"] == 1. and mesure["fraction_cache"] == .5
            qualite = bilan["qualite"]["par_cote"][cote]
            assert qualite["localisation_ecart"]["n"] == 6 and qualite["texte_petit_exact"] == 0.
        assert bilan["parallele"]["576"]["plan_ms"]["n"] == 12 and bilan["parallele"]["coach_ms"]["n"] >= 1
        assert not bilan["parallele"]["coach_erreurs"]
        assert bilan["ligne_libre"]["complet_ms"]["n"] == 6 and bilan["ligne_libre"]["exemples"][0] == "wait"
        assert len(bilan["qualite"]["lectures"]) == 18 and bilan["qualite"]["lectures"][0]["state"] == "MENU"
        assert bilan["qualite"]["localisation_sans_grille_768"]["n"] == 6
        assert any("cache_hit_rate" in ligne for ligne in bilan["metriques"])


def test_sonde_skips_an_engine_that_no_longer_fits_the_budget(tmp_path, monkeypatch):
    from time import monotonic

    from gga.protocol import tools

    monkeypatch.setattr(sonde18, "capturer18", lambda dossier, jeux, ouvrir: [
        {"fichier": f"a-{i}.jpg", "jeu": "a", "t_s": 1., "width": 1600, "height": 1000, "description": "d",
         "controls": "Use ArrowLeft."} for i in range(4)])
    (tmp_path/"phase18-captures").mkdir()
    for i in range(4):
        (tmp_path/"phase18-captures"/f"a-{i}.jpg").write_bytes(jpeg())
    monkeypatch.setattr(sonde18, "contexte18", lambda fiche, ref, outils: {})
    monkeypatch.setattr(sonde18.SGLangSonde18, "__init__", lambda self, config, delai: pytest.fail("booted"))
    etat = sonde18.sonder18(list(MOTEURS18), None, tools, None, ["a"], tmp_path, monotonic()-5000, budget_s=2700)
    assert all("budget" in bilan["erreur"] for bilan in etat["moteurs"].values())


# --------------------------------------------------------------------------- agent

import re
import threading
from concurrent.futures import Future

from gga.protocol import Observation, tools

import agent.phase18 as phase18
import agent.vision18 as vision18
from agent.phase13b import capacites13b
from agent.phase18 import AgentPhase18, Discret18, Journal18, Veto18, compiler18, lire18, lire_coach18, schema18
from agent.vision18 import Regime18, bandes18, decoder18, encoder18, miniature18, rendre18

CLAVIER = "Use ArrowLeft, ArrowRight, ArrowUp or ArrowDown to move. Press Enter to restart."
SOURIS = "Click a tile to dig it. Click the Start button to begin."
L, H = 800, 500


def utile(cote):
    """Width actually sent for a nominal size: the test frames are 800 px wide and are never enlarged."""
    return vision18.cote_utile18(cote, L)


def scene(x=100, fond=(12, 14, 24), y=200, decor=None, hud=None, etroit=False):
    image = Image.new("RGB", (L, H), fond)
    for i in range(0, L, 80):
        image.paste((40, 44, 60), (i, 0, i+2, H))
    if hud is not None:
        # A counter that changes in place at every input, and a message line shown after the first bump.
        image.paste((230, 230, 230) if hud[0] % 2 else (120, 120, 120), (20, 8, 64, 22))
        if hud[1]:
            image.paste((200, 200, 210), (20, 440, 260, 452))
    if decor is not None and etroit:
        image.paste((240, 90, 120), (decor % (L-40), 60, decor % (L-40)+24, 84))
    elif decor is not None:
        image.paste((90, 200, 120), (decor % (L-200), 300, decor % (L-200)+200, 500))
    image.paste((250, 240, 40), (x, y, x+70, y+70))
    tampon = io.BytesIO()
    image.save(tampon, format="JPEG", quality=92)
    return tampon.getvalue()


class Acteur:
    """Scripted backend: one reply per actor call, an optional gate to hold a reply back."""

    def __init__(self, plans=(["ArrowRight"],), see="avatar on open floor", coach="STATE: PLAYING\nMECHANICS: arrows move"):
        self.plans, self.see, self.coach = list(plans), see, coach
        self.appels, self.appels_coach = [], []
        self.porte = self.porte_coach = None

    def __call__(self, image, dyn, *, systeme, stable, schema=None, coach=False):
        if coach:
            self.appels_coach.append({"dyn": dyn, "systeme": systeme, "taille": image.size})
            if self.porte_coach is not None:
                self.porte_coach.wait(300)
            return self.coach, 0, 0, "stop"
        self.appels.append({"dyn": dyn, "stable": stable, "systeme": systeme, "taille": image.size})
        if self.porte is not None:
            self.porte.wait(300)
        plan = self.plans[min(len(self.appels), len(self.plans))-1]
        return json.dumps({"plan": plan, "see": self.see}), 0, 900, "stop"


class Horloge:
    """Injected clock: every reading is one fixed step later, so a measured latency never depends on the machine."""

    def __init__(self, pas):
        self.pas, self.t, self.verrou = pas, 0., threading.Lock()

    def __call__(self):
        with self.verrou:
            self.t += self.pas
            return self.t


class Monde:
    """Game double on the 200 ms grid: a reply takes effect at the next grid point, as in the SDK."""

    def __init__(self, backend, controles=CLAVIER, regle=None, **options):
        self.agent = AgentPhase18(backend)
        self.agent.attente_sync18 = options.get("attente", 60.)
        self.agent.horloge18 = Horloge(options.get("latence", .25))
        self.info = {"width": L, "height": H, "description": "Reach the exit.", "controls": controles, "remaining_s": 99}
        self.outils = tools(L, H)
        self.t, self.x, self.y, self.fond, self.decor, self.hud = 0., 100, 200, (12, 14, 24), None, None
        self.programme, self.debut, self.recu, self.derniere = [], 0., None, {}
        self.regle = regle or Monde.continu
        self.actions, self.clics = [], []

    @staticmethod
    def continu(monde, touches, nouvelle):
        """Real-time rule: a held direction moves the avatar at every tick."""
        monde.x += 24*(("ArrowRight" in touches)-("ArrowLeft" in touches))
        monde.y += 24*(("ArrowDown" in touches)-("ArrowUp" in touches))

    @staticmethod
    def piste(monde, touches, nouvelle):
        """Endless track: the avatar never meets a wall."""
        monde.x = (monde.x+24) % 600 if touches else monde.x

    @staticmethod
    def tour(monde, touches, nouvelle):
        """Turn-based rule: one step per key press, nothing while the key stays down."""
        if nouvelle:
            Monde.continu(monde, nouvelle, None)

    def etat(self):
        ecoule, cumul = self.t-self.debut, 0.
        for pas in self.programme:
            cumul += pas["duration_ms"]/1000
            if ecoule < cumul-1e-9:
                return pas, cumul
        total = sum(p["duration_ms"] for p in self.programme)/1000
        return (self.programme[-1] if self.programme else {}), total

    def pas(self, n=1):
        for _ in range(n):
            nouvelle = None
            if self.recu is not None:
                action, self.recu = self.recu, None
                if action.tool == "sequence":
                    self.programme, self.debut = action.params["steps"], self.t
                    nouvelle = set(self.programme[0].get("keys", ()))
                    self.clics += [(p["x"], p["y"]) for p in self.programme if p.get("buttons")]
                elif action.tool == "wait":
                    self.programme, self.debut = [{"keys": [], "buttons": [], "duration_ms": action.params["duration_ms"]}], self.t
            courant, total = self.etat()
            tenu = {"keys": list(courant.get("keys", ())), "buttons": list(courant.get("buttons", ())), "pointer": None}
            obs = Observation(image=scene(self.x, self.fond, self.y, self.decor, self.hud,
                                          getattr(self, "decor_etroit", False)), elapsed_s=self.t, info=self.info, held=tenu,
                              program_left_s=max(0., self.debut+total-self.t), last_action=self.derniere)
            action = self.agent.step(obs, self.outils)
            validate(action.tool, action.params, L, H)
            self.actions.append((round(self.t, 1), action))
            self.derniere = {"tool": action.tool, "ok": True}
            if action.tool != "skip":
                self.recu = action
            self.regle(self, set(tenu["keys"]), nouvelle)
            self.x, self.y = min(L-80, max(0, self.x)), min(H-80, max(0, self.y))
            self.t = round(self.t+.2, 3)
        return self

    def emises(self):
        return [(t, a) for t, a in self.actions if a.tool != "skip"]


@pytest.fixture
def monde():
    crees = []

    def fabriquer(*args, **options):
        crees.append(Monde(*args, **options))
        return crees[-1]

    yield fabriquer
    for m in crees:
        m.agent.fermer18()


def test_vision_decodes_once_and_keeps_the_ratio(monkeypatch):
    ouvertures = []
    reel = Image.open
    monkeypatch.setattr(vision18.Image, "open", lambda *a, **k: ouvertures.append(1) or reel(*a, **k))
    cadre = decoder18(scene())
    assert ouvertures == [1] and cadre.mode == "RGB" and cadre.size == (L, H)
    assert miniature18(cadre).size == (64, 40) and miniature18(cadre).mode == "L" and len(ouvertures) == 1
    for cote in vision18.COTES18:
        vue = rendre18(cadre, cote, grille=True, pointeur=(400, 250))
        assert vue.size == (utile(cote), round(utile(cote)*H/L))
        with Image.open(io.BytesIO(encoder18(vue))) as relu:
            assert relu.format == "JPEG" and relu.size == vue.size
    assert decoder18(b"") is None and decoder18(b"not a jpeg") is None
    assert bandes18(cadre).size == (L, 2*round(.12*H))


def test_vision_never_enlarges_or_slightly_resamples_a_small_native_frame():
    petit = Image.new("RGB", (640, 640), (250, 220, 170))
    petit.paste((0, 0, 0), (376, 440, 408, 472))
    for cote in vision18.COTES18:
        vue = rendre18(petit, cote)
        assert vue.size == (640, 640) and vue.tobytes() == petit.tobytes() and vue is not petit
    assert vision18.cote_utile18(576, 1600) == 576 and vision18.cote_utile18(1024, 1600) == 1024
    assert vision18.cote_utile18(1024, 1280) == 1024 and vision18.cote_utile18(1024, 1100) == 1100
    large = rendre18(Image.new("RGB", (1600, 1000)), 1024)
    assert large.size == (1024, 640)


def test_vision_grid_and_cursor_are_drawn_only_when_asked():
    cadre = decoder18(scene())
    nue, grille = rendre18(cadre, 768), rendre18(cadre, 768, grille=True)
    assert nue.tobytes() != grille.tobytes()
    curseur = rendre18(cadre, 768, pointeur=(400, 250))
    x, y = round(400/(L-1)*(curseur.width-1)), round(250/(H-1)*(curseur.height-1))
    assert curseur.getpixel((x, y)) == (255, 255, 255) and curseur.getpixel((x+2, y+3)) != (255, 255, 255)
    assert nue.getpixel((x, y)) != (255, 255, 255)
    meme = rendre18(cadre, 576, precedent=cadre)
    assert meme.tobytes() == rendre18(cadre, 576).tobytes()
    bouge = rendre18(decoder18(scene(160)), 576, precedent=cadre)
    assert bouge.tobytes() != rendre18(decoder18(scene(160)), 576).tobytes()


def test_regime_sizes_follow_motion_with_hysteresis():
    clavier = Regime18(pointeur=False)
    assert [clavier.observer(.0, t) for t in (0., .2, .4)] == [1024]*3
    tailles = [clavier.observer(.05, 3.+.2*i) for i in range(12)]
    assert tailles[0] == 1024 and tailles[-1] == 576 and clavier.bascules == 1
    # One calm tick in a fast scene does not switch the size back.
    assert clavier.observer(.0, 6.) == 576 and clavier.observer(.05, 6.2) == 576
    for i in range(40):
        clavier.observer(.0, 7.+.2*i)
    assert clavier.cote == 1024
    # A readable screen (menu, game over, turn-based) forces the largest size at once.
    for i in range(12):
        clavier.observer(.05, 20.+.2*i)
    assert clavier.cote == 576 and clavier.observer(.05, 23., lisible=True) == 1024
    souris = Regime18(pointeur=True)
    for i in range(30):
        souris.observer(.08, 3.+.2*i)
    assert souris.cote == 768
    moyen = Regime18(pointeur=False)
    for i in range(30):
        moyen.observer(.015, 3.+.2*i)
    assert moyen.cote == 768


def test_regime_never_flaps_between_two_ticks():
    regime = Regime18(pointeur=False)
    tailles = [regime.observer(.05 if i % 2 else .0, 3.+.2*i) for i in range(60)]
    assert sum(a != b for a, b in zip(tailles, tailles[1:])) <= 1


def test_compiler_gives_each_regime_its_duration():
    cap, ops = capacites13b(CLAVIER+" Click to shoot.", "", tools(L, H))
    assert "c" in ops

    def pas(plan, **options):
        action = compiler18(plan, cap, ops, L, H, **options)
        validate(action.tool, action.params, L, H)
        return action.params["steps"]

    rapide = pas(["ArrowLeft"], horizon=phase18.HORIZON_RAPIDE18)
    assert rapide == [{"keys": ["ArrowLeft"], "buttons": [], "duration_ms": 400}]
    assert 350 <= phase18.HORIZON_RAPIDE18 <= 420 and 550 <= phase18.HORIZON_NORMAL18 <= 650
    normal = pas(["ArrowLeft+h500,500"], horizon=phase18.HORIZON_NORMAL18)
    assert [p["duration_ms"] for p in normal] == [600] and normal[0]["buttons"] == ["left"]
    clic = pas(["c500,500"], horizon=phase18.CLIC18)
    assert 220 <= sum(p["duration_ms"] for p in clic) <= 280 and [p["buttons"] for p in clic] == [[], ["left"], []]
    assert clic[1]["x"] == 500*(L-1)//999 and clic[1]["y"] == 500*(H-1)//999
    tap = pas(["ArrowLeft"], horizon=150, tap=True)
    assert tap == [{"keys": ["ArrowLeft"], "buttons": [], "duration_ms": 100}, {"keys": [], "buttons": [], "duration_ms": 50}]
    encore = pas(["ArrowLeft"], horizon=150, tap=True, held=("ArrowLeft",))
    assert [p["duration_ms"] for p in encore] == [50, 100, 50] and encore[0]["keys"] == []
    assert max(p["duration_ms"] for p in tap+encore+clic) < 800
    attente = compiler18(["wait"], cap, ops, L, H, horizon=600)
    assert attente.tool == "wait" and attente.params == {"duration_ms": 600, "release_inputs": True}
    assert compiler18(["continue"], cap, ops, L, H, horizon=600).tool == "skip"
    assert compiler18(["KeyQ"], cap, ops, L, H, horizon=600) is None


def test_schema_puts_the_plan_first_and_reader_accepts_48_characters():
    cap, ops = capacites13b(CLAVIER, "", tools(L, H))
    objet = schema18(cap, ops)["json_schema"]["schema"]
    assert list(objet["properties"]) == ["plan", "see"] and objet["properties"]["see"]["maxLength"] == 48
    assert lire18(json.dumps({"plan": ["ArrowLeft"], "see": "x"*48}), "stop") == ("x"*48, ["ArrowLeft"])
    assert lire18(json.dumps({"plan": ["ArrowLeft"], "see": "x"*49}), "stop") == ("", [])
    assert lire18(json.dumps({"plan": ["ArrowLeft"], "see": "ok"}), "length") == ("", [])
    assert lire18('{"plan":["ArrowLeft"]', "stop") == ("", [])


def test_loop_is_synchronous_and_the_reply_lands_on_the_next_grid_point(monde):
    backend = Acteur()
    m = monde(backend).pas(12)
    stats = m.agent.statistiques
    assert stats["demandes"] == stats["plans_synchrones18"] == stats["reponses"] == stats["macros_strictes"]
    assert stats["attentes_depassees18"] == 0 and stats["refus"] == 0 and stats["erreurs_inference"] == 0
    assert m.actions[0][1].tool == "sequence" and m.actions[0][1].meta["phase"] == "vlm18"
    # The frame sent at t is applied at t+0.2 s in this double: the SDK age is one grid step, never 600 ms.
    assert list(m.agent.ages_application_sdk_ms) and max(m.agent.ages_application_sdk_ms) <= 200.001
    assert m.x > 100


def test_a_held_key_stays_down_while_the_next_plan_is_computed(monde):
    m = monde(Acteur()).pas(14)
    programmes = [a.params["steps"] for _, a in m.emises()]
    assert all(p[-1]["keys"] == ["ArrowRight"] and len(p) == 1 for p in programmes)
    avancees = [m.actions[i][0] for i in range(len(m.actions)) if m.actions[i][1].tool != "skip"]
    assert all(b-a <= .6+1e-6 for a, b in zip(avancees, avancees[1:]))


def test_slow_reply_falls_back_to_skip_then_is_applied_or_dropped(monde):
    backend = Acteur()
    backend.porte = threading.Event()
    m = monde(backend, attente=.05).pas(2)
    assert [a.tool for _, a in m.actions] == ["skip", "skip"] and m.actions[0][1].meta["phase"] == "attente18"
    assert m.agent.statistiques["attentes_depassees18"] == 1 and m.agent.statistiques["demandes"] == 1
    backend.porte.set()
    m.agent.attente18[3].result(timeout=10)
    m.pas(1)
    assert m.actions[-1][1].tool == "sequence" and m.agent.statistiques["reprises_async18"] == 1
    # A reply older than one second of game time is counted and dropped.
    backend.porte = threading.Event()
    m.pas(4)
    while m.agent.attente18 is None:
        m.pas(1)
    emises = len(m.emises())
    m.pas(7)
    backend.porte.set()
    m.agent.attente18[3].result(timeout=10)
    m.pas(1)
    # The stale plan is not played: a fresh one is requested and applied in the same step.
    assert m.agent.statistiques["conseils_perimes"] == 1 and len(m.emises()) == emises+1
    assert m.emises()[-1][0] == m.actions[-1][0] and m.agent.statistiques["erreurs_inference"] == 0


def test_backend_error_is_counted_and_play_continues(monde):
    class Panne(Acteur):
        def __call__(self, *args, **options):
            if not options.get("coach") and len(self.appels) == 0:
                self.appels.append({})
                raise OSError("connection reset")
            return super().__call__(*args, **options)

    m = monde(Panne()).pas(6)
    assert m.agent.statistiques["erreurs_inference"] == 1 and len(m.emises()) >= 1
    assert all(a.tool in {"skip", "sequence"} for _, a in m.actions)


def test_identical_taps_and_clicks_are_never_suppressed(monde):
    m = monde(Acteur(plans=[["c500,500"]]), controles=SOURIS,
              regle=lambda monde_, touches, nouvelle: setattr(monde_, "x", monde_.x+30)).pas(20)
    clics = [a for _, a in m.emises()]
    assert len(clics) >= 4 and all(sum(p["duration_ms"] for p in a.params["steps"]) == 250 for a in clics)
    assert len({json.dumps(a.params) for a in clics}) == 1


def test_turn_based_scene_switches_to_taps_and_waits_for_each_result(monde):
    m = monde(Acteur(), regle=Monde.tour).pas(40)
    agent = m.agent
    assert agent.discret18.actif and agent.statistiques["taps18"] >= 3
    taps = [(t, a) for t, a in m.emises() if len(a.params["steps"]) >= 2]
    assert all(sum(p["duration_ms"] for p in a.params["steps"]) <= 200 for _, a in taps)
    assert all(max(p["duration_ms"] for p in a.params["steps"]) == 100 for _, a in taps)
    assert agent.regime18.cote == 1024
    # Each tap is decided on a frame that already shows the previous step.
    appels = m.agent.vlm.appels
    assert "JOURNAL: ArrowRight -> moved" in appels[-1]["dyn"] and appels[-1]["taille"][0] == utile(1024)


def test_real_time_scene_never_becomes_turn_based(monde):
    m = monde(Acteur()).pas(40)
    assert not m.agent.discret18.actif and m.agent.statistiques["taps18"] == 0


def test_turn_based_mode_ends_when_the_scene_moves_by_itself():
    discret = Discret18()
    for _ in range(3):
        discret.maintien(.01, 0.)
    assert discret.actif
    discret.repos(.01)
    discret.repos(.0)
    assert discret.actif
    for _ in range(3):
        discret.repos(.01)
    assert not discret.actif
    bloque = Discret18()
    for _ in range(5):
        bloque.maintien(0., 0.)
    assert not bloque.actif and not bloque.preuves


def test_fast_keyboard_scene_uses_small_image_and_short_hold(monde):
    def agite(monde_, touches, nouvelle):
        Monde.continu(monde_, touches, nouvelle)
        monde_.decor = (monde_.decor or 0)+60

    m = monde(Acteur(), regle=agite).pas(40)
    assert m.agent.regime18.cote == 576 and m.agent.vlm.appels[-1]["taille"][0] == 576
    assert m.emises()[-1][1].params["steps"] == [{"keys": ["ArrowRight"], "buttons": [], "duration_ms": 400}]
    assert m.agent.statistiques["demandes_576"] > 0 and m.agent.statistiques["demandes_1024"] > 0


def test_veto_needs_two_failures_in_the_same_zone():
    veto = Veto18()
    assert not veto.observer((500, 500), 0., 1.) and not veto.refuse((500, 500), 1.2)
    assert not veto.observer((800, 200), 0., 2.)
    assert not veto.observer((500, 500), 0., 3.) and not veto.refuse((500, 500), 3.2)
    assert veto.observer((520, 510), 0., 4.)
    assert veto.refuse((500, 500), 5.) and veto.refuse((530, 520), 13.9) and not veto.refuse((560, 560), 5.)
    assert not veto.refuse((500, 500), 14.1) and veto.secteurs(14.1) == []
    succes = Veto18()
    succes.observer((100, 100), 0., 1.)
    succes.observer((100, 100), .05, 2.)
    assert not succes.observer((100, 100), 0., 3.) and not succes.refuse((100, 100), 3.1)
    assert phase18.RAYON18 == 40 and phase18.BLOCAGE18 == 10.


def test_click_without_effect_is_blocked_only_after_the_second_try(monde):
    backend = Acteur(plans=[["c500,500"]], see="grey tile under cursor")
    m = monde(backend, controles=SOURIS, regle=lambda *a: None)
    while len(m.clics) < 2:
        m.pas(1)
    premier = m.t
    assert m.agent.statistiques["veto_clic18"] == 0
    m.pas(25)
    assert m.agent.statistiques["zones_bloquees18"] >= 1 and m.agent.statistiques["veto_clic18"] >= 1
    assert any("AVOID_NOW: click sectors 500,500" in appel["dyn"] for appel in backend.appels)
    assert any("VETOED: c500,500" in appel["dyn"] for appel in backend.appels)
    assert m.agent.statistiques["refus"] == 0 and premier < m.t


def test_journal_reports_effects_and_flags_an_oscillation():
    journal = Journal18()
    journal.noter(("ArrowRight",), 0.)
    journal.noter(("ArrowDown",), .038)
    assert journal.texte() == "ArrowRight -> blocked (0.0%) | ArrowDown -> moved (3.8%)"
    assert journal.boucle() is None
    for plan in (("ArrowLeft",), ("ArrowRight",), ("ArrowLeft",), ("ArrowRight",)):
        journal.noter(plan, .02)
    assert journal.boucle() == ("ArrowLeft", "ArrowRight")
    for i in range(9):
        journal.noter((f"k{i}",), 0.)
    assert len(journal.entrees) == 6 and journal.boucle() is None
    cap, ops = capacites13b(CLAVIER, "", tools(L, H))
    double = Journal18()
    double.noter(("ArrowUp",), 0.)
    assert double.bloquees(cap.cles.values(), ops) == ()
    double.noter(("ArrowUp",), 0.)
    assert double.bloquees(cap.cles.values(), ops) == ("ArrowUp",)


def test_oscillation_reaches_the_actor_prompt(monde):
    backend = Acteur(plans=[["ArrowLeft"], ["ArrowRight"]]*20)
    m = monde(backend, regle=Monde.tour).pas(60)
    assert m.agent.statistiques["loop_alert18"] >= 1
    assert any("LOOP_ALERT: " in appel["dyn"] and "<->" in appel["dyn"] for appel in backend.appels)


def test_coach_runs_beside_the_actor_and_never_blocks_it(monde):
    backend = Acteur(coach="STATE: PLAYING\nMECHANICS: arrows move the square\nSTRATEGY: go right\nAVOID: walls\n"
                           "VERIFIED_CONTROLS: ArrowRight moves right")
    backend.porte_coach = threading.Event()
    m = monde(backend, regle=Monde.piste).pas(60)
    agent = m.agent
    assert agent.statistiques["coach_demandes"] == 1 and agent.coach_venir is not None
    pendant = [a for t, a in m.emises() if t >= 6.2]
    assert len(pendant) >= 5 and agent.statistiques["attentes_depassees18"] == 0
    backend.porte_coach.set()
    agent.coach_venir[2].result(timeout=10)
    m.pas(2)
    assert agent.statistiques["coach_appliques"] == 1 and agent.notes18["STRATEGY"] == "go right"
    dernier = backend.appels[-1]
    assert dernier["stable"].count("Playbook:") == 1 and dernier["stable"].count("VERIFIED_CONTROLS:") == 1
    assert (dernier["stable"]+dernier["dyn"]).count("VERIFIED_CONTROLS:") == 1
    assert "VERIFIED_CONTROLS: ArrowRight moves right" in dernier["stable"]
    assert dernier["systeme"] == backend.appels[0]["systeme"] and "Goal: Reach the exit." in dernier["systeme"]
    assert "STATE: MENU|PLAYING|GAME_OVER|SHOP" in backend.appels_coach[0]["systeme"]


def test_coach_cadence_is_twelve_seconds_and_four_when_stuck(monde):
    m = monde(Acteur(), regle=Monde.piste).pas(160)
    demandes = m.agent.statistiques["coach_demandes"]
    assert 2 <= demandes <= 3 and m.agent.statistiques["coach_alertes18"] == 0
    assert phase18.COACH18 == 12. and phase18.COACH_ALERTE18 == 4.
    fige = monde(Acteur(plans=[["ArrowUp"]]), regle=lambda *a: None).pas(160)
    assert 6 <= fige.agent.statistiques["coach_demandes"] <= 8 and fige.agent.statistiques["coach_alertes18"] >= 4


def test_coach_menu_or_game_over_verdict_is_not_overwritten_by_the_actor(monde):
    backend = Acteur(see="player near the door", coach="STATE: GAME_OVER\nSTRATEGY: press Enter to retry")
    m = monde(backend, regle=lambda *a: None).pas(45)
    agent = m.agent
    assert agent.etat_semantique == "GAME_OVER" and agent.verrou18
    m.pas(10)
    assert agent.etat_semantique == "GAME_OVER" and "STATE: GAME_OVER" in backend.appels[-1]["stable"]
    assert backend.appels[-1]["taille"][0] == utile(1024)
    assert lire_coach18("STATE: DANCING\nSTRATEGY: x", {}) is None
    garde = lire_coach18("STATE: shop\nMECHANICS: unknown\nSTRATEGY: buy the drill", {"MECHANICS": "click digs"})
    assert garde == {"STATE": "SHOP", "MECHANICS": "click digs", "STRATEGY": "buy the drill", "AVOID": "",
                     "VERIFIED_CONTROLS": ""}


def test_local_game_over_needs_the_see_field_and_a_frozen_screen(monde):
    backend = Acteur(see="GAME OVER retry button", coach="not a verdict")
    m = monde(backend, regle=lambda *a: None).pas(12)
    assert m.agent.etat_semantique == "GAME_OVER" and not m.agent.verrou18
    assert m.agent.statistiques["game_over_local18"] == 1
    vivant = monde(Acteur(see="GAME OVER retry button", coach="not a verdict")).pas(12)
    assert vivant.agent.etat_semantique != "GAME_OVER"


def test_start_step_learns_the_start_input_and_replays_it_after_death(monde):
    def bouton(monde_, touches, nouvelle):
        """A start button: a click on it opens play, the avatar then runs to its death and the menu returns."""
        vus = getattr(monde_, "vus", 0)
        clic = len(monde_.clics) > vus and abs(monde_.clics[-1][0]-500*(L-1)//999) < 20
        monde_.vus = len(monde_.clics)
        if getattr(monde_, "en_jeu", False):
            monde_.x += 20
            if monde_.x >= 500:
                monde_.en_jeu, monde_.x, monde_.fond = False, 100, (12, 14, 24)
        elif clic:
            monde_.en_jeu, monde_.fond = True, (90, 60, 150)

    backend = Acteur(plans=[["c500,620"]], see="start button in centre", coach="not a verdict")
    m = monde(backend, controles=SOURIS, regle=bouton)
    m.pas(3)
    assert backend.appels[0]["taille"][0] == utile(1024) and "MENU_CANDIDATES: c" in backend.appels[0]["dyn"]
    while m.agent.start_macro18 is None and m.t < 20:
        m.pas(1)
    assert m.agent.start_macro18 == ("c500,620",) and m.agent.statistiques["start_macro18"] == 1
    assert m.agent.etat_semantique == "PLAYING"
    backend.see, backend.plans = "GAME OVER retry button", [["c100,100"]]
    avant = m.agent.statistiques["relances_macro18"]
    while m.agent.statistiques["relances_macro18"] == avant and m.t < 60:
        m.pas(1)
    assert m.agent.statistiques["relances_macro18"] == avant+1
    rejoue = m.emises()[-1][1].params["steps"][1]
    assert rejoue["buttons"] == ["left"] and rejoue["y"] == 620*(H-1)//999
    m.pas(4)
    assert m.en_jeu


def test_frozen_screen_falls_back_to_the_restart_key_of_the_brief(monde):
    backend = Acteur(plans=[["ArrowUp"]], see="GAME OVER screen", coach="STATE: GAME_OVER\nSTRATEGY: restart")
    m = monde(backend, controles="Use ArrowUp to jump. Press Enter to restart.", regle=lambda *a: None).pas(80)
    agent = m.agent
    assert agent.relance13b == ("Enter",) and agent.statistiques["relances_brief13b"] >= 1
    touches = [p["keys"] for _, a in m.emises() for p in a.params.get("steps", ())]
    assert ["Enter"] in touches


def test_unstick_waits_for_four_frozen_seconds_and_three_failures(monde):
    m = monde(Acteur(plans=[["ArrowUp"]], coach="not a verdict"),
              controles="Use ArrowUp to jump. Press Space to start.", regle=lambda *a: None)
    m.pas(15)
    assert m.agent.statistiques["unstick18"] == 0
    m.pas(40)
    assert m.agent.statistiques["unstick18"] >= 1
    progres = monde(Acteur(coach="not a verdict"), controles="Use ArrowRight to move. Press Space to start.",
                    regle=Monde.tour).pas(60)
    assert progres.agent.statistiques["unstick18"] == 0


def test_one_decode_per_tick_on_the_decision_thread(monde, monkeypatch):
    backend = Acteur(coach="not a verdict")
    backend.porte_coach = threading.Event()
    m = monde(backend)
    decodages = []
    reel = vision18.decoder18
    principal = threading.get_ident()

    def compter(jpeg):
        if threading.get_ident() == principal:
            decodages.append(1)
        return reel(jpeg)

    monkeypatch.setattr(phase18, "decoder18", compter)
    m.pas(25)
    assert len(decodages) == 25
    backend.porte_coach.set()


def test_new_game_resets_every_phase18_state(monde):
    m = monde(Acteur()).pas(20)
    agent = m.agent
    assert agent.journal18.entrees and agent.programme18 is not None
    m.t, m.derniere, m.programme, m.recu = 0., {}, [], None
    m.pas(1)
    assert agent.statistiques["parties18"] == 2 and len(agent.journal18.entrees) == 0
    assert agent.start_macro18 is None and agent.etat_semantique == "UNKNOWN" and not agent.veto18.blocs


def test_workers_do_not_leak_threads():
    avant = threading.active_count()
    for _ in range(3):
        m = Monde(Acteur())
        m.pas(40)
        m.agent.fermer18()
    assert threading.active_count() <= avant


def test_streaming_backend_returns_the_plan_before_the_see_field(monde):
    lu = threading.Event()

    class Flux:
        def __enter__(self):
            def lignes():
                for fragment in ('{"plan":', '["ArrowRight"]', ',"see":'):
                    yield b"data: "+json.dumps({"choices": [{"delta": {"content": fragment}}]}).encode()
                    yield b""
                lu.wait(10)
                yield b"data: "+json.dumps({"choices": [{"delta": {"content": '"door on the right"}'},
                                                         "finish_reason": "stop"}]}).encode()
                yield b""
                yield b"data: "+json.dumps({"choices": [], "usage": {"prompt_tokens": 700, "prompt_tokens_details":
                                                                    {"cached_tokens": 512}}}).encode()
                yield b""
            return lignes()

        def __exit__(self, *exc):
            return False

    corps = []

    class Client:
        url = "http://127.0.0.1:19010/v1/chat/completions"
        opener = types.SimpleNamespace(open=lambda requete, timeout: corps.append(json.loads(requete.data)) or Flux())

    m = monde(Client()).pas(1)
    assert m.actions[0][1].tool == "sequence" and not m.agent.sse14
    lu.set()
    m.agent.executant.submit(lambda: None).result(timeout=10)
    mesure = m.agent.sse14[0]
    assert mesure["see"] == "door on the right" and mesure["strict_complet"] and mesure["tokens_cache"] == 512
    assert mesure["plan_ms"] <= mesure["complet_ms"]
    envoi = corps[0]
    assert envoi["max_tokens"] == 96 and envoi["stream"] and envoi["temperature"] == 0
    assert envoi["response_format"]["json_schema"]["schema"]["required"] == ["plan", "see"]
    texte, image = envoi["messages"][1]["content"]
    assert texte["text"].startswith("STATE: UNKNOWN\nPlaybook: ") and image["image_url"]["url"].startswith("data:image/jpeg")
    assert "MOVERS" not in texte["text"] and "Flow" not in texte["text"]


def test_score_rule_of_the_brief_reaches_both_prompts(monde):
    brief = ("Dig out and hold off the attacks from the east. Score is the number of whole seconds your base "
             "survives in your best battle: the clock starts at PLAY. Destroying the enemy base wins.")
    assert phase18.regle_score18(brief) == ("Score is the number of whole seconds your base survives in your best "
                                            "battle: the clock starts at PLAY.")
    assert phase18.regle_score18("Reach the exit.") == ""
    backend = Acteur()
    m = monde(backend, regle=Monde.piste)
    m.info["description"] = brief
    m.pas(40)
    regle = "SCORE_RULE: Score is the number of whole seconds your base survives"
    assert regle in backend.appels[0]["systeme"] and backend.appels[0]["systeme"] == backend.appels[-1]["systeme"]
    assert regle in backend.appels_coach[0]["systeme"] and "STRATEGY must maximise SCORE_RULE" in backend.appels_coach[0]["systeme"]
    assert backend.appels[0]["systeme"].index("Legal keys:") < backend.appels[0]["systeme"].index("SCORE_RULE:")


def test_no_input_is_sent_when_the_game_is_about_to_end(monde):
    backend = Acteur()
    m = monde(backend, regle=Monde.piste).pas(10)
    demandes, emises = m.agent.statistiques["demandes"], len(m.emises())
    m.info["remaining_s"] = .4
    m.pas(4)
    assert m.agent.statistiques["demandes"] == demandes and len(m.emises()) == emises
    m.info["remaining_s"] = 30.
    m.pas(3)
    assert len(m.emises()) > emises


def test_start_input_is_learned_even_after_a_missed_click_moved_the_screen(monde):
    def menu(monde_, touches, nouvelle):
        vus = getattr(monde_, "vus", 0)
        nouveaux, monde_.vus = monde_.clics[vus:], len(monde_.clics)
        if getattr(monde_, "en_jeu", False):
            monde_.x = (monde_.x+20) % 600
        elif any(abs(x-500*(L-1)//999) < 20 for x, _ in nouveaux):
            monde_.en_jeu, monde_.fond = True, (90, 60, 150)
        elif nouveaux:
            monde_.y += 30

    backend = Acteur(plans=[["c200,200"], ["c200,200"], ["c500,620"]], see="start button in centre", coach="not a verdict")
    m = monde(backend, controles=SOURIS, regle=menu).pas(30)
    assert m.agent.derniere_activite18 > 0 and m.en_jeu
    assert m.agent.start_macro18 == ("c500,620",) and m.agent.etat_semantique == "PLAYING"


def test_a_bump_that_only_changes_a_counter_is_reported_as_blocked(monde):
    def donjon(monde_, touches, nouvelle):
        if not nouvelle:
            return
        compteur, message = monde_.hud
        avance = "ArrowRight" in nouvelle and monde_.x < 420
        monde_.x += 80*avance
        monde_.hud = (compteur+1, message or not avance)

    backend = Acteur(coach="not a verdict")
    m = monde(backend, regle=donjon)
    m.hud = (0, False)
    m.pas(70)
    agent = m.agent
    assert m.x == 420 and agent.discret18.actif and agent.statistiques["stagnations18"] >= 3
    journal = agent.journal18.texte()
    assert journal.count("blocked (only the same") >= 3 and "ArrowRight -> blocked (only the same" in backend.appels[-1]["dyn"]
    assert "LAST: ArrowRight -> NO_EFFECT" in backend.appels[-1]["dyn"]
    # The four real steps before the wall were all reported as moves.
    assert any("ArrowRight -> moved" in appel["dyn"] and "blocked" not in appel["dyn"] for appel in backend.appels[:12])
    assert agent.sans_effet18 >= 3


def test_same_place_test_separates_a_repeated_counter_from_a_step():
    base = decoder18(scene(100, hud=(0, False)))
    pas1, pas2 = decoder18(scene(180, hud=(1, False))), decoder18(scene(260, hud=(2, False)))
    choc1, choc2, choc3 = (decoder18(scene(260, hud=(n, True))) for n in (3, 4, 5))
    vues = [vision18.fine18(c) for c in (base, pas1, pas2, choc1, choc2, choc3)]
    masques = [vision18.masque18(a, b) for a, b in zip(vues, vues[1:])]
    assert not vision18.meme_endroit18(masques[0], masques[1])
    assert not vision18.meme_endroit18(masques[1], masques[2])
    assert not vision18.meme_endroit18(masques[2], masques[3])
    assert vision18.meme_endroit18(masques[3], masques[4])
    assert not vision18.meme_endroit18(None, masques[4]) and not vision18.meme_endroit18(masques[4], vision18.masque18(vues[5], vues[5]))


def test_pointer_hold_in_a_moving_scene_lasts_one_decision_cycle(monde):
    def tir(monde_, touches, nouvelle):
        monde_.decor = (monde_.decor or 0)+60

    backend = Acteur(plans=[["ArrowRight+h700,400"]], coach="not a verdict")
    m = monde(backend, controles=CLAVIER+" Hold the left mouse button to fire. Click to shoot.", regle=tir).pas(30)
    derniere = m.emises()[-1][1].params["steps"]
    assert [p["duration_ms"] for p in derniere] == [400] and derniere[0]["buttons"] == ["left"]
    assert m.agent.regime18.cote == 768


def test_coach_history_is_kept_for_the_post_mortem(monde):
    m = monde(Acteur(coach="STATE: PLAYING\nSTRATEGY: stay in the tunnel"), regle=Monde.piste).pas(45)
    assert list(m.agent.historique18)[0][1:] == ("PLAYING", "stay in the tunnel")


def test_start_input_is_learned_on_a_game_screen_that_does_not_move(monde):
    def calme(monde_, touches, nouvelle):
        vus = getattr(monde_, "vus", 0)
        nouveaux, monde_.vus = monde_.clics[vus:], len(monde_.clics)
        if not getattr(monde_, "en_jeu", False) and any(abs(x-500*(L-1)//999) < 20 for x, _ in nouveaux):
            monde_.en_jeu, monde_.fond = True, (90, 60, 150)

    backend = Acteur(plans=[["c500,620"], ["wait"]], see="start button in centre", coach="not a verdict")
    m = monde(backend, controles=SOURIS, regle=calme).pas(4)
    backend.see = "base in a quiet tunnel"
    m.pas(12)
    assert m.en_jeu and m.agent.start_macro18 == ("c500,620",) and m.agent.statistiques["start_macro18"] == 1


def test_a_click_that_opens_another_menu_is_not_learned_as_the_start_input(monde):
    def credits(monde_, touches, nouvelle):
        vus = getattr(monde_, "vus", 0)
        nouveaux, monde_.vus = monde_.clics[vus:], len(monde_.clics)
        if nouveaux:
            monde_.fond = (90, 60, 150) if monde_.fond == (12, 14, 24) else (12, 14, 24)

    backend = Acteur(plans=[["c500,690"]], see="OK button on Credits screen", coach="not a verdict")
    m = monde(backend, controles=SOURIS, regle=credits).pas(40)
    assert m.agent.start_macro18 is None and m.agent.statistiques["start_macro18"] == 0
    assert phase18.MENU18.search("Settings screen with sliders") and not phase18.MENU18.search("dig block east of core")


def test_a_start_input_that_stops_working_is_forgotten(monde):
    backend = Acteur(plans=[["c200,200"]], see="GAME OVER retry button", coach="STATE: GAME_OVER\nSTRATEGY: retry")
    m = monde(backend, controles=SOURIS, regle=lambda *a: None)
    m.pas(2)
    m.agent.start_macro18 = ("c500,620",)
    m.pas(140)
    assert m.agent.statistiques["relances_macro18"] == phase18.REJEUX18
    assert m.agent.start_macro18 is None and m.agent.statistiques["start_macro_oublie18"] == 1


def test_a_step_much_weaker_than_usual_is_reported_as_blocked(monde):
    def donjon(monde_, touches, nouvelle):
        """Other actors move at every turn, so a bump still changes the screen, only less than a step."""
        if not nouvelle:
            return
        monde_.decor = (monde_.decor or 0)+40
        if "ArrowRight" in nouvelle and monde_.x < 660:
            monde_.x += 80

    backend = Acteur(coach="not a verdict")
    # This double applies a reply one tick later, so the injected latency is kept under one tick as well.
    m = monde(backend, regle=donjon, latence=.05)
    m.decor_etroit = True
    m.pas(42)
    agent = m.agent
    assert m.x == 660 and agent.discret18.actif and agent.statistiques["pas_faibles18"] >= 3
    assert agent.statistiques["taps18"] > agent.statistiques["pas_faibles18"]
    assert "a full step changes about" in agent.journal18.texte()
    assert "ArrowRight -> blocked (only" in backend.appels[-1]["dyn"] and "LAST: ArrowRight -> NO_EFFECT" in backend.appels[-1]["dyn"]
    assert agent.sans_effet18 >= 3


def test_agent_sources_name_no_public_game():
    interdits = re.compile(r"asteroid|capitalist|blarg|cavebot|off[_ ]?line|roguelike|sokoban", re.I)
    for module in (phase18, vision18):
        source = open(module.__file__, encoding="utf8").read()
        assert not interdits.search(source), module.__name__
        assert "game_id" not in source and "title" not in source.replace("title screen", "")


# --------------------------------------------------------------------------- benchmark and notebooks

import hashlib

import evaluation.phase18_gpu as gpu18
from notebooks.generer_phase13 import REFERENCES13
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase18 import BLOCS_BANC18, codes18


def rapport18(*, age=400., candidat=None, refus=0, coach_erreurs=0):
    candidat = candidat or {"asteroid_capitalist": .30, "blarglike": .05, "cavebots": .34, "off_line": 1.}
    temoin = {"asteroid_capitalist": .11, "blarglike": 0., "cavebots": .3467, "off_line": 1.}
    episodes = []
    for bras, scores in (("11c", temoin), ("18", candidat)):
        for jeu, score in scores.items():
            for graine in gpu18.GRAINES18:
                stats = {"compteurs": {"reponses": 100, "macros_strictes": 100, "refus": refus, "coach_reponses": 5,
                                       "coach_erreurs": coach_erreurs, "demandes_768": 80, "demandes_1024": 20},
                         "sse14": [{"plan_ms": 240., "premier_token_ms": 150., "complet_ms": 320., "tokens_prompt": 1000,
                                    "tokens_cache": 600}]*4,
                         "coach_ms": [900., 1100.],
                         "phase18": {"ages_sdk_ms": [age]*40, "plan_ms": [240.]*40, "cote": 768, "discret": False,
                                     "etat": "PLAYING", "bascules": 2}}
                episodes.append({"bras": bras, "jeu": jeu, "graine": graine, "refus_sdk": 0, "budget_s": 90,
                                 "stats": stats if bras == "18" else {"compteurs": {}},
                                 "score_local": {"normalized_bounds": [score, score]}})

    def bornes(jeux):
        return {"bornes": {bras: [sum(s[j] for j in jeux)/len(jeux)]*2 for bras, s in (("11c", temoin), ("18", candidat))}}

    comparaison = {"complet": True, "par_jeu": {j: bornes((j,)) for j in gpu18.JEUX18},
                   "moyenne_4_jeux": bornes(gpu18.JEUX18),
                   "moyenne_3_jeux_hors_offline": bornes(tuple(j for j in gpu18.JEUX18 if j != "off_line"))}
    return {"boot_s": 480., "ram_apres_gio": 104., "moteur": {"pics": {"ram_anon_gio": 55., "vram_gio": 85.}},
            "live": {"graines": list(gpu18.GRAINES18), "episodes": episodes, "comparaison": comparaison}}


def test_gates_report_the_quantised_sdk_age_and_the_targets():
    lent = gpu18.gates18(rapport18(age=400.))
    assert not lent["technique"]["age_sdk"] and not lent["succes"] and lent["mesures"]["age_sdk_ms"]["p50"] == 400.
    assert all(v for k, v in lent["technique"].items() if k != "age_sdk")
    assert lent["mesures"]["fraction_cache"] == .6 and lent["mesures"]["fraction_strictes"] == 1.
    assert lent["mesures"]["par_jeu"]["cavebots"][0]["demandes_par_cote"] == {576: 0, 768: 80, 1024: 20}
    rapide = gpu18.gates18(rapport18(age=200.))
    assert rapide["technique"]["age_sdk"] and rapide["competitif"]["moyenne_4_jeux"]
    assert rapide["jeux_au_moins_egaux"] == ["asteroid_capitalist", "blarglike", "off_line"]
    assert all(rapide["competitif"].values()) and rapide["succes"] and rapide["seuil_envoi"] is False
    faible = gpu18.gates18(rapport18(age=200., candidat={"asteroid_capitalist": .12, "blarglike": 0., "cavebots": .30,
                                                         "off_line": .8}))
    assert not any(faible["competitif"].values()) and not faible["succes"]
    assert not gpu18.gates18(rapport18(age=200., refus=1))["technique"]["refus"]
    assert not gpu18.gates18(rapport18(age=200., coach_erreurs=1))["technique"]["coach"]
    assert gpu18.CIBLES18["moyenne_4_jeux"] == .42 and gpu18.LIMITES18 == {"age_sdk_p50_ms": 320, "boot_s": 560,
                                                                         "ram_gio": 125, "vram_gio": 92}


def test_candidate_source_keeps_the_frozen_witness_and_library():
    codes = codes18()
    assert hashlib.sha256(codes["11c"].encode()).hexdigest() == REFERENCES13["11c"]
    assert codes["18"].rstrip().endswith("Agent = AgentPhase18") and "from agent." not in codes["18"]
    assert "AgentPhase17" not in codes["18"] and "autopilot" not in codes["18"].lower() and "inkling" not in codes["18"].lower()
    corps = "\n".join(aplatir15b(chemin, ("agent.", "evaluation.", "outils.")) for chemin in BLOCS_BANC18)
    compile(corps, "banc18.py", "exec")
    assert "__main__" not in corps and "def campagne18(" in corps and "def banc14(" in corps
