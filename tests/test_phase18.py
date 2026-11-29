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
