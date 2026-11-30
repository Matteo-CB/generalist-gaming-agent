"""Regression tests for the Phase 19 probe. None of them needs a GPU or a browser."""
import io
import json
import re
import sys
import threading
import types
from time import monotonic

import pytest
from PIL import Image, ImageDraw

pytest.importorskip("gga.protocol")
from gga.protocol import tools, validate

import evaluation.phase18_sonde as sonde18
import evaluation.phase19_sonde as sonde19
from notebooks.generer_phase19 import FIGES19, MOTEURS19, preparer_sonde19, reference19


@pytest.fixture(scope="module")
def ref():
    module = types.ModuleType("agent_ref19_test")
    sys.modules[module.__name__] = module
    exec(compile(reference19(), "agent_ref19_test.py", "exec"), module.__dict__)
    yield module
    sys.modules.pop(module.__name__, None)


def contexte(ref, controls="Use ArrowLeft, ArrowRight or Space. Click to interact."):
    return sonde18.contexte18({"controls": controls, "description": "Reach the exit.", "width": 640, "height": 400},
                              ref, tools)


def test_one_line_reply_keeps_only_legal_intents(ref):
    c = contexte(ref)
    assert sonde19.intentions19("ArrowLeft; Space\n", c) == ["ArrowLeft", "Space"]
    assert sonde19.intentions19("c500,250", c) == ["c500,250"]
    assert sonde19.intentions19(" wait ", c) == ["wait"]
    assert sonde19.intentions19("ArrowLeft; jump", c) is None
    assert sonde19.intentions19("", c) is None
    assert sonde19.intentions19("A;B;C;D;E", c) is None
    assert sonde19.intentions19("ArrowLeft;ArrowLeft;ArrowLeft;ArrowRight", c) == ["ArrowLeft"]*3


def test_one_line_request_has_no_schema_and_sixteen_tokens(ref):
    corps = sonde19.ligne_corps19(contexte(ref), "data:image/jpeg;base64,AA", 3, "m")
    assert "response_format" not in corps and corps["max_tokens"] == 16 and corps["stop"] == ["\n"]
    assert corps["messages"][0]["content"].startswith(sonde18.LIGNE18)
    assert corps["temperature"] == 0 and corps["chat_template_kwargs"] == {"enable_thinking": False}


def test_summary_counts_replies_under_the_grid_window():
    resume = sonde19.resume19([{"complet_ms": v} for v in (100., 120., 129.9, 130., 200.)]+[{"complet_ms": None}])
    assert resume["n"] == 5 and resume["sous_130ms"] == pytest.approx(.6) and resume["p50"] == 129.9


def test_best_size_is_the_fastest_and_ties_go_to_the_larger_image():
    lignes = {"448": {"complet_ms": {"p50": 120.}}, "576": {"complet_ms": {"p50": 120.}},
              "768": {"complet_ms": {"p50": 150.}}}
    assert sonde19.meilleure_cote19(lignes) == 576
    assert sonde19.meilleure_cote19({"448": {"complet_ms": {"p50": None}}}) == 576


def test_witness_engine_adds_public_flags_and_the_token_map(tmp_path, monkeypatch):
    monkeypatch.setattr(sonde18.SGLangSonde18, "_trace", lambda self, phase, message: None)
    carte = tmp_path/"input"/"pennyroyal-v253"/"hot_tokens_64k.pt"
    carte.parent.mkdir(parents=True)
    carte.write_bytes(b"x")
    serveur = sonde19.SGLangSonde19(MOTEURS19[0], delai=10)
    serveur.montages = tmp_path/"input"
    args = serveur._arguments(tmp_path/"venv", tmp_path, tmp_path/"draft")
    valeur = lambda drapeau: args[args.index(drapeau)+1]
    assert valeur("--max-running-requests") == "2" and valeur("--mem-fraction-static") == "0.94"
    assert args[args.index("--cuda-graph-bs-decode")+1:args.index("--cuda-graph-bs-decode")+3] == ["1", "2"]
    assert "--disable-flashinfer-autotune" not in args
    assert valeur("--speculative-accept-threshold-single") == "1.0" and valeur("--warmups") == "structured_output"
    assert valeur("--speculative-token-map") == str(carte) and serveur.jetons19 == "hot_tokens_64k.pt"
    assert valeur("--quantization") == "auto-round" and valeur("--speculative-algorithm") == "NEXTN"
    sans = sonde19.SGLangSonde19(MOTEURS19[0], delai=10)
    sans.montages = tmp_path/"vide"
    assert "--speculative-token-map" not in sans._arguments(tmp_path/"venv", tmp_path, tmp_path/"draft")


def test_challenger_engine_serves_the_pruned_checkpoint_with_its_own_head(tmp_path, monkeypatch):
    monkeypatch.setattr(sonde18.SGLangSonde18, "_trace", lambda self, phase, message: None)
    serveur = sonde19.SGLangSonde19(MOTEURS19[1], delai=10)
    serveur.montages = tmp_path
    (tmp_path/"pennyroyal-v312").mkdir()
    (tmp_path/"pennyroyal-v312"/"flash-next-64k.pt").write_bytes(b"x")
    args = serveur._arguments(tmp_path/"venv", tmp_path, sonde18.NATIF18)
    assert args[args.index("--quantization")+1] == "modelopt_fp4"
    assert "--speculative-draft-model-path" not in args and "NEXTN" in args
    assert args[args.index("--speculative-token-map")+1].endswith("flash-next-64k.pt")


def test_notebook_is_private_offline_and_keeps_the_frozen_files(tmp_path):
    source = tmp_path/"source"
    source.mkdir()
    cellules = [{"id": i, "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "x=1"}
                for i in ("gga-setup", "gga-phase13-chromium")]
    (source/"ref.ipynb").write_text(json.dumps({"cells": cellules, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    (source/"kernel-metadata.json").write_text(json.dumps({
        "id": "x/y", "id_no": 1, "code_file": "ref.ipynb", "machine_shape": "NvidiaRtxPro6000", "is_private": False,
        "enable_internet": True, "competition_sources": ["generalist-gaming-agent"]}))
    empreintes = preparer_sonde19(source, tmp_path/"sortie", "abc1234")
    meta = json.loads((tmp_path/"sortie"/"kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_internet"] and "id_no" not in meta
    assert meta["id"] == "matteobiyikli/gga-phase19-sonde" and meta["kernel_sources"] == []
    assert "driessmit1/qwen3-8-flash-next-nvfp4-arc2-reap307/PyTorch/nvfp4/1" in meta["model_sources"]
    notebook = json.loads((tmp_path/"sortie"/"gga-phase19-sonde.ipynb").read_text())
    assert [c["id"] for c in notebook["cells"]] == ["phase19-chrono", "gga-setup", "gga-phase13-chromium",
                                                     "gga-phase19-sonde"]
    cellule = notebook["cells"][-1]["source"]
    assert "from evaluation." not in cellule and "from outils." not in cellule and "kaggle competitions" not in cellule
    assert "class SGLangSonde19(SGLangSonde18)" in cellule and "sonder19(" in cellule
    assert set(empreintes["figes"]) == set(FIGES19) and empreintes["revision"] == "abc1234"


class JeuFactice19:
    """A coloured body moved by the arrow keys over a fixed wall, one frame per grid point."""
    recus = []

    def __init__(self, jeu):
        self.jeu, self.t, self.frame, self.x, self.fin = jeu, 0., 0, 300, False

    def initialize(self, config):
        self.limite = 60*config["minutes"]

    def is_terminal(self):
        return self.fin or self.t >= self.limite

    def image(self):
        vue = Image.new("RGB", (640, 400), (10, 12, 20))
        dessin = ImageDraw.Draw(vue)
        dessin.rectangle((40, 300, 600, 330), fill=(200, 200, 40))
        dessin.rectangle((self.x, 200, self.x+30, 230), fill=(220, 40, 40))
        tampon = io.BytesIO()
        vue.save(tampon, format="JPEG", quality=90)
        return tampon.getvalue()

    def get_observation(self):
        self.t += .2
        self.frame += 4
        info = {"width": 640, "height": 400, "remaining_s": self.limite-self.t, "description": "Reach the exit.",
                "controls": "Use ArrowLeft, ArrowRight or Space. Click to interact."}
        return types.SimpleNamespace(image=self.image(), elapsed_s=self.t, info=info, program_left_s=0., frame=self.frame)

    def handle_tool(self, outil, params):
        JeuFactice19.recus.append((self.jeu, outil))
        if outil != "skip":
            validate(outil, params, 640, 400)
        cles = [s.get("keys", ()) for s in params.get("steps", ())] if outil == "sequence" else [[params.get("key")]]
        for touches in cles:
            self.x += 12*("ArrowRight" in touches)-12*("ArrowLeft" in touches)
        self.x = min(560, max(40, self.x))
        return {"ok": True, "frame": self.frame+4}

    def stop(self):
        self.fin = True


def serveur19():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    demandes = []

    class Reponse(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            corps = b"sglang:cache_hit_rate 0.5\n"
            self.send_response(200)
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_POST(self):
            demande = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            schema = (demande.get("response_format") or {}).get("json_schema", {}).get("name")
            demandes.append(schema or ("ligne" if demande.get("stream") else "libre"))
            texte = {"point": '{"x":500,"y":500}', "code": '{"code":"AAAAA"}',
                     "scene": '{"state":"MENU","texts":["PLAY"],"player":"none"}',
                     "bounded_controller": '{"mode":"vlm_only","reason":"menu screen"}',
                     None: "ArrowRight; Space" if demande.get("stream") else "ok"}[schema]
            usage = {"prompt_tokens": 800, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 400}}
            if demande.get("stream"):
                corps = b"".join(b"data: "+json.dumps({"choices": [{"delta": {"content": m}, "finish_reason":
                                 "stop" if i else None}]}).encode()+b"\n\n" for i, m in enumerate((texte[:5], texte[5:])))
                corps += b"data: "+json.dumps({"choices": [], "usage": usage}).encode()+b"\n\ndata: [DONE]\n\n"
            else:
                corps = json.dumps({"choices": [{"message": {"content": texte}, "finish_reason": "stop"}],
                                    "usage": usage}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Reponse)
    http.demandes = demandes
    return http


def lancer19(tmp_path, monkeypatch, ref, demarrage_s):
    http = serveur19()
    threading.Thread(target=http.serve_forever, daemon=True).start()
    liberes = []

    def demarrer(self):
        self.PORT, self.demarrage_s, self.mode_actif, self.ram13 = http.server_address[1], demarrage_s, "mtp", {}
        return self

    monkeypatch.setattr(sonde19.SGLangSonde19, "demarrer", demarrer)
    monkeypatch.setattr(sonde19.SGLangSonde19, "liberer18", lambda self: liberes.append(self.config18["nom"]))
    monkeypatch.setattr(sonde19.SGLangSonde19, "aide18", lambda self, sortie: None)
    JeuFactice19.recus = []
    try:
        etat = sonde19.sonder19([MOTEURS19[0], MOTEURS19[1]], ref, tools, JeuFactice19, ["alpha", "beta"], tmp_path,
                                monotonic(), duree_boucle_s=3.)
    finally:
        http.shutdown()
    return etat, liberes, http.demandes


def test_full_probe_runs_every_measure_against_doubles(tmp_path, monkeypatch, ref):
    etat, liberes, demandes = lancer19(tmp_path, monkeypatch, ref, 480.)
    assert liberes == [m["nom"] for m in MOTEURS19]
    assert len(etat["captures"]) == 6 and min(etat["rejeux"].values()) >= 90
    ecrit = json.loads((tmp_path/"phase19-sonde.json").read_text(encoding="utf8"))
    assert ecrit["moteurs"].keys() == etat["moteurs"].keys()
    for nom, bilan in etat["moteurs"].items():
        assert "erreur" not in bilan, (nom, bilan.get("erreur"))
        assert bilan["mesures"] == list(sonde19.MESURES19)
        for cote in ("448", "576", "768"):
            ligne = bilan["ligne"][cote]
            assert ligne["complet_ms"]["n"] == 12 and ligne["legales"] == 1. and ligne["fraction_cache"] == .5
        assert bilan["ligne18"]["768"]["complet_ms"]["n"] == 6
        synthese = bilan["synthese"]
        assert set(synthese["jeux"]) == {"alpha", "beta"}
        for jeu in synthese["jeux"].values():
            assert "erreur" not in jeu, jeu
            assert jeu["valide"] is False and jeu["observations"] >= 90
            if jeu["requetes"]:
                assert jeu["essais"][0]["mode"] == "vlm_only" and jeu["ecriture_ms"] > 0
        assert synthese["acteur_pendant"]["complet_ms"]["n"] >= 1 and not synthese["acteur_pendant"]["erreurs"]
        for boucle in bilan["boucle"].values():
            assert boucle["age_sdk_ms"]["p50"] == 200. and boucle["age_200ms"] == 1.
            for jeu in boucle["jeux"].values():
                assert jeu["refus"] == 0 and jeu["legales"] == 1. and jeu["decisions"] >= 10
        assert bilan["qualite"]["par_cote"]["768"]["localisation_ecart"]["n"] == 6
    assert "bounded_controller" in demandes, "the architect was never asked for a controller"
    assert {outil for _, outil in JeuFactice19.recus} <= {"press_key", "click", "sequence", "skip"}
    assert any(outil == "sequence" for _, outil in JeuFactice19.recus)


def test_slow_challenger_boot_runs_only_the_reduced_measures(tmp_path, monkeypatch, ref):
    etat, _, _ = lancer19(tmp_path, monkeypatch, ref, 700.)
    temoin, challenger = (etat["moteurs"][m["nom"]] for m in MOTEURS19)
    assert temoin["mesures"] == list(sonde19.MESURES19) and "synthese" in temoin
    assert challenger["mesures"] == list(sonde19.MESURES_REDUITES19)
    assert "synthese" not in challenger and "boucle" not in challenger and "qualite" in challenger


def test_no_public_game_identifier_in_phase19_sources():
    from notebooks.generer_phase11 import RACINE11
    for chemin in ("evaluation/phase19_sonde.py", "notebooks/generer_phase19.py"):
        texte = (RACINE11/chemin).read_text(encoding="utf8").lower()
        assert not re.search(r"asteroid|blarglike|cavebots|off_line|offline_line", texte), chemin
