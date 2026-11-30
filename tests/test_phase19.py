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


# --------------------------------------------------------------------------- agent

import numpy as np
from gga.protocol import Observation

import agent.phase19 as phase19
from agent.perception19 import Mouvement19, gris19, ressemblance19
from agent.phase19 import AgentPhase19, Architecte19, Sandbox19, lignes_vers_source19
from agent.sandbox16 import SandboxError16
from tests.test_phase18 import CLAVIER, H, L, Acteur, Horloge, Monde, scene


class Monde19(Monde):
    def __init__(self, backend, controles=CLAVIER, regle=None, **options):
        super().__init__(backend, controles, regle, **options)
        self.agent.fermer18()
        self.agent = AgentPhase19(backend)
        self.agent.attente_sync18 = options.get("attente", 60.)
        self.agent.horloge18 = Horloge(options.get("latence", .25))


@pytest.fixture
def monde19():
    crees = []

    def fabriquer(*args, **options):
        crees.append(Monde19(*args, **options))
        return crees[-1]

    yield fabriquer
    for m in crees:
        m.agent.fermer18()


class ArchitecteFactice:
    """Controller author double: a bounded policy that alternates two legal keys, anchored on the moving body."""

    def __init__(self, source=None):
        self.source = source or ("def step(frame, api, mem):\n    if int(frame['time']*5) % 2 == 0:\n"
                                 "        return 'ArrowRight'\n    return 'ArrowLeft'")
        self.appels, self.journal = 0, []

    def prepare(self, images, clusters, cap, ops, brief, scene_, geom):
        meilleur = max((c for c in clusters if not c.in_hud), key=lambda c: c.causal_motion)

        def proposer(diagnostic, precedent):
            self.appels += 1
            self.journal.append({"ms": 12.})
            return json.dumps({"mode": "python", "avatar_id": meilleur.identifiant, "source": self.source})
        return proposer


def jusqua(m, condition, limite):
    while not condition() and m.t < limite:
        m.pas(1)
        if m.agent.futur19 is not None:
            m.agent.futur19[1].result(timeout=60)
    return condition()


def test_lines_schema_and_instruction_replace_the_single_source_string():
    schema = Architecte19("http://x", None).controller_schema({"oneOf": [
        {"type": "object", "properties": {"mode": {"const": "python"}, "avatar_id": {"enum": ["C1"]},
                                          "source": {"type": "string"}}, "required": ["mode", "avatar_id", "source"]}]})
    option = [o for o in schema["oneOf"] if "mode" in o.get("properties", {}) and "lines" in o["properties"]][0]
    assert list(option["properties"]) == ["mode", "avatar_id", "lines"] and option["required"][-1] == "lines"
    assert option["properties"]["lines"]["items"]["type"] == "string"
    assert phase19.SOURCE19 in ("For a new policy return mode python, avatar_id and source containing def step(frame, "
                                "api, mem). Return one intent")
    texte = lignes_vers_source19(json.dumps({"mode": "python", "avatar_id": "C1",
                                             "lines": ["def step(frame, api, mem):", "    return 'wait'"]}))
    assert json.loads(texte)["source"] == "def step(frame, api, mem):\n    return 'wait'"
    assert lignes_vers_source19('{"mode":"vlm_only","reason":"menu"}') == '{"mode":"vlm_only","reason":"menu"}'
    assert lignes_vers_source19("not json") == "not json"


def test_syntax_diagnostic_names_the_line():
    with pytest.raises(SandboxError16, match="line 1"):
        Sandbox19("def step(frame, api, mem):    x = 1    return x")
    assert Sandbox19("def step(frame, api, mem):\n    return 'wait'").source.endswith("'wait'")


def test_architect_request_sends_the_125b_body_and_returns_a_source(monkeypatch):
    envoyes = []

    class Ouvreur:
        def open(self, requete, timeout):
            envoyes.append((json.loads(requete.data), timeout))
            corps = json.dumps({"choices": [{"message": {"content": json.dumps(
                {"mode": "python", "avatar_id": "C2", "lines": ["def step(frame, api, mem):", "    return 'w'"]})},
                "finish_reason": "stop"}], "usage": {"completion_tokens": 30}}).encode()
            return io.BytesIO(corps)

    a = Architecte19("http://127.0.0.1:1/v1/chat/completions", Ouvreur())
    sortie = json.loads(a.request("x", [], 64, {"type": "object"}))
    assert sortie["source"] == "def step(frame, api, mem):\n    return 'w'"
    corps, delai = envoyes[0]
    assert corps["model"] == "phase11-qwen" and corps["chat_template_kwargs"] == {"enable_thinking": False}
    assert corps["response_format"]["json_schema"]["strict"] and delai == 20.
    assert a.journal[0]["jetons"] == 30 and a.journal[0]["ms"] >= 0


def test_motion_cue_reports_position_and_velocity_on_the_grid():
    suivi = Mouvement19()
    for i, x in enumerate((100, 140, 180)):
        image = Image.new("RGB", (800, 500), (10, 10, 10))
        image.paste((250, 250, 40), (x, 200, x+60, 260))
        suivi.observer(image, .2*i)
    texte = suivi.texte()
    assert texte.startswith("MOTION: (") and "v=+" in texte
    assert all(o["vx"] is None or o["vx"] > 0 for o in suivi.objets)
    a = gris19(Image.new("RGB", (800, 500), (10, 10, 10)))
    assert ressemblance19(a, a) == 1. and ressemblance19(a, None) == 0.


def test_phase19_keeps_the_synchronous_actor_and_adds_the_motion_line(monde19):
    backend = Acteur()
    m = monde19(backend).pas(14)
    stats = m.agent.statistiques
    assert stats["demandes"] == stats["plans_synchrones18"] >= 3 and stats["refus"] == 0
    assert any("MOTION: (" in appel["dyn"] for appel in backend.appels)
    assert max(m.agent.ages_application_sdk_ms) <= 200.001 and m.x > 100


def test_written_controller_takes_over_then_hands_back_on_failure(monde19):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde19(backend, regle=Monde.continu)
    auteur = ArchitecteFactice()
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: m.agent.pilote19 is not None, 40), list(m.agent.essais19)
    stats = m.agent.statistiques
    assert stats["syntheses19"] == 1 and stats["pilotes_valides19"] == 1 and auteur.appels >= 1
    avant = len(backend.appels)
    m.pas(10)
    assert stats["pilote_decisions19"] >= 8 and len(backend.appels) == avant
    assert {a.meta["phase"] for _, a in m.actions[-10:]} <= {"pilote19", "pilote19_continuite"}
    m.agent.pilote19.profile = (m.agent.pilote19.profile[0], Sandbox19("def step(frame, api, mem):\n    return 7"))
    m.pas(2)
    assert m.agent.pilote19 is None and stats["rendus19"] == 1 and m.agent.raisons19
    m.pas(4)
    assert len(backend.appels) > avant


def test_coach_yields_its_slot_to_a_synthesis(monde19):
    m = monde19(Acteur(), regle=Monde.continu).pas(3)
    m.agent.futur19 = (m.agent.index_partie, types.SimpleNamespace(done=lambda: False))
    m.agent.prochain_coach = m.agent.dernier_coach = -99.
    avant = m.agent.statistiques["coach_demandes"]
    m.agent._coach18(None, 50., 0.)
    assert m.agent.statistiques["coach_demandes"] == avant


def test_short_controller_life_is_withdrawn_and_long_one_kept(monde19):
    agent = monde19(Acteur()).pas(2).agent
    agent.vies_acteur19 = [40., 60.]
    agent.pilote19, agent.pilote_vie19, agent.debut_vie19 = object(), True, 10.
    agent._fin_vie19(30.)
    assert agent.pilote19 is None and agent.statistiques["retraits19"] == 1 and agent.bloque19 == 60.
    agent.pilote19, agent.pilote_vie19, agent.debut_vie19 = object(), True, 10.
    agent._fin_vie19(90.)
    assert agent.pilote19 is not None and agent.vies_pilote19 == [20., 80.]
    agent.pilote_vie19, agent.debut_vie19 = False, 90.
    agent._fin_vie19(100.)
    assert agent.vies_acteur19[-1] == 10. and agent.autopsie19 == 10.


def test_autopsy_and_lives_reach_the_coach_after_a_death(monde19):
    backend = Acteur(coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde19(backend, regle=Monde.piste).pas(10)
    agent = m.agent
    agent.vies_acteur19, agent.autopsie19 = [22.], 22.
    agent.prochain_coach = agent.dernier_coach = -99.
    agent.coach_venir = None
    m.pas(3)
    if agent.coach_venir is not None:
        agent.coach_venir[2].result(timeout=10)
    assert agent.statistiques["autopsies19"] == 1 and agent.autopsie19 is None
    texte = backend.appels_coach[-1]["dyn"]
    assert "AUTOPSY: a life just ended after 22 s" in texte and "Lives so far (seconds each): [22]" in texte


def test_a_game_that_opens_in_play_is_never_read_as_its_own_title(monde19):
    m = monde19(Acteur(plans=[["ArrowRight"]]), regle=Monde.piste).pas(80)
    assert not m.agent.quittee19 and m.agent.statistiques["retour_ouverture19"] == 0


def test_return_to_the_opening_screen_is_read_as_a_menu(monde19):
    m = monde19(Acteur(plans=[["ArrowUp"]]), regle=lambda *a: None)
    m.pas(2)
    m.agent.etat_semantique, m.agent.joue19 = "PLAYING", True
    m.fond = (200, 40, 40)
    m.pas(42)
    assert m.agent.quittee19 and m.agent.statistiques["retour_ouverture19"] == 0
    m.fond = (12, 14, 24)
    assert jusqua(m, lambda: m.agent.statistiques["retour_ouverture19"] >= 1, 20)
    assert m.agent.etat_semantique == "MENU" and m.agent._fixe18(m.t)


def test_start_is_not_confirmed_on_a_static_second_screen(monde19):
    agent = monde19(Acteur()).pas(2).agent
    avant = Image.new("L", (64, 40), 10)
    apres = Image.new("L", (64, 40), 200)
    agent.transition18 = (("Enter",), 1., avant, False)
    agent.derniere_activite18 = 0.
    for i, t in enumerate((1.2, 1.6, 2.0, 2.6)):
        agent._suivre18(types.SimpleNamespace(last_action={}, held={}, program_left_s=0.), t, 0., apres)
    assert agent.start_macro18 is None and agent.statistiques["depart_sans_mouvement19"] == 1
    agent.transition18 = (("Enter",), 3., avant, False)
    for t, d in ((3.2, 0.), (3.6, .02), (4.0, .02), (4.6, .02)):
        agent._suivre18(types.SimpleNamespace(last_action={}, held={}, program_left_s=0.), t, d, apres)
    assert agent.start_macro18 == ("Enter",) and agent.etat_semantique == "PLAYING"


# --------------------------------------------------------------------------- bench and notebooks

import evaluation.phase19_gpu as gpu19
from notebooks.generer_phase19 import MODULES19, code19, codes19, preparer19


def episode19(bras, jeu, graine, norm, brut, etats):
    return {"bras": bras, "jeu": jeu, "graine": graine, "score_local": {"raw": brut, "normalized": norm,
            "normalized_bounds": [norm, norm], "metric": "points"},
            "stats": {"compteurs": {"reponses": 10, "macros_strictes": 10, "coach_reponses": 2, "pilote_decisions19": 5,
                                    "pilotes_valides19": 1, "rendus19": 1},
                      "etats_banc19": etats, "phase18": {"ages_sdk_ms": [400.]*4}, "phase19": {"raisons": ["stagne"]}}}


def test_gates_report_raw_scores_blocked_time_and_the_rupture():
    jeux = gpu19.JEUX18
    episodes = [episode19(b, j, g, .5 if b == "19" else .3, 900 if b == "19" else 700,
                          {"PLAYING": 8, "MENU": 2}) for b in ("11c", "19") for j in jeux for g in gpu19.GRAINES19]
    episodes[-1]["score_local"]["normalized"] = 1.
    par_jeu = {j: {"bornes": {"11c": [.3, .3], "19": [1. if j == "off_line" else .5]*2}} for j in jeux}
    rapport = {"boot_s": 600., "moteur": {"pics": {"ram_anon_gio": 55., "vram_gio": 89.}},
               "live": {"graines": list(gpu19.GRAINES19), "episodes": episodes,
                        "comparaison": {"complet": True, "par_jeu": par_jeu,
                                        "moyenne_4_jeux": {"bornes": {"11c": [.3, .3], "19": [.62, .62]}}}}}
    seuils = gpu19.gates19(rapport)
    assert seuils["technique"]["boot"] is False and seuils["competitif"]["trois_jeux_sur_quatre"]
    assert seuils["rupture"]["controleur_joue"] and not seuils["rupture"]["age_sdk_200ms"]
    assert seuils["succes"] is False and seuils["seuil_envoi"] is False
    brut = seuils["bruts"]["19"]["off_line"][0]
    assert brut["brut"] == 900 and brut["bloque"] == pytest.approx(.2)
    assert seuils["mesures"]["phase19"]["pilote_decisions19"] == 5*len(jeux)*len(gpu19.GRAINES19)
    rapport["boot_s"] = 500.
    assert gpu19.gates19(rapport)["succes"] is True


def test_candidate_code_is_the_17c_library_then_phase18_then_phase19():
    code = code19()
    assert code.index("class Architecte17C") < code.index("class AgentPhase18") < code.index("class AgentPhase19")
    assert code.rstrip().endswith("Agent = AgentPhase19") and "from agent." not in code
    assert MODULES19[-2:] == ("perception19", "phase19")
    assert set(codes19()) == {"11c", "19"}


def test_bench_notebook_is_private_offline_and_keeps_the_witness(tmp_path):
    source = tmp_path/"source"
    source.mkdir()
    cellules = [{"id": i, "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "x=1"}
                for i in ("gga-setup", "gga-phase13-chromium")]
    (source/"ref.ipynb").write_text(json.dumps({"cells": cellules, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    (source/"kernel-metadata.json").write_text(json.dumps({
        "id": "x/y", "code_file": "ref.ipynb", "machine_shape": "NvidiaRtxPro6000",
        "competition_sources": ["generalist-gaming-agent"]}))
    empreintes = preparer19(source, tmp_path/"banc", "abc", "banc")
    meta = json.loads((tmp_path/"banc"/"kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_internet"] and meta["id"] == "matteobiyikli/gga-phase19-banc"
    assert set(empreintes["bras"]) == {"11c", "19"} and empreintes["moteur"] == MOTEURS19[0]["nom"]
    cellule = json.loads((tmp_path/"banc"/"gga-phase19-banc.ipynb").read_text())["cells"][-1]["source"]
    assert "campagne19(" in cellule and "from evaluation." not in cellule and "competitions submit" not in cellule
    compile(cellule, "banc19.py", "exec")
    qualif = preparer19(source, tmp_path/"q", "abc", "qualification")
    assert qualif["nature"] == "qualification"


def test_no_public_game_branch_in_the_phase19_agent():
    from notebooks.generer_phase11 import RACINE11
    for chemin in ("agent/phase19.py", "agent/perception19.py", "evaluation/phase19_gpu.py"):
        texte = (RACINE11/chemin).read_text(encoding="utf8").lower()
        if chemin.startswith("agent/"):
            assert not re.search(r"asteroid|blarglike|cavebots|off_line|game_id", texte), chemin


# --------------------------------------------------------------------------- cycle 2

def test_missing_step_header_is_added_to_real_cycle1_bodies():
    indente = ["    pos = api.find_template()", "    if pos is None:", "        return 'continue'",
               "    return 'ArrowRight'"]
    colonne = ["key = api.grid_bfs(['C8'], ['C0', 'C1'])", "return key if key else 'continue'"]
    for lignes in (indente, colonne):
        source = json.loads(lignes_vers_source19(json.dumps({"mode": "python", "avatar_id": "C4", "lines": lignes})))
        assert source["source"].startswith("def step(frame, api, mem):\n    ")
        Sandbox19(source["source"])
    complet = ["def step(frame, api, mem):", "    return 'wait'"]
    assert phase19.entete19("\n".join(complet)) == "\n".join(complet)


def test_flicker_between_verdicts_is_not_a_life(monde19):
    agent = monde19(Acteur()).pas(2).agent
    agent.debut_vie19 = 10.
    agent._fin_vie19(11.)
    assert agent.vies_acteur19 == [] and agent.statistiques["vies_breves19"] == 1 and agent.autopsie19 is None


def test_game_over_without_start_input_restarts_with_the_brief_key(monde19):
    backend = Acteur(plans=[["ArrowUp"]], see="GAME OVER screen", coach="STATE: GAME_OVER\nSTRATEGY: restart")
    m = monde19(backend, controles="Use ArrowUp to jump. Press Enter to restart.", regle=lambda *a: None)
    assert jusqua(m, lambda: m.agent.statistiques["relances_fin19"] >= 1, 30)
    assert m.agent.start_macro18 is None and m.agent.relance13b == ("Enter",)
    touches = [p["keys"] for _, a in m.emises() for p in a.params.get("steps", ())]
    assert ["Enter"] in touches
    premiere = next(t for t, a in m.emises() if any(p.get("keys") == ["Enter"] for p in a.params.get("steps", ())))
    assert premiere < 20.


# --------------------------------------------------------------------------- cycle 3

def grappe(ident, mouvement, hud=False):
    return types.SimpleNamespace(identifiant=ident, causal_motion=mouvement, in_hud=hud)


def test_controller_is_anchored_on_the_most_causal_body_only_when_the_choice_barely_moved():
    grappes = [grappe("C0", .02), grappe("C1", .40), grappe("C2", .30), grappe("C3", .9, hud=True)]
    journal = []
    reponse = lambda ident: json.dumps({"mode": "python", "avatar_id": ident, "source": "def step(frame, api, mem):\n    return 'wait'"})
    assert json.loads(phase19.reancrer19(reponse("C0"), grappes, {}, journal))["avatar_id"] == "C1"
    assert json.loads(phase19.reancrer19(reponse("C3"), grappes, {}, journal))["avatar_id"] == "C1"
    assert journal == [{"reancre": "C0->C1", "ms": 0.}, {"reancre": "C3->C1", "ms": 0.}]
    assert phase19.reancrer19(reponse("C2"), grappes, {}, journal) == reponse("C2")
    assert phase19.reancrer19(reponse("C0"), grappes, {"camera_centered": True}, journal) == reponse("C0")
    calme = [grappe("C0", .02), grappe("C1", .05)]
    assert phase19.reancrer19(reponse("C0"), calme, {}, journal) == reponse("C0")
    abstention = '{"mode":"vlm_only","reason":"menu"}'
    assert phase19.reancrer19(abstention, grappes, {}, journal) == abstention and len(journal) == 2


def test_architect_prepare_wraps_the_proposal_with_the_anchor_rule(monkeypatch):
    grappes = [grappe("C0", .01), grappe("C1", .5)]
    monkeypatch.setattr(phase19.Architecte17C, "prepare",
                        lambda self, *a: (lambda d, p: json.dumps({"mode": "python", "avatar_id": "C0", "source": "x"})))
    a = Architecte19("http://x", None)
    proposer = a.prepare([], grappes, None, {}, "brief", {}, None)
    assert json.loads(proposer("", ""))["avatar_id"] == "C1" and a.journal[-1]["reancre"] == "C0->C1"
