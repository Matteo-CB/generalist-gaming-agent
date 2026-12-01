"""Tests of the Phase 20 notebooks and campaign report. No GPU, no browser, no network."""
import ast
import json
from pathlib import Path

import pytest

pytest.importorskip("gga.protocol")
import notebooks.generer_phase20 as g20
from evaluation.phase20_gpu import BRAS20, LIMITES20, bilan20

SOURCE = Path.home()/"Generalist-Gaming-Agent"/"travail-phase19"/"phase19-banc-v1"
avec_source = pytest.mark.skipif(not (SOURCE/"kernel-metadata.json").is_file(), reason="notebook source absent")


def test_a20_engine_keeps_the_witness_autotune_flag():
    assert g20.MOTEUR_A20["retirer"] == []
    a19 = g20.MOTEURS19[0]
    assert {k: v for k, v in g20.MOTEUR_A20.items() if k not in ("nom", "retirer")} == \
        {k: v for k, v in a19.items() if k not in ("nom", "retirer")}
    assert a19["retirer"] == ["--disable-flashinfer-autotune"]


def test_prefetch_reads_only_indexed_shards_then_loose_ones(tmp_path):
    modele, autre = tmp_path/"modele", tmp_path/"brouillon"
    modele.mkdir()
    autre.mkdir()
    for i in range(4):
        (modele/f"model-{i}.safetensors").write_bytes(bytes(1000+i))
    (modele/"model-orphelin.safetensors").write_bytes(bytes(7))
    (modele/"model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {f"w{i}": f"model-{i % 3}.safetensors" for i in range(9)}}))
    (autre/"draft.safetensors").write_bytes(bytes(50))
    (modele/"config.json").write_text("{}")
    espace = {}
    exec(compile(g20.PRECHAUFFE20.replace("etat_prechauffe20 = prechauffer20()", ""), "prechauffe", "exec"), espace)
    etat = espace["prechauffer20"](str(tmp_path), ouvriers=3, bloc=64)
    import time
    debut = time.monotonic()
    while etat["fin"] is None and time.monotonic()-debut < 10:
        time.sleep(.01)
    assert etat["fichiers"] == 4 and etat["erreurs"] == 0
    assert etat["octets"] == 1000+1001+1002+50


@avec_source
def test_candidate_qualification_notebook_serves_only_the_given_source(tmp_path):
    code = "class Agent:\n    pass\n"
    e = g20.preparer_qualification_agent20(SOURCE, tmp_path, "test", code, racine=Path.cwd())
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    nb = json.loads((tmp_path/meta["code_file"]).read_text())
    assert [c["id"] for c in nb["cells"]] == ["phase19-chrono", "phase20-prechauffe", "gga-setup", "gga-phase19"]
    assert e["bras"] == {"20": g20.empreinte20(code)}
    appel = "import base64, hashlib, zlib\n"+nb["cells"][-1]["source"].rpartition("import base64, hashlib, zlib\n")[2]
    assert appel.count("campagne19(") == 1 and "phase='20'" in appel and "'qualification'" in appel
    vu = {}
    espace = {"campagne19": lambda *a, **k: vu.update(a=a, k=k), "Path": Path, "debut19": 0.}
    exec(compile(appel, "appel", "exec"), espace)
    assert vu["a"][2] == {"20": code} and vu["a"][1] == e["bras"] and vu["k"] == {"phase": "20"}
    assert vu["a"][5] == "qualification"


@avec_source
def test_qualification_notebook_inserts_the_prefetch_before_setup(tmp_path):
    e = g20.preparer_qualification20(SOURCE, tmp_path, "test", racine=Path.cwd())
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    nb = json.loads((tmp_path/meta["code_file"]).read_text())
    ids = [c["id"] for c in nb["cells"]]
    assert ids == ["phase19-chrono", "phase20-prechauffe", "gga-setup", "gga-phase19"]
    assert e["moteur"] == g20.MOTEUR_A20["nom"] and e["prechauffe"]
    assert meta["is_private"] and not meta["enable_internet"]
    principal = nb["cells"][-1]["source"]
    assert "'qualification'" in principal and "A20-w4a16" in principal
    for c in nb["cells"]:
        compile(c["source"], c["id"], "exec")


@avec_source
def test_bench_notebook_embeds_games_arms_and_engine(tmp_path):
    codes = {"11c": "class Agent:\n    pass\n", "p19c1": "class Agent:\n    x = 1\n", "p19c3": "class Agent:\n    x = 3\n"}
    e = g20.preparer_banc20(SOURCE, tmp_path, "test", "inedits", codes)
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    nb = json.loads((tmp_path/meta["code_file"]).read_text())
    ids = [c["id"] for c in nb["cells"]]
    assert ids == ["phase20-chrono", "phase20-prechauffe", "gga-setup", "gga-phase13-chromium", "phase20-jeux",
                   "gga-phase20"]
    assert meta["id"] == "matteobiyikli/gga-phase20-inedits" and meta["machine_shape"] == "NvidiaRtxPro6000"
    assert not meta["enable_internet"] and set(g20.NAVIGATEUR18) <= set(meta["dataset_sources"])
    assert set(e["bras"]) == set(codes) and len(e["jeux_banc20"]) == 16
    principal = nb["cells"][-1]["source"]
    assert "campagne20(" in principal and "'inedits'" in principal and "bras=('11c', 'p19c1', 'p19c3')" in principal
    assert "def score_ep20" in principal and "def campagne20" in principal
    arbre = ast.parse(principal)
    assert not any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith(("agent.", "evaluation.", "outils."))
                   for n in arbre.body)
    espace = {}
    exec(compile(nb["cells"][4]["source"].replace("/kaggle/working", str(tmp_path/"kw")), "jeux", "exec"), espace)
    assert (tmp_path/"kw"/"jeux_banc20"/"inverse20"/"jeu.js").is_file()


@avec_source
def test_smoke_notebook_is_cpu_only_and_plays_every_new_game(tmp_path):
    e = g20.preparer_fumee20(SOURCE, tmp_path, secondes=20)
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    nb = json.loads((tmp_path/meta["code_file"]).read_text())
    assert not meta["enable_gpu"] and "machine_shape" not in meta and meta["model_sources"] == []
    assert e["secondes"] == 20
    principal = nb["cells"][-1]["source"]
    assert "for jeu20 in JEUX_INEDITS20" in principal and "secondes=20" in principal
    espace = {}
    exec(compile(g20.AGENT_FUMEE20, "fumee", "exec"), espace)

    class Obs:
        info = {"width": 1600, "height": 1000}

    agent = espace["Agent"]()
    from gga.protocol import tools, validate
    outils = tools(1600, 1000)
    for _ in range(200):
        a = agent.step(Obs(), outils)
        assert a.tool in {t.name for t in outils}
        validate(a.tool, a.params, 1600, 1000)


def test_reference_revisions_are_pinned():
    assert set(g20.REVISIONS20) == {"p19c1", "p19c3"}
    assert g20.REVISIONS20["p19c1"][0] == "38365df" and g20.REVISIONS20["p19c3"][0] == "476c06d"
    assert all(len(h) == 64 for _, h in g20.REVISIONS20.values())
    assert g20.BLOCS_BANC20[-2:] == ("evaluation/banc_elargi20.py", "evaluation/phase20_gpu.py")


def test_bilan_reports_boot_limits_and_never_allows_sending():
    ep = {"bras": "11c", "jeu": "tir20", "graine": 1, "budget_s": 180, "dernier_t_s": 180,
          "score_local": {"normalized_bounds": [.1, .1], "raw_bounds": [50, 50]}}
    rapport = {"boot_s": 600, "moteur": {"pics": {"vram_gio": 88}},
               "live": {"plan": [["tir20", 1, 180]],
                        "episodes": [ep, {**ep, "bras": "p19c1"}, {**ep, "bras": "p19c3"}]}}
    b = bilan20(rapport)
    assert b["technique"] == {"boot": False, "boot_dur": True, "vram": True, "episodes_sans_erreur": True}
    assert b["seuil_envoi"] is False and set(b["mesures"]) == set(BRAS20)
    assert LIMITES20["boot_dur_s"] == 900 and b["comparaison"]["complet"]


def test_b20_engine_drops_the_mtp_head_only():
    b19 = g20.MOTEURS19[1]
    assert "arguments_mtp" in b19 and "arguments_mtp" not in g20.MOTEUR_B20
    assert g20.MOTEUR_B20["modele"] == b19["modele"] and g20.MOTEUR_B20["arguments"] == b19["arguments"]
    assert not g20.MOTEUR_B20.get("temoin") and "sans-mtp" in g20.MOTEUR_B20["nom"]


@avec_source
def test_probe_notebook_boots_b20_first_and_captures_every_game(tmp_path):
    e = g20.preparer_sonde20(SOURCE, tmp_path, "test", budget_s=900)
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    nb = json.loads((tmp_path/meta["code_file"]).read_text())
    assert e["moteurs"] == [g20.MOTEUR_B20["nom"], g20.MOTEUR_A20["nom"]] and e["budget_s"] == 900
    assert g20.V312 in meta["dataset_sources"] and g20.V253 in meta["dataset_sources"]
    assert not meta["enable_internet"] and meta["is_private"]
    principal = nb["cells"][-1]["source"]
    assert "installer20(" in principal and "list(JEUX_INEDITS20)" in principal and "budget_s=900" in principal
    assert "prechauffer20('/kaggle/input/models/driessmit1')" in nb["cells"][1]["source"]
    for c in nb["cells"]:
        compile(c["source"], c["id"], "exec")


@avec_source
def test_corpus_notebook_is_cpu_only_and_its_policy_names_no_game(tmp_path):
    e = g20.preparer_corpus20(SOURCE, tmp_path, secondes=30)
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    nb = json.loads((tmp_path/meta["code_file"]).read_text())
    assert e == {"secondes": 30, "graine": 20031} and not meta["enable_gpu"] and meta["model_sources"] == []
    assert "corpus20(jeu20, 20031, 30," in nb["cells"][-1]["source"]
    texte = g20.CORPUS20.lower()
    assert not any(mot in texte for mot in ("asteroid", "blarglike", "cavebots", "off_line", "esquive", "donjon"))
    compile(g20.CORPUS20, "corpus", "exec")


# ---------------------------------------------------------------- the Phase 20 agent
import ast
import json
import random
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("gga.protocol")
import agent.perception20 as per20
import agent.phase20 as p20
from agent.sandbox16 import SandboxError16
from tests.test_phase18 import CLAVIER, Acteur, Horloge, Monde
from tests.test_phase19 import jusqua

REMAP = {"ArrowLeft": (1, 0), "ArrowRight": (-1, 0), "ArrowUp": (0, 1), "ArrowDown": (0, -1)}
INTERDITS = ("asteroid", "blarglike", "cavebots", "off_line", "offline", "esquive", "donjon", "caisses", "colonie",
             "menus20", "tir20", "inverse20", "meteor", "crypt", "crate", "outpost", "catcher", "compass")


def scene(ax, ay, autres=(), fond=(20, 30, 60), taille=(448, 280)):
    a = np.zeros((taille[1], taille[0], 3), np.uint8)
    a[:] = fond
    a[:20] = (10, 10, 10)
    a[5:15, 10:60] = (255, 255, 255)
    for x, y in autres:
        a[int(y)-8:int(y)+8, int(x)-8:int(x)+8] = (160, 90, 50)
    a[int(ay)-9:int(ay)+9, int(ax)-9:int(ax)+9] = (90, 200, 255)
    return Image.fromarray(a)


def jouer(suivi, carte, pas=260, graine=1, avec_touches=True, chute=True):
    """A body moved by `carte`, two bodies falling at constant speed; returns the share of frames located."""
    rng = random.Random(graine)
    ax, ay, autres = 220, 150, [[100, 30], [300, 80]]
    courante = precedente = None
    fin, trouves, comptes = 0., 0, 0
    for i in range(pas):
        t = i*.2
        if t >= fin:
            courante = rng.choice([None, *carte]) if avec_touches else None
            fin = t+rng.choice((.4, .8, 1.2))
        if precedente:
            dx, dy = carte[precedente]
            ax, ay = min(430, max(20, ax+dx*18)), min(260, max(40, ay+dy*18))
        if courante:
            suivi.touche(t, [courante])
        precedente = courante
        for m in autres:
            m[1] += 14 if chute else 0
            if m[1] > 270:
                m[0], m[1] = rng.uniform(20, 430), 30
        suivi.observer(scene(ax, ay, autres), t)
        if i > 80:
            p = suivi.position()
            comptes += 1
            trouves += p is not None and abs(p[0]*448-ax) < 14 and abs(p[1]*280-ay) < 14
    return trouves/max(1, comptes)


def test_run_labelling_matches_a_flood_fill():
    rng = np.random.default_rng(0)

    def remplissage(masque):
        reste, sortie = masque.copy(), []
        for y, x in zip(*np.nonzero(masque)):
            if reste[y, x]:
                pile, n = [(y, x)], 0
                reste[y, x] = False
                while pile:
                    cy, cx = pile.pop()
                    n += 1
                    for ny, nx in ((cy+1, cx), (cy-1, cx), (cy, cx+1), (cy, cx-1)):
                        if 0 <= ny < masque.shape[0] and 0 <= nx < masque.shape[1] and reste[ny, nx]:
                            reste[ny, nx] = False
                            pile.append((ny, nx))
                if n >= per20.AIRE_MIN20:
                    sortie.append(n)
        return sorted(sortie, reverse=True)

    for _ in range(60):
        masque = rng.random((18, 26)) < rng.uniform(.1, .6)
        assert [c[0] for c in per20.corps20(masque, limite=999)] == remplissage(masque)


def test_tracker_learns_remapped_controls_and_follows_the_avatar():
    suivi = per20.Suivi20()
    assert jouer(suivi, REMAP) > .9
    table = suivi.table
    assert set(table) == set(REMAP)
    for touche, (dx, dy) in REMAP.items():
        assert table[touche][0]*dx+table[touche][1]*dy > .9
    effets = suivi.controles()
    assert all(effets[k]["effect"] == "moved_avatar" for k in REMAP)
    assert suivi.objets() and all(len(o) == 8 for o in suivi.objets())


def test_uniform_movers_are_never_elected_without_keys_or_with_them():
    sans = per20.Suivi20()
    jouer(sans, REMAP, avec_touches=False)
    assert sans.avatar is None and not sans.table
    immobile = per20.Suivi20()
    jouer(immobile, {k: (0, 0) for k in REMAP})          # keys that move nothing: only the falling bodies move
    assert immobile.avatar is None and not immobile.table


def test_avatar_is_recognised_again_after_it_disappears():
    suivi = per20.Suivi20()
    jouer(suivi, REMAP, pas=160)
    premier = suivi.avatar
    assert premier is not None
    for i in range(12):                                   # the body is gone for a while (a death)
        suivi.observer(scene(-50, -50), 40+i*.2)
    assert suivi.position() is None
    x, t = 100, 43.
    for i in range(10):                                   # it comes back elsewhere and answers a known key
        suivi.observer(scene(x, 200), t)
        if i >= 2:
            suivi.touche(t, ["ArrowLeft"])
            x += 18
        t += .2
    assert suivi.avatar is not None and suivi.avatar != premier and suivi.position() is not None


def test_scene_cut_restarts_the_background_and_ghosts_are_healed():
    suivi = per20.Suivi20()
    for i in range(6):
        suivi.observer(scene(100, 100), i*.2)
    for i in range(6, 12):                                # another screen altogether
        suivi.observer(scene(300, 200, fond=(200, 180, 90)), i*.2)
    assert suivi.coupures == 1 and not suivi.camera
    depart = per20.Suivi20()
    depart.observer(scene(100, 100), 0.)                  # the avatar is part of the first background
    depart.touche(0., ["ArrowLeft"])
    depart.observer(scene(160, 100), .2)                  # it left: what remains at the old place is a ghost
    assert len(depart.corps) == 1 and abs(next(iter(depart.corps.values())).x-160*160/448) < 4


def test_progress_rates_count_hud_changes_and_new_scenes():
    progres = per20.Progres20()
    base = np.asarray(scene(100, 100).resize((per20.L20, per20.H20)))
    for i in range(10):
        progres.observer(base, i*.2)
    assert progres.taux(.3, 2.) == 0.
    hud = base.copy()
    hud[1:5, 100:140] = (255, 255, 0)
    progres.observer(hud, 2.2)
    assert progres.taux(2., 2.4) > 0.
    assert progres.taux(0., 60.) == pytest.approx(1.5)    # the first scene and one HUD change in a minute


def test_sandbox_accepts_the_tracker_api_only():
    p20.Sandbox20("def step(frame, api, mem):\n    p = api.player()\n    return api.key_toward((p[0], p[1]))")
    p20.Sandbox20("def step(frame, api, mem):\n    return 'wait' if api.threats() or api.targets() or api.objects() "
                  "else 'ArrowLeft'")
    with pytest.raises(SandboxError16):
        p20.Sandbox20("def step(frame, api, mem):\n    return api.secret()")


def test_key_effect_text_and_direction_names():
    table = {"ArrowLeft": {"effect": "moved_avatar", "dx": 1., "dy": 0.}, "w": {"effect": "no_op", "n": 4},
             "ArrowUp": {"effect": "moved_avatar", "dx": .1, "dy": .9}}
    texte = p20.texte_controles20(table)
    assert "ArrowLeft=right" in texte and "ArrowUp=down" in texte and texte.endswith("no effect: w")
    assert p20.texte_controles20({"w": {"effect": "no_op", "n": 4}}) == ""


class Monde20(Monde):
    def __init__(self, backend, controles=CLAVIER, regle=None, **options):
        super().__init__(backend, controles, regle, **options)
        self.agent.fermer18()
        self.agent = p20.AgentPhase20(backend)
        self.agent.attente_sync18 = options.get("attente", 60.)
        self.agent.horloge18 = Horloge(options.get("latence", .25))


def remappe(monde, touches, nouvelle):
    monde.x = max(40, min(560, monde.x-24*(("ArrowRight" in touches)-("ArrowLeft" in touches))))
    monde.y = max(60, min(340, monde.y-24*(("ArrowDown" in touches)-("ArrowUp" in touches))))


class Auteur:
    """Controller author double: steers with the tracker API, records what the agent handed to it."""

    source = ("def step(frame, api, mem):\n    p = api.player()\n    if int(frame['time']*5) % 2 == 0:\n"
              "        return api.key_toward((p[0]+40, p[1]))\n    return api.key_toward((p[0], p[1]+40))")

    def __init__(self):
        self.appels, self.journal, self.vues = 0, [], []
        self.controles20, self.couleur20, self.revision20 = {}, None, None

    def prepare(self, images, clusters, cap, ops, brief, scene_, geom):
        meilleur = max((c for c in clusters if not c.in_hud), key=lambda c: c.causal_motion)
        self.vues.append({"controles": dict(self.controles20), "revision": self.revision20})

        def proposer(diagnostic, precedent):
            self.appels += 1
            self.journal.append({"ms": 12.})
            return json.dumps({"mode": "python", "avatar_id": meilleur.identifiant, "source": self.source})
        return proposer


@pytest.fixture
def monde20():
    crees = []

    def fabriquer(*args, **options):
        crees.append(Monde20(*args, **options))
        return crees[-1]

    yield fabriquer
    for m in crees:
        m.agent.fermer18()


def test_probes_measure_remapped_keys_and_the_tracked_controller_takes_over(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"], ["ArrowUp"], ["ArrowDown"]],
                     coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=remappe)
    auteur = Auteur()
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: m.agent.pilote19 is not None, 60), list(m.agent.essais19)
    a, stats = m.agent, m.agent.statistiques
    assert 1 <= stats["sondes20"] <= 12
    for touche, (dx, dy) in REMAP.items():
        assert a.suivi20.table[touche][0]*dx+a.suivi20.table[touche][1]*dy > .8
    assert auteur.vues[0]["controles"] == {"ArrowLeft": "right", "ArrowRight": "left", "ArrowUp": "down",
                                           "ArrowDown": "up"}
    assert stats["controles_dans_prompt20"] >= 1 and stats["positions_suivies20"] >= 6
    assert isinstance(a.pilote19, p20.Pilot20) and a.version20 == 1 and a.source20 == Auteur.source
    x0, y0 = m.x, m.y
    m.pas(6)
    assert a.pilote19.suivis20 >= 5 and a.pilote19.replis20 == 0
    assert m.x > x0 or m.y > y0                          # steering with the measured keys, not the nominal ones
    assert {ac.meta["phase"] for _, ac in m.actions[-6:]} <= {"pilote19", "pilote19_continuite"}
    bilan = a.bilan19()["phase20"]
    assert bilan["version"] == 1 and bilan["suivi"]["avatar"] is not None


def test_controller_is_withdrawn_when_it_progresses_less_than_the_actor_then_rewritten(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=Monde.continu)
    auteur = Auteur()
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: m.agent.pilote19 is not None, 60), list(m.agent.essais19)
    a = m.agent
    t = m.t
    a.reference20, a.revue20, a.debut_pilote20 = 30., t, t-20.   # the actor made 30 events per minute
    a.progres20.evenements.clear()
    retrait = a._comparer20(a.derniere_observation20, t)
    assert retrait is not None and a.pilote19 is None
    assert a.statistiques["battus20"] == 1 and a.decisions20[-1]["verdict"].startswith("battu")
    revision = a.revision20
    assert revision["version"] == 1 and revision["source"] == Auteur.source and revision["raison"].startswith("battu")
    assert revision["trace"]["progress_per_min_actor"] == 30.
    assert revision["trace"]["progress_per_min_controller"] == 0. and 19.5 <= revision["trace"]["played_s"] <= 20.5
    assert jusqua(m, lambda: len(auteur.vues) >= 2, m.t+60)
    assert auteur.vues[1]["revision"]["version"] == 1 and a.statistiques["revisions20"] == 1


def test_controller_is_kept_while_it_matches_the_actor(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=Monde.continu)
    auteur = Auteur()
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: m.agent.pilote19 is not None, 60)
    a, t = m.agent, m.t
    a.reference20, a.revue20, a.debut_pilote20 = 6., t, t-20.
    a.progres20.evenements.extend((t-k, 1.) for k in range(1, 9))
    assert a._comparer20(a.derniere_observation20, t) is None
    assert a.pilote19 is not None and a.decisions20[-1]["verdict"] == "garde" and a.statistiques["gardes20"] == 1


def test_architect_prompt_carries_api_controls_revision_and_rising_temperature():
    envois = []

    class Reponse:
        def __init__(self, corps):
            self.corps = corps

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            return self.corps

    class Ouvreur:
        def open(self, requete, timeout):
            envois.append(json.loads(requete.data))
            return Reponse(json.dumps({"choices": [{"message": {"content": json.dumps(
                {"mode": "python", "avatar_id": "C0", "lines": ["return 'wait'"]})}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 9}}).encode())

    architecte = p20.Architecte20("http://x", Ouvreur())
    architecte.controles20 = {"ArrowLeft": "right"}
    architecte.revision20 = {"version": 2, "raison": "battu 1.0<5.0/min", "source": "def step(frame, api, mem):\n"
                             "    return 'ArrowLeft'", "trace": {"played_s": 22.}}

    class Cap:
        cles = {"arrowleft": "ArrowLeft"}

    texte = architecte.controller_instructions("source containing def step(frame, api, mem)", Cap(), (), None)
    assert "api.key_toward" in texte and 'VERIFIED_KEY_EFFECTS: {"ArrowLeft":"right"}' in texte
    assert "PREVIOUS CONTROLLER v2 was withdrawn (battu 1.0<5.0/min)" in texte and "return 'ArrowLeft'" in texte
    for _ in range(4):
        source = json.loads(architecte.request("x", [], 64))["source"]
    assert source.startswith("def step(frame, api, mem):")
    assert [e["temperature"] for e in envois] == [0., .2, .35, .35]
    assert [e["temperature"] for e in architecte.journal] == [0., .2, .35, .35]


def test_anchor_follows_the_tracked_colour():
    class C:
        def __init__(self, identifiant, rgb, hud=False):
            self.identifiant, self.rgb_median, self.in_hud = identifiant, rgb, hud

    clusters = [C("C0", (20, 30, 60)), C("C1", (95, 190, 250)), C("C2", (90, 200, 255), hud=True)]
    journal = []
    texte = json.dumps({"mode": "python", "avatar_id": "C0", "source": "x"})
    assert json.loads(p20.ancrer20(texte, clusters, (90, 200, 255), journal))["avatar_id"] == "C1"
    assert journal and "suivi" in journal[0]["reancre"]
    assert p20.ancrer20(texte, clusters, None, journal) == texte
    assert p20.ancrer20(texte, clusters, (250, 0, 0), journal) == texte


def test_phase20_agent_code_names_no_game():
    racine = Path(p20.__file__).resolve().parent
    for nom in ("phase20.py", "perception20.py"):
        texte = (racine/nom).read_text(encoding="utf8").lower()
        assert not any(mot in texte for mot in INTERDITS), nom
        ast.parse(texte)


def test_brief_supplement_names_missed_keys_and_confirm_keys_only():
    c = p20.completer_controles20
    assert c("Each arrow key press moves one tile; walls block.", ["Space"]).endswith(
        " Use the arrow keys. Press Enter to confirm a menu, dialog or tutorial screen.")
    texte = c("Point at a tile and press 1 to build a drill (20 gold) or 2 to build a turret (40 gold).", ["1"])
    assert "Press 2." in texte and "Press 20." not in texte and "Press 1." not in texte
    assert "Press A." not in c("A meteor hit costs a shield; press Enter to launch.", ["Enter", "ArrowLeft"])
    assert "Press K." in c("Hold k to charge, then tap the J key.", []) and "Press J." not in c("Tap the J key.", ["j"])
    assert c("Press any key to begin.", ["Space", "Enter", "ArrowLeft"]) == "Press any key to begin."
    assert c("Use the mouse.", ["Space"]) == "Use the mouse. Press Enter to confirm a menu, dialog or tutorial screen."


def test_agent_gains_the_keys_the_brief_parser_missed(monde20):
    backend = Acteur(plans=[["ArrowRight"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, controles="Each arrow key press moves one tile. With no health left press Space to start again.")
    m.pas(2)
    legales = set(m.agent.cap.cles.values())
    assert {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter"} <= legales
    assert m.agent.statistiques["touches_ajoutees20"] >= 5 and "Use the arrow keys." in m.agent.systeme12


def test_false_game_over_is_refuted_by_probing_the_direction_keys(monde20):
    backend = Acteur(plans=[["Space"]], see="GAME OVER screen", coach="STATE: GAME_OVER\nMECHANICS: press space")
    m = monde20(backend, controles="Arrow keys move. Press Space to start again.", regle=Monde.tour)
    a = m.agent
    assert jusqua(m, lambda: a.statistiques["refutations20"] >= 1, 40), (a.etat_semantique, dict(a.statistiques))
    assert a.statistiques["tests_verdict20"] >= 1 and a.etat_semantique == "PLAYING"
    m.pas(10)
    assert a.etat_semantique == "PLAYING" and a.statistiques["verdicts_refutes20"] >= 1


def test_true_static_screen_is_tested_rarely_and_stays_blocked(monde20):
    backend = Acteur(plans=[["Space"]], see="GAME OVER screen", coach="STATE: GAME_OVER\nMECHANICS: press space")
    m = monde20(backend, controles="Arrow keys move. Press Space to start again.",
                regle=lambda monde, touches, nouvelle: None)
    a = m.agent
    m.pas(150)
    assert a.statistiques["refutations20"] == 0 and a.etat_semantique == "GAME_OVER"
    assert 1 <= a.statistiques["tests_verdict20"] <= 2 and a.statistiques["sondes20"] <= 8


# ---------------------------------------------------------------------- cycle 2: standing objects, clocks, cost


def test_standing_objects_are_ranked_by_credit_then_rarity_and_dropped_when_deadly():
    suivi = per20.Suivi20()
    assert jouer(suivi, REMAP, chute=False) > .6           # two look-alike objects that never move
    cibles = suivi.cibles()
    assert len(cibles) == 2 and all(c[3] == 0 for c in cibles)
    assert sorted(round(c[0]*448/100) for c in cibles) == [1, 3] and not suivi.temps_reel()
    # Walk the avatar next to the right-hand object: the touch is remembered, a score event credits its look.
    ax, ay = (v*s for v, s in zip(suivi.position(), (448, 280)))
    t = suivi.t
    while abs(ax-278) > 2 or abs(ay-80) > 2:
        ax += max(-30, min(30, 278-ax))
        ay += max(-30, min(30, 80-ay))
        t += .2
        suivi.observer(scene(ax, ay, [[100, 30], [300, 80]]), t)
    assert suivi.position() is not None and suivi.contacts and suivi.contacts[-1][0] == t
    suivi.recompense(t)
    assert suivi.gains and suivi.gains[0][1] == 1 and suivi.cibles()[0][3] == 1
    assert suivi.bilan()["gains"][0][1] == 1
    # The same look then kills twice: it is no longer offered as a target.
    suivi.dommage(t)
    suivi.dommage(t)
    assert suivi.cibles() == []


def test_salient_objects_ignore_scenery_text_bands_and_long_shapes():
    a = np.zeros((per20.H20, per20.L20, 3), np.uint8)
    a[:] = (20, 30, 60)
    a[2:6, 10:40] = (255, 255, 255)                       # HUD band
    a[40:44, 50:54] = (250, 220, 0)                       # one of a kind
    a[60:63, 100:104] = (0, 250, 90)
    a[70:73, 20:24] = (0, 250, 90)                        # two of this look
    a[20:22, 60:120] = (200, 40, 40)                      # a long bar: scenery
    a[80:99, 120:160] = (90, 90, 90)                      # a large block: scenery
    lignes = per20.saillants20(a)
    assert [(round(x), round(y), n) for x, y, _, _, n in lignes] == [(52, 42, 1), (102, 61, 2), (22, 71, 2)]


def test_tracker_knows_when_the_world_moves_by_itself():
    suivi = per20.Suivi20()
    jouer(suivi, REMAP, pas=60)                            # two bodies fall whatever the keys
    assert suivi.temps_reel()


def test_progress_ignores_clocks_and_a_scrolling_camera():
    progres = per20.Progres20()
    base = np.asarray(scene(100, 100).resize((per20.L20, per20.H20))).copy()
    for i in range(100):                                   # a timer cell that changes on every frame
        image = base.copy()
        image[1:5, 20:28] = (255, 255, 0) if i % 2 else (0, 0, 0)
        progres.observer(image, i*.2)
    assert progres.taux_score(10., 20.) == 0.              # once learnt, the clock is no score
    image = base.copy()
    image[1:5, 20:28] = (255, 255, 0)
    image[1:5, 120:150] = (255, 0, 255)                    # a counter elsewhere changes once
    assert progres.observer(image, 20.) is True
    assert progres.taux_score(19.9, 20.1) > 0.
    avant = len(progres.evenements)
    for i in range(1, 11):                                 # ten new layouts in two seconds: a camera, not progress
        defile = base.copy()
        defile[20:90, :16*i] = (200, 200, 200)
        defile[1:5, 20:28] = (255, 255, 0) if i % 2 else (0, 0, 0)
        defile[1:5, 120:150] = (255, 0, 255)
        progres.observer(defile, 20.+i*.2)
    assert len(progres.evenements)-avant <= 1


def test_dry_run_targets_come_from_the_frame_and_exclude_the_avatar():
    cadre = np.asarray(scene(220, 150, [[100, 60], [300, 200]]))
    pilote = p20.Pilot20.__new__(p20.Pilot20)
    pilote.direct20, pilote.controles20 = None, {}
    pilote.cap20 = SimpleNamespace(cles={"left": "ArrowLeft", "right": "ArrowRight"})
    base = {"moving_objects": lambda: ()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(p20.Pilot17C, "bind_api", lambda self, api, rgb, avatar, evidence: api)
        api = pilote.bind_api(base, cadre, (220., 150.), None)
    cibles = api["targets"]()
    assert len(cibles) == 2 and all(len(c) == 6 for c in cibles)
    assert {(round(c[0]/100), round(c[1]/100)) for c in cibles} == {(1, 1), (3, 2)}
    pilote.direct20 = lambda: ((.5, .5), [], [(.25, .2, .002, 1), (.7, .7, .002, 0)])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(p20.Pilot17C, "bind_api", lambda self, api, rgb, avatar, evidence: api)
        en_jeu = pilote.bind_api(base, cadre, (220., 150.), None)["targets"]()
    assert round(en_jeu[0][0]) == round(.25*447) and len(en_jeu) == 2   # the tracker's order is kept


def test_real_time_worlds_are_probed_late_and_once(monde20, monkeypatch):
    monkeypatch.setattr(per20.Suivi20, "temps_reel", lambda self: True)
    backend = Acteur(plans=[["Space"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, controles="Arrow keys move. Press Space to jump.", regle=remappe)
    a = m.agent
    jusqua(m, lambda: False, a.debut_vie19+p20.SONDE_TEMPS_REEL20-1.)
    assert a.statistiques["sondes20"] == 0
    jusqua(m, lambda: False, m.t+30.)
    assert a.sondes20 == 1 and 1 <= a.statistiques["sondes20"] <= 4


def test_failed_syntheses_are_spaced_further_and_further(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=Monde.continu)
    auteur = Auteur()
    auteur.source = "def step(frame, api, mem):\n    return 'continue'"        # never a valid controller
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: len(auteur.vues) >= 3, 200.)
    assert m.agent.echecs20 >= 2 and m.agent.pilote19 is None
    assert m.t >= 12+15+30                                   # 15 s then 30 s between the three attempts


def test_a_body_crossing_the_hud_band_is_not_a_score_event():
    progres = per20.Progres20()
    base = np.asarray(scene(100, 100).resize((per20.L20, per20.H20))).copy()
    progres.observer(base, 0.)
    for i in range(1, 6):
        image = base.copy()
        image[2:7, 60+8*i:66+8*i] = (90, 200, 255)        # the avatar slides along the top band
        boite = (60+8*i, 2, 65+8*i, 6)
        assert progres.observer(image, i*.2, [boite, (52+8*i, 2, 57+8*i, 6)]) is False
    image = base.copy()
    image[2:7, 20:30] = (255, 255, 0)                      # a counter changes while nothing moves there
    assert progres.observer(image, 1.4, [(140, 50, 150, 60)]) is True


def test_controller_without_any_score_event_gives_the_game_back_for_as_long_as_it_held_it(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=Monde.continu)
    auteur = Auteur()
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: m.agent.pilote19 is not None, 60)
    a, t = m.agent, m.t
    a.reference20, a.revue20, a.debut_pilote20 = None, t, t-40.
    a.progres20.scores.clear()
    a.progres20.evenements.extend((t-k, .5) for k in range(1, 30, 3))     # new scenes only
    assert a._comparer20(a.derniere_observation20, t) is not None and a.pilote19 is None
    assert a.decisions20[-1]["verdict"].startswith("sans_progres") and a.bloque19 == pytest.approx(t+40.)


def test_score_line_of_the_coach_is_read_and_rates_ignore_restarts():
    assert p20.lire_score20("SCORE: 1,250\nSTATE: PLAYING") == 1250.
    assert p20.lire_score20("STATE: PLAYING\nScore: $ 85") == 85.
    assert p20.lire_score20("SCORE: 12.5") == 12.5
    assert p20.lire_score20("SCORE: none\nSTATE: MENU") is None and p20.lire_score20("STATE: MENU") is None
    agent = p20.AgentPhase20.__new__(p20.AgentPhase20)
    agent.lectures20 = [(0., 10.), (10., 30.), (20., 0.), (30., 15.)]        # a restart between 10 s and 20 s
    assert agent._gain20(0., 30.) == pytest.approx(60*35/30)
    assert agent._gain20(0., 5.) is None and agent._gain20(0., 10.) == pytest.approx(120.)


def test_controller_is_withdrawn_when_the_score_read_on_screen_rises_less_than_under_the_actor(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=Monde.continu)
    auteur = Auteur()
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: m.agent.pilote19 is not None, 60)
    a, t = m.agent, m.t
    a.reference20, a.reference_score20, a.revue20, a.debut_pilote20 = None, 400., t, t-35.
    a.lectures20 = [(t-34., 100.), (t-20., 130.), (t-5., 160.)]              # 124 a minute against 400
    a.progres20.scores.append(t-3.)                        # the HUD still flickers: the read score decides
    assert a._comparer20(a.derniere_observation20, t) is not None and a.pilote19 is None
    assert a.decisions20[-1]["verdict"].startswith("score_battu") and a.decisions20[-1]["score_lu"] == [124.1, 400.]
    assert a.bloque19 == pytest.approx(t+p20.BLOCAGE_SCORE20) and a.fin_pilote20 == pytest.approx(t, abs=.5)
    # A second withdrawal on the score keeps the actor in charge twice as long.
    a.pilote19, a.debut_pilote20, a.revue20 = object(), t-35., t
    a._comparer20(a.derniere_observation20, t)
    assert a.bloque19 == pytest.approx(t+2*p20.BLOCAGE_SCORE20)


def test_read_score_outranks_the_visual_measure_when_the_controller_scores_as_well(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=Monde.continu)
    auteur = Auteur()
    m.agent.fabrique_architecte19 = lambda: auteur
    assert jusqua(m, lambda: m.agent.pilote19 is not None, 60)
    a, t = m.agent, m.t
    a.reference20, a.reference_score20, a.revue20, a.debut_pilote20 = 500., 100., t, t-35.
    a.lectures20 = [(t-34., 100.), (t-20., 140.), (t-5., 180.)]              # 166 a minute against 100
    a.progres20.scores.clear()
    a.progres20.evenements.clear()                         # the visual measure sees nothing at all
    assert a._comparer20(a.derniere_observation20, t) is None and a.pilote19 is not None
    assert a.decisions20[-1]["verdict"] == "garde"


def lectures(agent, valeurs, pas=12.):
    """Coach readings of the score, the last one now."""
    t = agent.dernier_temps
    agent.lectures20 = [(t-pas*(len(valeurs)-1-i), float(v)) for i, v in enumerate(valeurs)]


def test_validated_controller_waits_in_reserve_while_the_actor_scores(monde20):
    backend = Acteur(plans=[["ArrowRight"], ["ArrowLeft"]], coach="STATE: PLAYING\nMECHANICS: arrows move")
    m = monde20(backend, regle=Monde.continu)
    a = m.agent
    auteur = Auteur()
    a.fabrique_architecte19 = lambda: auteur
    original = a._recevoir19

    def recevoir(t):
        if a.reserve20 is None and a.pilote19 is None:
            lectures(a, [10, 30, 60, 90])                  # the score rises under the actor
        return original(t)

    a._recevoir19 = recevoir
    assert jusqua(m, lambda: a.reserve20 is not None, 60)
    assert a.pilote19 is None and a.statistiques["reserves20"] == 1 and a.version20 == 0
    vues = len(auteur.vues)
    jusqua(m, lambda: False, m.t+40.)                      # no rewrite is asked for while one waits
    assert len(auteur.vues) == vues and a.pilote19 is None and a.bilan19()["phase20"]["reserve"]
    # The actor stops scoring: the controller is engaged with a reference of zero.
    lectures(a, [90, 90, 90, 90])
    a._recevoir19 = original
    assert jusqua(m, lambda: a.pilote19 is not None, m.t+5.)
    assert a.reserve20 is None and a.version20 == 1 and a.reference_score20 == 0.
    assert a.statistiques["reserves_engagees20"] == 1


def test_actor_measure_waits_for_two_readings_and_ignores_games_without_a_score():
    a = p20.AgentPhase20.__new__(p20.AgentPhase20)
    a.debut_vie19, a.fin_pilote20 = 0., -99.
    a.lectures20 = []
    assert a._acteur20(30.) is None                        # nothing read: a game without a visible score
    a.lectures20 = [(25., 50.)]
    assert a._acteur20(30.) == "attente"
    a.lectures20 = [(13., 50.), (25., 70.)]
    assert a._acteur20(30.) == pytest.approx(100.)
    a.debut_vie19 = 28.                                    # a restart: the old readings are another life
    assert a._acteur20(30.) == "attente"
    a.lectures20 = [(13., 50.), (25., 70.), (100., 0.), (112., 0.)]
    a.debut_vie19 = 90.
    assert a._acteur20(115.) == 0.
    assert a._acteur20(200.) is None                       # the coach has stopped reading a score
