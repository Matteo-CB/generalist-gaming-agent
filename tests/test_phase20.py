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
