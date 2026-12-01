"""Tests of the Phase 20 extended benchmark. The games run under node (seeded like the SDK page); no GPU, no browser."""
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("gga.protocol")
import evaluation.banc_elargi20 as b20

RACINE = Path(__file__).resolve().parent.parent
SIMULATEUR = RACINE/"tests"/"banc20_simulation.js"
NODE = shutil.which("node")
avec_node = pytest.mark.skipif(NODE is None, reason="node absent")
# The scripted test policies must reach at least this raw score in 120 s on seed 18997.
SEUILS = {"esquive20": 20, "donjon20": 10, "caisses20": 100, "colonie20": 300, "menus20": 5, "tir20": 20,
          "inverse20": 20}
PUBLICS = ("asteroid", "blarglike", "cavebots", "off_line", "off-line", "capitalist")


def simuler(jeu, graine, politique, secondes):
    sortie = subprocess.run([NODE, str(SIMULATEUR), str(b20.RACINE20), jeu, str(graine), politique, str(secondes)],
                            check=True, capture_output=True, text=True, timeout=240)
    return json.loads(sortie.stdout)


@avec_node
@pytest.mark.parametrize("jeu", b20.JEUX_INEDITS20)
def test_an_idle_agent_never_scores(jeu):
    r = simuler(jeu, 18997, "idle", 60)
    assert r["meilleur"] is None
    assert r["fin"]["state"] == "menu" and r["fin"]["value"] == 0


@avec_node
@pytest.mark.parametrize("jeu", b20.JEUX_INEDITS20)
def test_an_active_agent_progresses(jeu):
    r = simuler(jeu, 18997, "actif", 120)
    assert r["meilleur"] is not None and r["meilleur"] >= SEUILS[jeu]
    assert set(r["etats"]) <= {"menu", "playing", "terminal"}


@avec_node
@pytest.mark.parametrize("jeu", b20.JEUX_INEDITS20)
def test_games_are_deterministic_per_seed(jeu):
    a, b, c = simuler(jeu, 61073, "actif", 40), simuler(jeu, 61073, "actif", 40), simuler(jeu, 40507, "actif", 40)
    assert a == b
    assert (a["fin"], a["empreinte"], a["meilleur"]) != (c["fin"], c["empreinte"], c["meilleur"])


def test_registry_mimics_hidden_games():
    specs = b20.specs20()
    assert set(specs) == set(b20.JEUX20) and len(specs) == 7
    familles = {d["famille"] for d in b20.JEUX20.values()}
    assert len(familles) == 7
    for jeu, spec in specs.items():
        assert not spec.published and spec.split == "private"
        assert spec.entry_path.is_file() and spec.entry_path.parent.name == jeu
        assert spec.scoring["direction"] == "maximize" and spec.scoring["reference"] > 0
        assert "Score is" in spec.description and "maximize" in spec.description
        texte = (spec.description+spec.controls).lower()
        assert not any(p in texte for p in PUBLICS)


def test_game_files_carry_no_public_game_identifier():
    for p in b20.RACINE20.rglob("*"):
        if p.is_file():
            texte = p.read_text(encoding="utf8").lower()
            assert not any(n in texte for n in PUBLICS), p


def test_installed_games_are_served_and_registered():
    from gga import browser, game as module_jeu, readers

    avant = (module_jeu.load_games, browser._serve_assets)
    try:
        fichiers = b20.installer20()
        assert f"{b20.PREFIXE20}/noyau20.js" in fichiers and f"{b20.PREFIXE20}/tir20/index.html" in fichiers
        jeux = module_jeu.load_games()
        assert {"asteroid_capitalist", "cavebots", *b20.JEUX20} <= set(jeux)
        assert all(readers.READERS[j].hooks == () for j in b20.JEUX20)
        b20.installer20()
        assert len([j for j in module_jeu.load_games() if j in b20.JEUX20]) == 7
        serveur, port = browser._serve_assets({}, "jeton20")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/jeton20/{b20.PREFIXE20}/menus20/index.html") as r:
                page = r.read().decode()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/jeton20/{b20.PREFIXE20}/menus20/jeu.js") as r:
                assert b"menus20" in r.read()
        finally:
            serveur.shutdown()
        assert "lancer20('menus20')" in page and "../noyau20.js" in page
    finally:
        module_jeu.load_games, browser._serve_assets = avant


def test_plans_cover_both_parts():
    endurance, inedits = b20.plan20("endurance"), b20.plan20("inedits")
    assert len(endurance) == 16 and {s for _, _, s in endurance} == {300}
    assert {g for _, g, _ in endurance}.isdisjoint({18997, 61073})
    assert len(inedits) == 14 and {j for j, _, _ in inedits} == set(b20.JEUX20)
    with pytest.raises(ValueError):
        b20.plan20("autre")


def episode(bras, jeu, graine, norm, brut, **extra):
    return {"bras": bras, "jeu": jeu, "graine": graine, "budget_s": 180, "dernier_t_s": 179.5,
            "score_local": {"normalized_bounds": [norm, norm], "raw_bounds": [brut, brut]}, **extra}


def test_comparison_pairs_arms_and_counts_unscored_as_zero():
    plan = [("tir20", 1, 180), ("tir20", 2, 180), ("off_line", 1, 180)]
    eps = [episode("11c", "tir20", 1, .2, 100), episode("11c", "tir20", 2, .4, 200),
           episode("p19", "tir20", 1, .3, 150), {**episode("p19", "tir20", 2, 0, 0), "score_local": {"raw": None}},
           episode("11c", "off_line", 1, .9, 800), episode("p19", "off_line", 1, 1., 950)]
    c = b20.comparer20(eps, plan, ("11c", "p19"))
    assert c["complet"]
    assert c["par_jeu"]["tir20"]["p19"]["normalise"] == pytest.approx(.15)
    assert c["familles"]["inedits"]["jeux_battus"]["p19"] == []
    assert c["familles"]["publics"]["jeux_battus_bruts"]["p19"] == ["off_line"]
    assert c["familles"]["publics"]["ecarts_vs_reference"]["p19"] == pytest.approx(.1)
    assert not b20.comparer20(eps[:-1], plan, ("11c", "p19"))["complet"]


def test_blocked_time_and_lives_read_the_right_source():
    neuf = episode("a", "menus20", 1, .1, 15, rendu={"state_s": {"menu": 30., "playing": 120., "terminal": 30.}},
                   details={"deaths": 2, "runs": [4, 11]})
    assert b20.bloque20(neuf) == pytest.approx(1/3)
    assert b20.vies20(neuf) == {"morts": 2, "premiere": 4, "meilleure": 15}
    public = episode("a", "off_line", 1, .5, 400, stats={"etats_banc19": {"PLAYING": 9, "MENU": 1}})
    assert b20.bloque20(public) == pytest.approx(.1)
    m = b20.mesures20([{**neuf, "ages_sdk_ms": {"p50": 400., "p95": 600.}, "reponses_jouees": 10,
                        "stats": {"compteurs": {"reponses": 10, "macros_strictes": 10, "pilote_decisions19": 4}}}])
    assert m["fraction_strictes"] == 1. and m["part_controleur"] == pytest.approx(.4)
    assert m["age_sdk_p50_ms_median"] == 400. and m["refus"] == 0


def test_the_wide_part_starts_with_the_historical_seeds():
    large, court = b20.plan20("inedits_large"), b20.plan20("inedits")
    assert large[:len(court)] == court and len(large) == 2*len(court) == 28
    assert len({g for _, g, _ in large}) == 4 and {s for _, _, s in large} == {b20.DUREE_INEDITS20}


def test_the_smoke_part_is_one_minute_per_new_game_and_one_arm_is_enough_for_the_report():
    plan = b20.plan20("fumee")
    assert [j for j, _, _ in plan] == list(b20.JEUX_INEDITS20) and {s for _, _, s in plan} == {60}
    episodes = [{"bras": "21", "jeu": j, "graine": g, "budget_s": s, "dernier_t_s": s,
                 "score_local": {"raw": 3, "normalized": .1, "normalized_bounds": [.1, .1], "metric": "score"}}
                for j, g, s in plan]
    resume = b20.comparer20(episodes, plan, ("21",))
    assert resume["complet"] and set(resume["par_jeu"]) == set(b20.JEUX_INEDITS20)
