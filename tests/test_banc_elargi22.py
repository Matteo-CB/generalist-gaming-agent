"""Tests of the Phase 22 extended benchmark. The games run under node (seeded like the SDK page); no GPU, no browser."""
import functools
import json
import math
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("gga.protocol")
import evaluation.banc_elargi20 as b20
import evaluation.banc_elargi22 as b22

RACINE = Path(__file__).resolve().parent.parent
SIMULATEUR = RACINE/"tests"/"banc22_simulation.js"
NODE = shutil.which("node")
avec_node = pytest.mark.skipif(NODE is None, reason="node absent")
# The competent test policy must reach at least this raw score in 120 s on every seed of the wide part.
SEUILS = {"plateforme22": 600, "salles22": 500, "atelier22": 200}
PUBLICS = ("asteroid", "blarglike", "cavebots", "off_line", "off-line", "capitalist")


def lancer(jeu, graine, politique, secondes):
    sortie = subprocess.run([NODE, str(SIMULATEUR), str(b22.RACINE22), jeu, str(graine), politique, str(secondes),
                             str(b20.RACINE20)], check=True, capture_output=True, text=True, timeout=240)
    return json.loads(sortie.stdout)


simuler = functools.lru_cache(maxsize=None)(lancer)      # the long runs are shared between the tests


@avec_node
@pytest.mark.parametrize("jeu", b22.JEUX_NOUVEAUX22)
def test_an_idle_agent_never_scores(jeu):
    r = simuler(jeu, 18997, "inactif", 180)
    assert r["meilleur"] is None and r["niveau"] is None
    assert r["fin"]["state"] == "menu" and r["fin"]["value"] == 0
    assert set(r["etats"]) == {"menu"}


@avec_node
@pytest.mark.parametrize("jeu", b22.JEUX_NOUVEAUX22)
def test_a_competent_policy_scores_far_above_input_noise(jeu):
    for graine in b22.GRAINES_LARGES22:
        competent, bruit = simuler(jeu, graine, "competent", 180), simuler(jeu, graine, "aleatoire", 180)
        assert set(competent["etats"]) <= {"menu", "playing", "terminal"}
        assert competent["dessins"] == bruit["dessins"] == 720          # every screen was drawn without error
        assert competent["jalons"]["120"] >= SEUILS[jeu]
        assert competent["meilleur"] >= 5*(bruit["meilleur"] or 0)+100


@avec_node
@pytest.mark.parametrize("jeu", b22.JEUX_NOUVEAUX22)
def test_games_are_deterministic_per_seed(jeu):
    a, b = lancer(jeu, 61073, "competent", 60), lancer(jeu, 61073, "competent", 60)
    assert a == b and a["meilleur"] > 0
    assert lancer(jeu, 61073, "aleatoire", 60) == lancer(jeu, 61073, "aleatoire", 60)


@avec_node
@pytest.mark.parametrize("jeu", b22.JEUX_NOUVEAUX22)
def test_different_seeds_give_different_levels(jeu):
    niveaux = [simuler(jeu, g, "competent", 180)["niveau"] for g in b22.GRAINES_LARGES22]
    assert None not in niveaux and len(set(niveaux)) == len(niveaux)


@avec_node
@pytest.mark.parametrize("jeu", b22.JEUX_NOUVEAUX22)
def test_the_reference_is_not_reached_before_120_seconds(jeu):
    reference = b22.JEUX22[jeu]["scoring"]["reference"]
    for graine in b22.GRAINES_LARGES22:
        jalons = simuler(jeu, graine, "competent", 180)["jalons"]
        assert jalons["120"] < reference
        # ... and the game neither stalls early nor sits out of reach of the 180 s budget
        assert jalons["60"] < jalons["120"] and jalons["180"] >= reference/3


@avec_node
def test_a_new_run_replays_the_same_first_level():
    # plateforme22 and salles22 draw their levels from the seed and the level number, not from the play so far
    for jeu in ("plateforme22", "salles22"):
        assert simuler(jeu, 40507, "competent", 180)["niveau"] == lancer(jeu, 40507, "aleatoire", 30)["niveau"]


@avec_node
def test_room_mazes_have_six_rooms_or_more_and_switches_away_from_their_gate():
    for graine in (*b22.GRAINES_LARGES22, 18997, 61073):
        plan = lancer("salles22", graine, "competent", 1)["plan"]
        assert plan["salles"] >= 6 and plan["portes"] == plan["salles"]-1          # a tree of rooms
        assert plan["grilles"] and plan["sortie"] > 0
        for grille in plan["grilles"]:
            assert len(grille["salles"]) == 2 and grille["interrupteur"] >= 0
            assert grille["interrupteur"] not in grille["salles"]


def test_registry_holds_ten_offline_games():
    specs = b22.specs22()
    assert set(specs) == set(b22.JEUX22) == set(b22.JEUX_NOUVEAUX22) and len(specs) == 3
    assert b22.JEUX_INEDITS22 == (*b20.JEUX_INEDITS20, *b22.JEUX_NOUVEAUX22) and len(b22.JEUX_INEDITS22) == 10
    assert set(b22.JEUX_CORE22) == set(b22.JEUX_INEDITS22)-{"colonie20"} and b22.JEU_GESTION22 == "colonie20"
    familles = {d["famille"] for d in (*b20.JEUX20.values(), *b22.JEUX22.values())}
    assert len(familles) == 10
    for jeu, spec in specs.items():
        assert not spec.published and spec.split == "private"
        assert spec.entry_path.is_file() and spec.entry_path.parent.name == jeu
        assert spec.entry_path.parent.parent == b22.RACINE22
        assert spec.scoring["direction"] == "maximize" and spec.scoring["reference"] > 0
        assert "Score is" in spec.description and "maximize" in spec.description
        texte = (spec.description+spec.controls).lower()
        assert not any(p in texte for p in PUBLICS)


def test_game_files_reuse_the_phase20_core_and_carry_no_public_game_identifier():
    fichiers = [p for p in b22.RACINE22.rglob("*") if p.is_file()]
    assert sorted(p.relative_to(b22.RACINE22).as_posix() for p in fichiers) == sorted(
        f"{jeu}/{nom}" for jeu in b22.JEUX22 for nom in ("index.html", "jeu.js"))
    for p in fichiers:
        texte = p.read_text(encoding="utf8")
        assert not any(n in texte.lower() for n in PUBLICS), p
        if p.name == "index.html":
            assert all(f'src="../../{b22.DOSSIER20}/{nom}"' in texte for nom in b22.NOYAU22)
            assert f"lancer20('{p.parent.name}')" in texte
        else:
            assert f"N.definir('{p.parent.name}'" in texte
    assert b22.RACINE22.name == b22.DOSSIER22 and b20.RACINE20.name == b22.DOSSIER20
    assert b22.RACINE22.parent == b20.RACINE20.parent


@pytest.fixture
def sdk_restaure():
    """Undo the registration: wrappers, saved originals and readers are put back as they were."""
    from gga import browser, game as module_jeu, readers

    absent = object()
    noms = ((module_jeu, "load_games"), (module_jeu, "_charger_origine20"), (module_jeu, "_charger_origine22"),
            (browser, "_serve_assets"), (browser, "_servir_origine20"), (browser, "_servir_origine22"))
    avant = [getattr(module, nom, absent) for module, nom in noms]
    lecteurs = dict(readers.READERS)
    yield
    for (module, nom), valeur in zip(noms, avant):
        if valeur is not absent:
            setattr(module, nom, valeur)
        elif hasattr(module, nom):
            delattr(module, nom)
    readers.READERS.clear()
    readers.READERS.update(lecteurs)


def test_installed_games_are_served_and_survive_a_phase20_reinstall(sdk_restaure):
    from gga import browser, game as module_jeu, readers

    fichiers = b22.installer22()
    assert f"{b22.PREFIXE22}/{b22.DOSSIER20}/noyau20.js" in fichiers and f"{b20.PREFIXE20}/noyau20.js" in fichiers
    assert {"asteroid_capitalist", "cavebots", *b22.JEUX_INEDITS22} <= set(module_jeu.load_games())
    b22.installer22()
    b20.installer20()                      # what banc20 does at the start of every run
    jeux = module_jeu.load_games()
    assert len([j for j in jeux if j in b22.JEUX_INEDITS22]) == 10
    assert all(readers.READERS[j].hooks == () for j in b22.JEUX_INEDITS22)
    assert all(jeux[j].entry_path.is_file() for j in b22.JEUX_INEDITS22)
    serveur, port = browser._serve_assets({}, "jeton22")
    try:
        base = f"http://127.0.0.1:{port}/jeton22/"
        with urllib.request.urlopen(base+jeux["salles22"].entry) as r:
            page = r.read().decode()
        # the page's relative links, resolved as a browser does
        for src in ("../../jeux_banc20/noyau20.js", "../../jeux_banc20/moteur20.js", "jeu.js"):
            assert f'src="{src}"' in page
            with urllib.request.urlopen(urllib.parse.urljoin(base+jeux["salles22"].entry, src)) as r:
                corps = r.read()
            source = b20.RACINE20/Path(src).name if "banc20" in src else b22.RACINE22/"salles22"/src
            assert corps == source.read_bytes()
        with urllib.request.urlopen(base+jeux["menus20"].entry) as r:
            assert b"lancer20('menus20')" in r.read()
    finally:
        serveur.shutdown()
    assert "lancer20('salles22')" in page


def test_the_wide_part_has_four_seeds_per_game_and_starts_with_the_historical_ones():
    large, court = b22.plan22("inedits_large"), b22.plan22("inedits")
    assert len(large) == 40 and large[:20] == court
    assert [g for _, g, _ in large[::10]] == [*b20.GRAINES_INEDITS20, 15401, 63719] == list(b22.GRAINES_LARGES22)
    assert {s for _, _, s in large} == {180} and {j for j, _, _ in large} == set(b22.JEUX_INEDITS22)
    assert all(sum(j == jeu for j, _, _ in large) == 4 for jeu in b22.JEUX_INEDITS22)
    # restricted to the Phase 20 games, it is the Phase 20 wide part, in the same order
    assert [p for p in large if p[0] in b20.JEUX20] == b20.plan20("inedits_large")
    fumee = b22.plan22("fumee")
    assert [j for j, _, _ in fumee] == list(b22.JEUX_INEDITS22) and {s for _, _, s in fumee} == {60}
    assert b22.plan22("endurance") == b20.plan20("endurance")
    with pytest.raises(ValueError):
        b22.plan22("autre")


def episode(bras, jeu, graine, norm, brut=None, **extra):
    return {"bras": bras, "jeu": jeu, "graine": graine, "budget_s": 180, "dernier_t_s": 179.5,
            "score_local": {"normalized_bounds": [norm, norm], "raw_bounds": [brut or 100*norm]*2}, **extra}


PLAN = [(j, g, 180) for g in (1, 2) for j in ("tir20", "plateforme22", "colonie20")]
BRAS_A = {("tir20", 1): .2, ("tir20", 2): .4, ("plateforme22", 1): .1, ("plateforme22", 2): .3,
          ("colonie20", 1): .5, ("colonie20", 2): .7}
BRAS_B = {("tir20", 1): .3, ("tir20", 2): .4, ("plateforme22", 1): 0., ("plateforme22", 2): .5,
          ("colonie20", 1): .9, ("colonie20", 2): .7}


def fabriques():
    eps = [episode(b, j, g, v) for b, table in (("a", BRAS_A), ("b", BRAS_B)) for (j, g), v in table.items()]
    for e in eps:                          # an episode the reader never scored counts 0
        if (e["bras"], e["jeu"], e["graine"]) == ("b", "plateforme22", 1):
            e["score_local"] = {"raw": None}
    return eps


def test_aggregates_keep_the_management_game_apart():
    a = b22.agregats22([e for e in fabriques() if e["bras"] == "a"], PLAN)
    assert a["complet"] and a["jeux_core"] == 2
    assert a["M_core"] == pytest.approx(.25) and a["M_gestion"] == pytest.approx(.6)
    assert a["par_jeu"]["tir20"]["moyenne"] == pytest.approx(.3)
    assert a["par_jeu"]["tir20"]["ecart_type"] == pytest.approx(math.sqrt(.02))
    assert a["par_jeu"]["tir20"]["par_graine"] == {1: .2, 2: .4} and a["par_jeu"]["tir20"]["graines"] == 2
    assert a["par_jeu"]["colonie20"]["brut"] == pytest.approx(60)
    b = b22.agregats22([e for e in fabriques() if e["bras"] == "b"])                 # no plan: what the arm holds
    assert b["M_core"] == pytest.approx(.3) and b["M_gestion"] == pytest.approx(.8) and b["complet"]
    assert b["par_jeu"]["plateforme22"]["par_graine"][1] == 0.
    # one seed: no deviation; no management game: no M_gestion; a missing or cut episode: incomplete
    seul = b22.agregats22([episode("a", "tir20", 1, .2)], [("tir20", 1, 180)])
    assert seul["par_jeu"]["tir20"]["ecart_type"] is None and seul["M_gestion"] is None and seul["complet"]
    assert not b22.agregats22([e for e in fabriques() if e["bras"] == "a"][:-1], PLAN)["complet"]
    assert not b22.agregats22([{**episode("a", "tir20", 1, .2), "dernier_t_s": 90.}], [("tir20", 1, 180)])["complet"]
    vide = b22.agregats22([], PLAN)
    assert vide["M_core"] is None and vide["M_gestion"] is None and not vide["complet"]


def test_m_core_is_the_mean_over_nine_games_on_the_full_plan():
    plan = b22.plan22("inedits_large")
    eps = [episode("a", j, g, .9 if j == "colonie20" else .1*(1+b22.JEUX_CORE22.index(j) % 3)) for j, g, _ in plan]
    a = b22.agregats22(eps, plan)
    assert a["complet"] and a["jeux_core"] == 9 and len(a["par_jeu"]) == 10
    assert a["M_core"] == pytest.approx(.2) and a["M_gestion"] == pytest.approx(.9)
    assert all(d["graines"] == 4 and d["ecart_type"] == pytest.approx(0) for d in a["par_jeu"].values())


def test_paired_comparison_gives_the_difference_its_interval_and_the_pair_counts():
    c = b22.comparer22(fabriques(), "a", "b", PLAN)
    assert c["complet"] and c["equilibre"] and (c["reference"], c["candidat"]) == ("a", "b")
    assert c["M_core"] == {"a": pytest.approx(.25), "b": pytest.approx(.3)}
    assert c["M_gestion"] == {"a": pytest.approx(.6), "b": pytest.approx(.8)}
    # core pairs: +.1, 0, -.1, +.2
    assert c["difference"] == pytest.approx(.05)
    assert c["difference"] == pytest.approx(c["M_core"]["b"]-c["M_core"]["a"])
    assert c["moyenne_paires"] == pytest.approx(.05)
    demi = 3.182446305*math.sqrt(.05/3)/2                 # t(0.975, 3) * sd / sqrt(4)
    assert c["ic95"] == [pytest.approx(.05-demi), pytest.approx(.05+demi)] and not c["significatif"]
    assert (c["paires"], c["gagnees"], c["perdues"], c["egales"]) == (4, 2, 1, 1)
    assert c["par_jeu"] == {"tir20": pytest.approx(.05), "plateforme22": pytest.approx(.05)}
    assert c["difference_gestion"] == pytest.approx(.2) and c["paires_gestion"] == 2
    # swapping the arms mirrors everything
    d = b22.comparer22(fabriques(), "b", "a", PLAN)
    assert d["difference"] == pytest.approx(-.05) and (d["gagnees"], d["perdues"], d["egales"]) == (1, 2, 1)
    assert d["ic95"] == [pytest.approx(-.05-demi), pytest.approx(-.05+demi)]


def test_paired_comparison_flags_a_clear_gain_and_an_incomplete_plan():
    plan = [(j, g, 180) for g in (1, 2, 3, 4) for j in ("tir20", "salles22")]
    eps = [episode("a", j, g, .1*g) for j, g, _ in plan]
    eps += [episode("b", j, g, .1*g+.05+.01*(g % 2)) for j, g, _ in plan]
    c = b22.comparer22(eps, "a", "b", plan)
    assert c["paires"] == 8 and (c["gagnees"], c["perdues"], c["egales"]) == (8, 0, 0)
    assert c["difference"] == pytest.approx(.055) and c["ic95"][0] > 0 and c["significatif"]
    assert c["ic95"][0] < .055 < c["ic95"][1] and c["M_gestion"] == {"a": None, "b": None}
    assert c["difference_gestion"] is None and c["paires_gestion"] == 0
    # an arm compared with itself: nothing but ties, a zero-width interval
    soi = b22.comparer22(eps+[{**e, "bras": "c"} for e in eps if e["bras"] == "a"], "a", "c", plan)
    assert soi["egales"] == 8 and soi["ic95"] == [0., 0.] and not soi["significatif"]
    # a missing episode: its pair is dropped, the games no longer weigh the same number of pairs
    troue = b22.comparer22(eps[:-1], "a", "b", plan)
    assert troue["paires"] == 7 and not troue["complet"] and not troue["equilibre"]
    assert troue["moyenne_paires"] != pytest.approx(troue["difference"])
    assert b22.comparer22(eps[:1]+eps[8:9], "a", "b", plan)["ic95"] is None        # one pair: no interval


def test_student_quantiles_match_the_tables():
    for ddl, attendu in ((1, 12.7062047), (2, 4.3026527), (3, 3.1824463), (9, 2.2621572), (35, 2.0301079),
                         (1000, 1.9623391)):
        assert b22.quantile_t22(.975, ddl) == pytest.approx(attendu, abs=1e-6)
    assert b22.quantile_t22(.95, 7) == pytest.approx(1.8945786, abs=1e-6)
    assert b22.quantile_t22(.5, 4) == pytest.approx(0, abs=1e-9)
    with pytest.raises(ValueError):
        b22.quantile_t22(.975, 0)


def test_report_pairs_every_arm_against_the_reference():
    eps = fabriques()+[{**e, "bras": "c"} for e in fabriques() if e["bras"] == "a"]
    bilan = b22.bilan22(eps, PLAN, ("a", "b", "c"))
    assert bilan["reference"] == "a" and set(bilan["agregats"]) == {"a", "b", "c"}
    assert set(bilan["apparie"]) == {"b", "c"}
    assert bilan["apparie"]["b"]["difference"] == pytest.approx(.05) and bilan["apparie"]["c"]["egales"] == 4
    assert bilan["agregats"]["b"]["M_gestion"] == pytest.approx(.8)
    assert set(b22.bilan22(eps, PLAN, ("a", "b", "c"), reference="b")["apparie"]) == {"a", "c"}
    json.dumps(bilan)                                     # the report is written as JSON


def test_blocked_time_of_a_new_game_comes_from_its_reader_states():
    neuf = episode("a", "salles22", 1, .1, rendu={"state_s": {"menu": 20., "playing": 150., "terminal": 10.}},
                   details={"deaths": 1, "runs": [40]})
    assert b22.bloque22(neuf) == pytest.approx(1/6) and b20.bloque20(neuf) is None
    ancien = episode("a", "menus20", 1, .1, rendu={"state_s": {"menu": 30., "playing": 120., "terminal": 30.}})
    public = episode("a", "off_line", 1, .5, stats={"etats_banc19": {"PLAYING": 9, "MENU": 1}})
    assert b22.bloque22(ancien) == pytest.approx(1/3) and b22.bloque22(public) == pytest.approx(.1)
    ages = {"ages_sdk_ms": {"p50": 400., "p95": 600.}, "reponses_jouees": 10}
    m = b22.mesures22([{**neuf, **ages}, {**ancien, **ages}])
    assert m["bloque_moyen"] == pytest.approx(1/4) and m["episodes"] == 2 and m["erreurs"] == 0
