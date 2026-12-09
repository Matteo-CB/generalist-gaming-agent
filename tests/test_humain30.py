"""Phase 30, step 1: the human reference of the development bench (everything but the browser)."""
import pytest

from agent.mesure30 import EXEMPLES30
from evaluation.humain30 import (BANC30, COEUR30, COMMUNS30, ECARTES30, RESERVE30, SECONDES30, SUITE30, VUE30, bilan30,
                                 depart30, ecrire30, fenetre30, fusion30, moitie30, ordre30, page_consigne30,
                                 page_resultat30, parties30, reference30, score30, titre30)
from evaluation.openjam28 import CALIBRATION28, ECHANTILLON28


def test_le_banc_compte_quarante_jeux_et_aucun_jeu_de_la_competition():
    assert len(BANC30) == 40 == len(set(BANC30)) and BANC30 == (*COEUR30, *SUITE30)
    assert sorted(COEUR30) == sorted(ECHANTILLON28) == sorted(CALIBRATION28)       # the twenty of Phase 28, all of them
    assert not set(BANC30) & set(RESERVE30) and not (set(BANC30) | set(RESERVE30)) & set(ECARTES30)
    assert len(set(BANC30) | set(RESERVE30) | set(ECARTES30)) == 54                # every game of the test set has a place
    assert not set(EXEMPLES30) & (set(BANC30) | set(RESERVE30)) and "off_line" in ECARTES30
    assert VUE30 == (1600, 1000) and SECONDES30 == 600                             # the agents' view, Kaggle's ten minutes


def test_l_ordre_ne_redonne_jamais_un_jeu_deja_joue():
    assert ordre30() == list(BANC30)
    assert ordre30(BANC30[:3]) == list(BANC30[3:]) and ordre30(BANC30) == []
    assert ordre30((), ["tir", BANC30[5]]) == [BANC30[5], "tir"]      # a reserve game only when asked for, the bench's order
    assert ordre30([BANC30[5]], ["tir", BANC30[5]]) == ["tir"]
    for jeu in ("off_line", "blarglike", "not_a_game"):
        with pytest.raises(ValueError):
            ordre30((), [jeu])


def test_deux_joueurs_se_partagent_le_banc_sauf_six_jeux_communs():
    un, deux = moitie30(1), moitie30(2)
    assert set(un) | set(deux) == set(BANC30) and set(un) & set(deux) == set(BANC30[:COMMUNS30])
    assert len(un) == len(deux) == 23 and un[:6] == deux[:6] == BANC30[:6] == COEUR30[:6]
    assert ordre30((), un) == list(un) and ordre30(un[:7], un) == list(un[7:])      # a half is played in the bench's order
    for autre in (0, 3, None):
        with pytest.raises(ValueError):
            moitie30(autre)


def test_la_fenetre_donne_la_vue_des_agents_ou_reduit_la_page():
    echelle, bornes = fenetre30(1920, 1032, 16, 39)                   # 1080p: the page fits, the border hangs under the taskbar
    assert echelle == 1. and bornes == {"left": 152, "top": 0, "width": 1616, "height": 1039}
    assert fenetre30(1920, 1032, 16, 39, gauche=1920, haut=-200)[1]["left"] == 2072
    assert fenetre30(2560, 1392, 16, 39) == (1., {"left": 472, "top": 0, "width": 1616, "height": 1039})
    echelle, bornes = fenetre30(1536, 816, 16, 39)                    # a laptop at 125 %: the whole page, drawn smaller
    assert echelle == .785 and bornes == {"left": 132, "top": 0, "width": 1272, "height": 824}
    assert bornes["height"]-8 <= 816 and bornes["width"]-16 <= 1536
    echelle, bornes = fenetre30(1280, 1400, 16, 39)                   # a narrow screen: the width decides
    assert echelle == .8 and bornes["width"] == 1296 and bornes["left"] == -8


def test_le_meilleur_score_survit_a_un_rechargement_de_la_page():
    etat = depart30()
    fusion30(etat, None, 0.)                                          # the page is still loading
    fusion30(etat, {"brut": None, "etats": ["menu"], "origine": 1., "images": 10}, .2)
    assert etat["brut"] is None and etat["progres"] == {0: None}
    fusion30(etat, {"brut": 40, "etats": ["playing"], "origine": 1., "images": 600}, 29.)
    fusion30(etat, {"brut": 174, "etats": ["playing"], "origine": 1., "images": 2000}, 35.)
    fusion30(etat, {"brut": None, "etats": [], "origine": 2., "images": 5}, 61.)           # the game reloaded its page
    fusion30(etat, {"brut": 12, "etats": ["playing", "terminal"], "origine": 2., "images": 900}, 95.)
    fusion30(etat, {"brut": True, "etats": [], "origine": 2., "images": 901}, 96.)         # not a number: not a score
    assert etat["brut"] == 174 and etat["documents"] == 2 and etat["etats"] == {"menu", "playing", "terminal"}
    assert etat["progres"] == {0: 40, 1: 174, 2: 174, 3: 174} and sum(etat["images"].values()) == 2901
    negatif = fusion30(fusion30(depart30(), {"brut": -5, "etats": ["playing"], "origine": 1.}, 1.),
                       {"brut": -9, "etats": ["playing"], "origine": 1.}, 2.)
    assert negatif["brut"] == -5 and negatif["images"] == {}


def test_le_joueur_lit_ce_que_lit_un_agent_et_rien_d_autre():
    spec = {"description": "Dodge <rocks> & collect cells.", "controls": "Arrow keys move.", "genre": "Shooter",
            "entry": "jeux/secret_game/index.html", "source": "https://github.com/someone/secret-game"}
    page = page_consigne30("secret_game", spec, 3, 40, 600)
    assert "Dodge &lt;rocks&gt; &amp; collect cells." in page and "Arrow keys move." in page
    assert "Jeu 3 sur 40" in page and "joue 10 minutes" in page and "interrompue" not in page
    assert "secret" not in page and "Shooter" not in page and "someone" not in page      # no name, no kind, no source
    assert "joue 1 minute<" in page_consigne30("secret_game", spec, 1, 1, 60)
    assert "joue 45 secondes<" in page_consigne30("secret_game", spec, 1, 1, 45)
    assert "42 s dans une partie interrompue" in page_consigne30("secret_game", spec, 1, 1, 600, deja=42.)
    assert ">174<" in page_resultat30({"brut": 174.}, 2) and "Jeu suivant (2 restants)" in page_resultat30({"brut": 174.}, 2)
    assert "Jeu suivant (1 restant)" in page_resultat30({"brut": 1.5}, 1) and ">1.5<" in page_resultat30({"brut": 1.5}, 1)
    assert "aucun score lu" in page_resultat30({"brut": None}, 0) and "Terminer" in page_resultat30({"brut": None}, 0)
    assert [titre30(t) for t in (600, 599.2, 61, .4, 0, -3)] == [
        "10:00 restantes", "10:00 restantes", "01:01 restantes", "00:01 restantes", "00:00 restantes", "00:00 restantes"]


def test_la_reference_est_la_moyenne_des_parties_completes_non_ecartees(tmp_path):
    def partie(joueur, jeu, brut, **plus):
        ecrire30(tmp_path/joueur/f"{jeu}.json", {"jeu": jeu, "joueur": joueur, "statut": "complete", "brut": brut,
                                                 "ecartee": False, "note": "", **plus})

    a, b, c = BANC30[:3]
    partie("matteo", a, 100)
    partie("ajwad", a, 300)
    partie("matteo", b, 50, ecartee=True, note="score lu faux")
    partie("ajwad", b, 80)
    partie("matteo", c, None)                                         # the reader never gave a number
    ecrire30(tmp_path/"ajwad"/f"{c}.interrompue-1.json", {"jeu": c, "joueur": "ajwad", "statut": "interrompue",
                                                         "brut": 7, "joue_s": 42.})
    ecrire30(tmp_path/"ajwad"/f"{c}.interrompue-2.json", {"jeu": c, "joueur": "ajwad", "statut": "interrompue",
                                                         "brut": 9, "joue_s": 8.})
    d = BANC30[3]
    ecrire30(tmp_path/"ajwad"/f"{d}.panne.json", {"jeu": d, "joueur": "ajwad", "statut": "panne", "brut": None,
                                                 "joue_s": 0., "erreur": "Timeout 60000ms exceeded."})
    faites, vues, pannes = parties30(tmp_path/"ajwad")
    assert sorted(faites) == sorted([a, b]) and vues == {c: 50.} and pannes == {d}
    assert ordre30(faites)[0] == c                                    # an interrupted game is still to be played
    assert ordre30({*faites, *pannes})[:2] == [c, BANC30[4]]          # a page that did not load is not offered again
    bilan = bilan30(tmp_path)
    assert list(bilan) == [a, b, c]
    assert bilan[a]["reference"] == 200. and bilan[a]["joueurs"] == {"ajwad": 300, "matteo": 100}
    assert bilan[b]["reference"] == 80. and bilan[b]["ecartees"] == ["matteo"]
    assert bilan[b]["notes"] == {"matteo": "score lu faux"}
    assert bilan[c]["reference"] is None and bilan[c]["sans_lecture"] == ["matteo"] and bilan[c]["joueurs"] == {"matteo": None}
    assert reference30([]) is None and reference30([None, 4]) == 4.
    assert bilan30(tmp_path/"pas_encore") == {}                       # nobody has played yet
    assert not list(tmp_path.rglob("*.tmp"))


def test_la_note_suit_la_regle_de_kaggle():
    assert score30(50, 200) == .25 and score30(500, 200) == 1. and score30(-3, 200) == 0.
    assert score30(60, 200, repos=20) == pytest.approx(40/180) and score30(10, 200, repos=20) == 0.
    assert score30(50, None) is None and score30(None, 200) is None and score30(50, 20, repos=20) is None
    officiel = pytest.importorskip("gga.scoring")
    for brut, reference, repos in ((50, 200, 0), (500, 200, 0), (60, 200, 20), (10, 200, 20), (199, 200, 199.5)):
        assert score30(brut, reference, repos) == pytest.approx(officiel.normalize(brut, reference, "maximize", repos))
