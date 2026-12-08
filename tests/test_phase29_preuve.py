"""Phase 29, stage 3: a controller keeps the hand only while the score the coach reads rises."""
from agent.codepolicy27 import CHAMP_CODE27
from agent.phase29 import JOUEUR_GAGNE_S29, PREUVE_S29, SANS_GAIN_MAX29, AgentPhase29
from tests.test_phase27 import COACH_JOUE, CONTROLE_FUITE
from tests.test_phase28 import Arene28
from tests.test_phase29_depart import partie


def coach(scores, codes):
    """A coach that reads the score `scores(n)` at its n-th reply and sends a controller at the replies `codes`
    (each one a new version)."""
    compte = [0]

    def repondre(corps):
        compte[0] += 1
        texte = COACH_JOUE.replace("SCORE: 10", f"SCORE: {scores(compte[0])}")
        if compte[0] in codes:
            texte += "\nCODE:\n```python\n"+CONTROLE_FUITE.replace("'n'", f"'n{compte[0]}'")+"```\n"
        return texte
    return repondre


def jouer(ticks, scores, codes, **options):
    env = Arene28(rouges=((150, 0), (60, -80)), chute=4.)
    notes, agent, faux = partie(AgentPhase29, env, ticks, acteur="hold ArrowRight 300", coach=coach(scores, codes),
                                pilotes=True, **options)
    return [k for k, (n, _) in enumerate(notes) if n.startswith("pilote")], agent, faux


def test_controleur_qui_ne_fait_pas_monter_le_score_rend_la_main_puis_le_coach_n_en_ecrit_plus():
    assert SANS_GAIN_MAX29 == 2 and PREUVE_S29 >= 2*JOUEUR_GAGNE_S29 > 0
    plat = lambda n: 10
    avant, a27, _ = jouer(760, plat, (2, 12, 16, 25))
    apres, agent, faux = jouer(760, plat, (2, 12, 16, 25), preuve=True)
    stats, evenements = agent.statistiques, agent.pilotage.evenements
    # Phase 27: every version plays on, whatever the score does
    assert len(avant) >= 650 and all(a27.statistiques[k] == 0 for k in a27.statistiques if k.endswith("29"))
    # here the first one has PREUVE_S29 seconds from the decision it took the hand at, and the coach is told why
    assert apres[0] == avant[0] and stats["pilotes_sans_gain29"] == 2
    premier = max(k for k in apres if k < 300)
    assert PREUVE_S29-.5 <= .2*(premier-apres[0]) <= PREUVE_S29+7.                # (a reading every six seconds)
    assert sum("handed back: no gain of score" in e for e in evenements) == 2
    systemes = [c["messages"][0]["content"] for c, r in zip(faux.corps, faux.roles) if r == "coach"]
    textes_coach = [c["messages"][-1]["content"][-1]["text"] for c, r in zip(faux.corps, faux.roles) if r == "coach"]
    assert any("stopped: it played" in t and "the score did not rise (read 10, 10, 10" in t for t in textes_coach)
    # the second one stopped too: no controller is asked for any more in this game, and one sent anyway is refused
    assert stats["codes_fermes29"] == 1 and agent.code_ferme29 and stats["pilotes_refuses_fermes29"] == 1
    assert CHAMP_CODE27.strip() in str(systemes[2]) and CHAMP_CODE27.strip() not in str(systemes[-1])
    assert not agent.pilotage.actif() and max(apres) < 600
    assert any("two controllers played in this game without any gain of score" in t for t in textes_coach)


def test_controleur_sous_lequel_le_score_monte_garde_la_main():
    monte = lambda n: 10*n
    avant, _, _ = jouer(420, monte, (2,))
    apres, agent, _ = jouer(420, monte, (2,), preuve=True)
    assert apres == avant and len(apres) >= 300                                     # the same game, decision for decision
    assert not any(agent.statistiques[k] for k in ("pilotes_sans_gain29", "pilotes_apres_joueur29", "codes_fermes29"))


def test_controleur_qui_prend_la_main_a_un_joueur_qui_marquait_a_moins_de_temps():
    monte_puis_plat = lambda n: 10*min(n, 4)                                        # the score rises under the player ...
    avant, _, _ = jouer(330, monte_puis_plat, (4,))
    apres, agent, _ = jouer(330, monte_puis_plat, (4,), preuve=True)                # ... and no more under the controller
    assert apres[0] == avant[0] and len(avant) >= 200
    assert JOUEUR_GAGNE_S29-.5 <= .2*(max(apres)-apres[0]) <= JOUEUR_GAGNE_S29+7. < PREUVE_S29
    assert agent.statistiques["pilotes_apres_joueur29"] == agent.statistiques["pilotes_sans_gain29"] == 1
    assert "while it was rising under the player before" in agent.pilotage.note


def test_touches_lues_dans_les_controles_sans_celles_qui_remettent_a_zero():
    from agent.phase29 import touches29

    assert touches29("Press Space to play. The arrow keys or WASD move the cat.") == [
        "Space", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d"]
    assert touches29("Click a tile to slide it, or use the arrow keys (one tile) or W, A, S, D (a whole row). "
                     "Escape toggles help and Space resets the board.") == [
        "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d"]          # no Escape, no Space
    assert touches29("Press the Left and Right arrow keys to push; X fires; after game over press Backspace.") == [
        "ArrowLeft", "ArrowRight", "x"]
    assert touches29("Press A or the left arrow to steer left, D or the right arrow to steer right.") == ["ArrowLeft", "ArrowRight", "a", "d"]
    assert touches29("A coin is worth ten points. Press Enter to pause.") == []           # an article is no key
    assert touches29("Mouse: click the upgrade buttons; the unicorn gallops by itself.") == [] and touches29(None) == []
    assert touches29("Hold the mouse button to grow a bridge and release to lay it down.") == []


def test_touches_jamais_envoyees_essayees_par_la_boucle_quand_le_score_stagne():
    from agent.phase29 import ESSAI_CALME29, ESSAI_ECART29, ESSAI_TENUE29
    from tests.test_phase28 import textes
    from tests.test_phase29_depart import JOUE, Titre29

    def jouer_titre(coach, **options):
        env = Titre29()                                      # "Press Space to start. Arrow keys move."
        notes, agent, faux = partie(AgentPhase29, env, 400, acteur="hold ArrowRight 300", coach=coach, **options)
        return [(round(.2*k, 1), n) for k, (n, _) in enumerate(notes) if n.startswith("essai")], agent, faux, notes
    essais, agent, faux, notes = jouer_titre(JOUE, essais=True)
    # the score never rises: after ESSAI_CALME29 seconds the keys of the controls nobody sent, taps then holds
    # (Space was tapped by the start step, ArrowRight is held by the player)
    assert [n for _, n in essais] == ["essai: tap ArrowLeft", "essai: tap ArrowRight", "essai: tap ArrowUp", "essai: tap ArrowDown",
                                      f"essai: hold Space {ESSAI_TENUE29}", f"essai: hold ArrowLeft {ESSAI_TENUE29}",
                                      f"essai: hold ArrowUp {ESSAI_TENUE29}", f"essai: hold ArrowDown {ESSAI_TENUE29}"]
    assert essais[0][0] >= ESSAI_CALME29 and all(b-a >= ESSAI_ECART29 for (a, _), (b, _) in zip(essais, essais[1:]))
    assert agent.statistiques["essais29"] == 8 == len(agent.essais_faits29)
    assert agent.statistiques["macros_strictes"] <= agent.statistiques["reponses"]        # (a try is no reply of the player)
    dits = "Keys the loop tried on its own while the score stalled"
    assert any(dits in t and "tap ArrowLeft " in t for t in textes(faux, "actor")[-3:])
    assert any(dits in t and f"hold ArrowDown {ESSAI_TENUE29} " in t for t in textes(faux, "coach")[-2:])
    assert sum(n.startswith("acteur: ") for n, _ in notes) >= 150                        # eight decisions of four hundred
    # a score that rises: nothing is tried; and without the brick, nothing either
    compte = [0]

    def monte(corps):
        compte[0] += 1
        return JOUE.replace("SCORE: ?", f"SCORE: {10*compte[0]}")
    assert jouer_titre(monte, essais=True)[0] == [] and jouer_titre(JOUE)[0] == []


def test_controleur_ecrit_sans_son_champ_code_lu_quand_meme():
    from tests.test_phase29_depart import partie

    sans_champ = COACH_JOUE+"\n```python\n"+CONTROLE_FUITE+"```\n"
    assert "CODE" not in sans_champ
    lances = {}
    for code_libre in (False, True):
        compte = [0]

        def coach(corps):
            compte[0] += 1
            return sans_champ if compte[0] == 2 else COACH_JOUE
        env = Arene28(rouges=((150, 0), (60, -80)), chute=4.)
        notes, agent, _ = partie(AgentPhase29, env, 160, acteur="hold ArrowRight 300", coach=coach, pilotes=True,
                                 code_libre=code_libre)
        lances[code_libre] = (agent.statistiques["pilotes_lances27"], agent.statistiques["codes_sans_champ29"],
                              sum(n.startswith("pilote") for n, _ in notes))
    assert lances[False] == (0, 0, 0)                                      # Phase 27: the code is lost
    assert lances[True][0] == 1 and lances[True][1] == 1 and lances[True][2] >= 50       # here it plays
