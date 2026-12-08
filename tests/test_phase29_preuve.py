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
