"""Phase 30, step 0: the measurement mode "hidden games only"."""
import hashlib
from types import SimpleNamespace

from agent.mesure30 import EXEMPLES30, caches_seuls30, exemple30
from agent.phase27 import AgentPhase27, Client27
from notebooks.generer_phase27 import code_bras27
from notebooks.generer_phase30 import BRAS30, code_caches30
from tests.test_phase27 import attendre_coach, serveur27
from tests.test_phase28 import Arene28

FINAL27 = "38b273c5f95a9d6157cf3d7a4db308e04c096fb1a346d54fbc39e680f2d791e4"     # the source rated 0.188, 0.142, 0.178


def exemple(jeu, t=0., *, identifiant=True):
    info = {"description": EXEMPLES30[jeu]+", and the rest of its brief.", "controls": "Arrow keys.", "width": 400,
            "height": 250, "remaining_s": 600.-t}
    if identifiant:
        info = {"game_id": jeu, "title": jeu.title(), "genre": "Action", **info}
    return SimpleNamespace(image=b"", elapsed_s=t, info=info, last_action={}, frames=[], history=[])


def test_les_quatre_jeux_d_exemple_sont_reconnus_et_eux_seuls():
    assert sorted(EXEMPLES30) == ["asteroid_capitalist", "blarglike", "cavebots", "off_line"]
    for jeu in EXEMPLES30:
        assert exemple30(exemple(jeu)) and exemple30(exemple(jeu, identifiant=False))      # by id, or by the brief
    cache = Arene28().obs(0.)
    assert "game_id" not in cache.info and not exemple30(cache)
    assert not exemple30(SimpleNamespace(info=None)) and not exemple30(SimpleNamespace())
    assert not exemple30(SimpleNamespace(info={"game_id": "another_game", "description": "Stay alive."}))


def test_un_jeu_d_exemple_n_atteint_jamais_l_agent():
    vues = []

    class Temoin:
        def step(self, obs, tools):
            vues.append(obs)
            return "joue"

    agent = caches_seuls30(Temoin)()
    cache = Arene28().obs(.2)
    action = agent.step(exemple("off_line"), [])
    assert (action.tool, action.params, action.meta) == ("skip", {}, {"mesure30": "exemple"}) and not vues
    assert agent.step(cache, ["outil"]) == "joue" and vues == [cache] and agent.repos30 == 1


def test_un_jeu_cache_est_joue_a_l_identique_de_27_final():
    """27-final alone and 27-final in the measurement mode, on two copies of the same hidden game with the same
    replies of the engine; the second one is handed sample games before the game and in the middle of it."""
    def jouer(classe, intrus):
        ouvrir = serveur27(acteur="hold ArrowRight 300")
        agent = classe(Client27(ouvrir=ouvrir), pilotes=True)
        agent.avec_grille = False
        env, actions, retour = Arene28(), [], None
        try:
            for k in range(40):
                if k in intrus:
                    assert agent.step(exemple("cavebots", round(.2*k, 2)), []).tool == "skip"
                attendre_coach(agent)
                action = agent.step(env.obs(round(.2*k, 2), retour), [])
                retour = env.appliquer(action)
                actions.append((action.tool, action.params, action.meta.get("phase21")))
            attendre_coach(agent)
            return actions, ouvrir.faux.corps
        finally:
            agent.fermer()

    seul, requetes_seul = jouer(AgentPhase27, ())
    mesure, requetes_mesure = jouer(caches_seuls30(AgentPhase27), (0, 17))
    assert mesure == seul and len({outil for outil, *_ in seul}) > 1
    assert requetes_mesure == requetes_seul


def test_le_fichier_du_notebook_est_la_source_notee_puis_le_mode():
    assert sorted(BRAS30) == ["27-final", "29-candidat-e"]
    final = code_bras27("27-final")
    assert hashlib.sha256(final.encode()).hexdigest() == FINAL27
    source = code_caches30("27-final")
    assert source.startswith(final) and source.rstrip().endswith("Agent = caches_seuls30(Agent)")
    assert "from agent" not in source[len(final):]
    espace = {"__name__": "agent30"}
    exec(compile(source, "phase30-agent.py", "exec"), espace)
    assert issubclass(espace["Agent"], espace["AgentPhase27"]) and espace["Agent"].__name__ == "AgentCaches30"
    agent = espace["Agent"](espace["Client27"](ouvrir=serveur27(acteur="hold ArrowRight 300")))
    try:
        for jeu in EXEMPLES30:
            assert agent.step(exemple(jeu), []).tool == "skip"
        assert agent.repos30 == 4 and agent.statistiques["decisions"] == 0
        assert agent.step(Arene28().obs(0.), []).tool != "" and agent.statistiques["decisions"] == 1
    finally:
        agent.fermer()
