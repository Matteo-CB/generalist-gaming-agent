"""Régressions de perception, d'isolement et d'arbitrage de la Phase 9."""

import unittest

import numpy as np

from agent.candidat_phase6 import AgentPhase6
from agent.commandes_phase7 import capacites_publiques
from agent.etat_partage_phase9 import PropositionPartagee, SuiviPartage, arbitrer_partage, candidat_partage_phase9, ndimage
from agent.memoire_evenements import MemoireConditionnelle
from agent.protocole import Action, Observation
from notebooks.generer_phase9 import assembler_phase9
from outils.verrou_kaggle import CandidatKaggle, choisir_candidat_kaggle


class TestPhase9(unittest.TestCase):
    @unittest.skipIf(ndimage is None, "Ablation de perception avec SciPy")
    def test_suivi_phase9_conserve_identite_malgre_occlusion_et_permutation(self):
        image = np.zeros((100, 150, 3), dtype=np.int16)
        image[40:56, 60:76] = (35, 185, 71)
        suivi = SuiviPartage()
        suivi.observer(image)
        identifiant, = suivi.pistes
        suivi.observer(np.zeros_like(image))
        assert identifiant not in suivi.pistes
        suivi.observer(image[:, :, [2, 0, 1]])
        assert tuple(suivi.pistes) == (identifiant,)
        assert suivi.pistes[identifiant].observations == 1


    def test_arbitre_phase9_verifie_legale_et_gain_conservateur(self):
        profil = capacites_publiques("Only legal actions\nArrowLeft: move left\nArrowRight: move right")
        reference = Action("wait", {"duration_ms": 160})
        outils = {"press_key", "wait"}
        assert arbitrer_partage(PropositionPartagee("ArrowUp", .2, .02, 0), reference, profil, outils) is reference
        assert arbitrer_partage(PropositionPartagee("ArrowLeft", .029, .02, 0), reference, profil, outils) is reference
        assert arbitrer_partage(PropositionPartagee("ArrowLeft", .2, .02, 0), reference, profil, outils).params["key"] == "ArrowLeft"


    def test_agent_phase9_hors_domaine_identique_et_module_autonome(self):
        base = AgentPhase6()
        candidat = candidat_partage_phase9(AgentPhase6)()
        for t in (0., .2, .4, 0., .2):
            obs = Observation(b"", t, info={"description": "Avoid the hazards", "controls": "Use the arrow keys."})
            assert candidat.step(obs, []) == base.step(obs, [])
            assert not candidat.etat_partage.historique
        source = assembler_phase9()
        assert "from agent." not in source
        compile(source, "agent.py", "exec")


    def test_qualification_experimentale_dissociee_de_la_promotion(self):
        champion = CandidatKaggle("champion", 1, True, True, .5)
        challenger = CandidatKaggle("challenger", 3, True, False, .6)
        non_qualifie = CandidatKaggle("non_qualifie", 4, False, False, .8)
        candidats = [champion, challenger, non_qualifie]
        assert choisir_candidat_kaggle(candidats) is champion
        assert choisir_candidat_kaggle(candidats, revisions_autorisees={"challenger", "non_qualifie"}) is challenger
        assert choisir_candidat_kaggle(candidats, revisions_autorisees=set()) is None

    def test_precondition_apprise_et_revision_apres_contre_exemple(self):
        memoire = MemoireConditionnelle((0,), 4)
        observations = memoire.observations[0]
        observations.extend(((1, 3), (5, 7), (0, 0), (4, 4)))
        memoire.regles[0] = memoire._induire(0)
        assert memoire._predire(9, 0) == 11
        assert memoire._predire(8, 0) is None
        observations.append((9, 9))
        memoire.regles[0] = memoire._induire(0)
        assert memoire._predire(9, 0) is None
