from __future__ import annotations
import json,types,sys,tempfile,unittest
from pathlib import Path

from agent.candidat_phase6 import AgentPhase6
from agent.candidat_phase8 import AgentPhase8
from agent.portefeuille_phase8 import PortefeuilleCombat, OffreCompetence
from agent.protocole import Observation, ToolSpec
from evaluation.promotion_phase8 import Mesure8, decider_promotion, inscrire_preuves
from notebooks.generer_notebook import assembler_code_agent


class Phase8Test(unittest.TestCase):
    def test_replis_proteges_meme_action(self):
        champion, candidat = AgentPhase6(), AgentPhase8(dosage=False, trajectoire=False)
        briefs=(
            ("Keep jumping upward across platforms.", "Use the left and right arrow keys to move horizontally."),
            ("Use the paddle to bounce the ball.", "Press Space to start. Use arrow keys."),
            ("Merge tiles.", "Use the arrow keys for one grid step per press. The game is turn-based."),
            ("Avoid obstacles.", "ACTION SPACE (ONLY LEGAL ACTIONS):\n- Wait: Continue straight.\n- Arrow Left: Move left\n- Arrow Right: Move right"),
        )
        for f,(b,c) in enumerate(briefs):
            for i in range(5):
                obs=Observation(b"",i*.2,info={"description":b,"controls":c})
                a,d=champion.step(obs,[]),candidat.step(obs,[])
                self.assertEqual((a.tool,a.params),(d.tool,d.params),(f,i))
    def test_impulsion_disponible(self):
        a=AgentPhase8(strategie="impulsion")
        info={"description":"Stay alive and hit the opponent.","controls":"Use A and D to move. Space to jump. J to attack."}
        outils=[ToolSpec("press_key","",{}),ToolSpec("wait","",{})]
        a.step(Observation(b"",0.,info=info),outils)
        x=a.step(Observation(b"",.2,info=info),outils)
        self.assertEqual((x.tool,x.params),("press_key",{"key":"j","hold_ms":130}))
    def test_trajectoire_declares_le_repli_droit(self):
        info={"description":"Avoid obstacles.", "controls":"ACTION SPACE (ONLY LEGAL ACTIONS):\n"
              "- Wait: Continue straight.\n- Arrow Left: Move left\n- Arrow Right: Move right."}
        self.assertEqual(AgentPhase8().step(Observation(b"",0.,info=info),[]).tool,"wait")
    def test_credit_different_et_refus(self):
        a=PortefeuilleCombat("ucb")
        a.enregistrer_acte("stable","impulsion")
        a.enregistrer_acte("stable","visuel")
        a.credit(.06,0.,valide=True)
        self.assertGreater(a.stats_combat["stable","impulsion"][1],a.stats_combat["stable","visuel"][1])
        a.credit(.02,0.,valide=False)
        self.assertEqual(len(a.historique_combat),0)
    def test_aucune_promotion_si_manquant_ou_regression(self):
        p=json.loads((Path(__file__).resolve().parents[1]/"evaluation/protocole_phase8.json").read_bytes())
        mesures=[Mesure8(f"f{i//2}",f"t{i}","1",.4,.55) for i in range(16)]
        t={(a.famille,a.jeu,a.repetition) for a in mesures}
        preuves=dict(relais_parties=32,relais_refus=0,prive_hors_ligne=True,tests=True,reproductible=True,agents_complets_muraux=True)
        r=decider_promotion("a","b",mesures,t,{"f0"},p,preuves)
        self.assertTrue(r["qualifie"])
        r=decider_promotion("a","b",mesures[1:],t,{"f0"},p,preuves)
        self.assertEqual(r["active"],"a")
        mesures[0]=Mesure8("f0","t0","1",.4,.1)
        r=decider_promotion("a","b",mesures,t,{"f0"},p,preuves)
        self.assertEqual(r["active"],"a")
        self.assertFalse(r["criteres"]["non_regression"])
        with tempfile.TemporaryDirectory() as temp:
            dest=inscrire_preuves(temp,r)
            self.assertEqual(inscrire_preuves(temp,r),dest)
    def test_candidat_notebook_autonome(self):
        m=types.ModuleType("phase8_test_flat")
        sys.modules[m.__name__]=m
        try:
            exec(assembler_code_agent(candidat=True,phase8=True),vars(m))
            self.assertIsInstance(m.Agent(),m.AgentPhase8)
        finally:
            sys.modules.pop(m.__name__)
