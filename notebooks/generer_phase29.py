"""Assemble the standalone Phase 29 agent and prepare its private qualification notebook.

Arms: 29-socle (27-final, request for request: no brick), then the bricks of stage 1 over it - 29-grammaire (the
player's reply decoded under the command language), 29-grille (one picture and the stable text with the
instructions, the grammar, the coach started after the player and asked at one effort); then stage 2 over the
grid - 29-depart (the start step played once, the calm alert), 29-vif (and the way out of an end screen played
again, a paused controller that plays again by itself, the motion of a decision measured on frames decoded
small: the arm of the stage's first duel), 29-zero (the arm the stage keeps: the start step, the light motion
measure, and several moves of the coach played one by one in turns mode; no calm alert, no way out of end
screens, no resume: that duel showed no effect of theirs); then stage 3 - 29-preuve (a controller keeps the hand only while the score rises), 29-essais (and
the keys of the controls nobody sent, tried by the loop while the score stalls); and the two candidates of the
phase, measured against 27-final - 29-candidat (29-zero with the loop's own code made lighter: the coach's request
written in its own thread, the player's picture reduced in two steps) and 29-candidat-e (the same with the two
bricks of stage 3), 29-candidat-x (29-candidat with the coach asked at its largest effort from one end of a game
to the other, where the others ask a medium one), 29-candidat-a (29-candidat-e with the screen of the player's
previous reply shown again, small), 29-rupture (29-candidat-e with the coach taking the hand with any input for
every game where each input must be thought, timed or measured, and its controllers read without their CODE field).
Nothing is pushed anywhere.
"""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import preparer_qualification_agent20
from notebooks.generer_phase22 import budget_gpu22
from notebooks.generer_phase27 import MOTEUR_A27, code27

MODULES29 = ("phase29.py",)
GRILLE29 = {"grammaire": True, "requete": True, "effort_constant": True, "coach_apres": True}
DEPART29 = {**GRILLE29, "ouverture": True, "alerte": True}
VIF29 = {**DEPART29, "reprise": True, "leger": True}
ZERO29 = {**GRILLE29, "ouverture": True, "leger": True, "plans": True}
PREUVE29 = {**ZERO29, "preuve": True}
ESSAIS29 = {**PREUVE29, "essais": True}
CANDIDAT29 = {**ZERO29, "fond": True, "rapide": True}
CANDIDAT_E29 = {**CANDIDAT29, "preuve": True, "essais": True}
CANDIDAT_X29 = {**CANDIDAT29, "effort": "xhigh"}
CANDIDAT_A29 = {**CANDIDAT_E29, "avant": True}
RUPTURE29 = {**CANDIDAT_E29, "code_libre": True, "tours_libres": True, "consigne_tours": True}
RUPTURE_VIVE29 = {**CANDIDAT_E29, "code_libre": True, "tours_libres": True, "tours_vifs": True}
BRAS29 = {"29-socle": {}, "29-grammaire": {"grammaire": True}, "29-grille": GRILLE29, "29-depart": DEPART29,
          "29-vif": VIF29, "29-zero": ZERO29, "29-preuve": PREUVE29, "29-essais": ESSAIS29,
          "29-candidat": CANDIDAT29, "29-candidat-e": CANDIDAT_E29, "29-candidat-x": CANDIDAT_X29,
          "29-candidat-a": CANDIDAT_A29, "29-rupture": RUPTURE29,
          "29-rupture-vive": RUPTURE_VIVE29}
# The engine stays the one of Phases 27 and 28, launch settings included. Its ordering of requests by priority asks
# for another scheduling policy than the one it runs under ("fcfs" or "lof", not "lpm"): not measured, not used;
# the calibration met the player's budget without it.


def code29(**briques):
    inconnues = set(briques)-{"grammaire", "requete", "effort_constant", "coach_apres", "priorite", "ouverture", "alerte", "reprise", "leger", "preuve", "plans", "essais", "fond", "rapide", "effort", "avant", "code_libre", "tours_libres", "consigne_tours", "tours_vifs"}
    if inconnues:
        raise ValueError("Unknown brick: "+", ".join(sorted(inconnues)))
    source = code27(pilotes=True).rsplit("\nclass Agent(AgentPhase27):", 1)[0]
    source += "".join(aplatir15b(RACINE11/"agent"/nom, ("agent.",)) for nom in MODULES29)
    source += (
        "\nclass Agent(AgentPhase29):\n"
        "    def __init__(self, client=None):\n"
        "        super().__init__(client, pilotes=True"
        + "".join(f", {nom}={(str(valeur) if nom == 'effort' else bool(valeur))!r}" for nom, valeur in sorted(briques.items()))+")\n"
    )
    compile(source, "phase29-agent.py", "exec")
    return source


def code_bras29(bras):
    return code29(**BRAS29[bras])


def preparer29(source, destination, revision, bras):
    """The private qualification notebook of one arm, under its own name (the official gateway serves that arm
    alone, as it would a candidate)."""
    if bras not in BRAS29:
        raise ValueError("Unknown arm")
    candidat = f"gga-phase{bras}-qualif-{revision[:7]}"
    preparer_qualification_agent20(source, destination/candidat, revision, code_bras29(bras),
                                   racine=RACINE11, moteur=MOTEUR_A27, slug=candidat, phase="29")
    plan = {"notebooks": [candidat], "a_lancer": [], "soumissions": "Save & Run vert requis",
            "moteur": MOTEUR_A27["nom"], **budget_gpu22(108000, 0, qualifications=(900,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--qualif", required=True, choices=sorted(BRAS29), help="the arm the qualification notebook serves")
    args = parser.parse_args()
    print(preparer29(args.source, args.destination, args.revision, args.qualif))
