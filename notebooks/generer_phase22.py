"""Phase 22 sources and notebooks: the Phase 22 agent as one file (the frozen Phase 21 module, then perception,
memory and the agent), served by the Phase 20 cells. One engine change: twice the context, because the coach now
reads three pictures and the ledgers of the whole game."""
from __future__ import annotations

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import MOTEUR_A20, preparer_qualification_agent20


MODULES22 = ("agent/phase21.py", "agent/perception22.py", "agent/memoire22.py", "agent/phase22.py")
# A20 with 16 384 tokens of context instead of 8 192. The key-value cache grows with it: the VRAM peak has to be
# read on the first private run before any submission (92 GiB is the limit the benchmark enforces).
MOTEUR_A22 = {**MOTEUR_A20, "nom": "A22-w4a16-fp8ple-v253-frspec-contexte16k",
              "remplacer": {**MOTEUR_A20["remplacer"], "--context-length": ["16384"]}}
# The arms that tell what each addition brings: the full agent, then one addition switched off at a time.
VARIANTES22 = {"22": {}, "22-sans-marques": {"marques": False}, "22-sans-sondage": {"sondage": False},
               "22-sans-carte": {"carte": False}, "22-secours": {"secours_code": True}}


def code22(**options):
    """The Phase 22 agent on the harness's own Action; `options` are those of AgentPhase22."""
    code = "from gga.protocol import Action\n"+"".join(aplatir15b(RACINE11/m, ("agent.",)) for m in MODULES22)
    if options:
        code += (f"\n\nclass Agent(AgentPhase22):\n    def __init__(self, client=None):\n"
                 f"        super().__init__(client, **{dict(sorted(options.items()))!r})\n")
    else:
        code += "\nAgent = AgentPhase22\n"
    compile(code, "phase22-agent.py", "exec")
    return code


def preparer_qualification22(source, destination, revision, *, racine, moteur=MOTEUR_A22,
                             slug="gga-phase22-qualification", **options):
    """The private qualification notebook of the Phase 22 agent: the Phase 20 cells (weight prefetch), the
    gateway serving code22()."""
    return preparer_qualification_agent20(source, destination, revision, code22(**options), racine=racine,
                                          moteur=moteur, slug=slug, phase="22")
