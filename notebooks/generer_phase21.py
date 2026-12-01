"""Phase 21 sources: the Phase 21 agent as one file, for the bench and qualification notebooks of Phase 20
(preparer_banc20 and preparer_qualification_agent20 take any arm source)."""
from __future__ import annotations

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import preparer_qualification_agent20


def code21():
    """The Phase 21 agent: its one module on the harness's own Action."""
    code = "from gga.protocol import Action\n"+aplatir15b(RACINE11/"agent/phase21.py", ("agent.",))
    code += "\nAgent = AgentPhase21\n"
    compile(code, "phase21-agent.py", "exec")
    return code


def preparer_qualification21(source, destination, revision, *, racine, slug="gga-phase21-qualification"):
    """The private qualification notebook of the Phase 21 agent: the Phase 20 cells (engine A20, weight prefetch),
    the gateway serving code21()."""
    return preparer_qualification_agent20(source, destination, revision, code21(), racine=racine, slug=slug,
                                          phase="21")
