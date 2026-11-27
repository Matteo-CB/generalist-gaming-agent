"""Phase 17B paired GPU benchmark and calibration gates."""
from __future__ import annotations

from evaluation.phase16a_gpu import campagne16
from evaluation.phase17_gpu import INSTRUMENTATION17, acteur17, gates17


def acteur17b(root, sortie):
    return acteur17(root, sortie, speculator="mtp3")


def gates17b(report):
    return gates17(report, phase="17b", coach_zero=True, global_min=.270, global_matches=2)


def campagne17b(revision, hashes, codes, pins, sortie, nature, origine):
    return campagne16(revision, hashes, codes, pins, sortie, nature, origine,
        phase="17b", moteur=acteur17b, gates=gates17b, instrumentation=INSTRUMENTATION17)
