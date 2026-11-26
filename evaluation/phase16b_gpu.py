"""Paired Phase 16B benchmark with the fixed MTP=3 runtime."""
from __future__ import annotations

from agent.phase16b import Architecte16B, synthese16b
from evaluation.phase15b_gpu import acteur15b
from evaluation.phase16a_gpu import campagne16, gates16, replays16


MTP16B = (("mtp3",3,[1,2]),)


def acteur16b(root, sortie):
    return acteur15b(root,sortie,configurations=MTP16B)


def replays16b(root):
    return replays16(root,architect=Architecte16B,synthesis=synthese16b)


def gates16b(report):
    return gates16(report,phase="16b",actor_limit=235,outside=.170,asteroid=.155,offline=.55,coach_zero=True)


def campagne16b(revision,hashes,codes,pins,sortie,nature,origine):
    return campagne16(revision,hashes,codes,pins,sortie,nature,origine,
                      phase="16b",moteur=acteur16b,replay=replays16b,gates=gates16b)
