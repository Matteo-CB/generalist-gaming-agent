"""Measurement mode "hidden games only" (Phase 30, step 0).

The public score is the mean over 16 games: the four published sample games and twelve hidden ones. The harness
gives game_id, title and genre for the four samples alone, so an agent can leave them idle: an idle game scores
0, and the public score then reads 12/16 of the mean over the hidden games, without the noise the samples add
from one rating to the next (the same agent read 0.188, 0.142 and 0.178). Every other game goes to the agent
untouched: same observations, same requests, same inputs.

This is an instrument for ratings, not a way to play: no game is played differently because of what it is, and
nothing here is meant for a final submission (the private board holds no sample game).
"""
from agent.protocole import Action

# identifier -> first words of the brief (games.json of the public data), for an observation without game_id
EXEMPLES30 = {"asteroid_capitalist": "Fly home through a lawless solar system",
              "blarglike": "Traverse a turn-based dungeon, gathering nutrients",
              "cavebots": "Dig out from your Core's tunnel",
              "off_line": "Stay on the green line to preserve health"}


def exemple30(obs):
    """Whether this observation comes from one of the four published sample games."""
    info = getattr(obs, "info", None) or {}
    if str(info.get("game_id") or "") in EXEMPLES30:
        return True
    consigne = str(info.get("description") or "")
    return any(consigne.startswith(debut) for debut in EXEMPLES30.values())


def caches_seuls30(classe):
    """The same agent, idle on the four sample games: they never reach it, so the first observation of the next
    hidden game arrives with its clock near zero, as after any other game."""
    class AgentCaches30(classe):
        def step(self, obs, tools):
            if exemple30(obs):
                self.repos30 = getattr(self, "repos30", 0)+1
                return Action("skip", {}, {"mesure30": "exemple"})
            return super().step(obs, tools)
    return AgentCaches30
