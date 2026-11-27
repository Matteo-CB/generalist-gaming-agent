"""Phase 17B hotfix for bounded controllers and visual decision cadence."""
from __future__ import annotations

from collections import deque
from statistics import median

from agent.phase17 import AgentPhase17, Architecte17, GAME_OVER13B, MENU_SEE16B
from agent.vision16 import Loop16, view16


class Architecte17B(Architecte17):
    def controller_instructions(self, instruction, cap, ops, geometry):
        prompt = super().controller_instructions(instruction, cap, ops, geometry)
        return prompt.replace(
            "Choose mode vlm_only with a short reason when semantic reasoning, strategy placement, menus, "
            "or uncertain controls cannot be handled by a bounded controller. An abstention is a good outcome.",
            "Reserve vlm_only for title screens, menus, 3D scenes, or complex strategic placement "
            "without a clearly identifiable mobile avatar. Select a bounded Python controller whenever "
            "a mobile avatar or navigable grid is identifiable.",
        )


class AgentPhase17B(AgentPhase17):
    architect_type17 = Architecte17B
    use_menu_buttons17 = False
    coach_interval16b = 25.

    def etat13b(self):
        super().etat13b()
        self.motion17b = deque(maxlen=10)
        self.observed_at17b = 0.

    def _observe16(self, obs, t):
        self.observed_at17b = t
        super()._observe16(obs, t)
        self.motion17b.append(self.delta16)

    def _large16(self):
        t = self.observed_at17b
        menu = self.menu14b
        if self.delta16 >= .003 or not menu.probable(t):
            return False
        if t < 4.:
            return True
        see = (self.sse14[-1].get("see") or "") if self.sse14 else ""
        return t-menu.still_since >= 2. and bool(MENU_SEE16B.search(see) or GAME_OVER13B.search(see))

    def _actor_scale16(self):
        if self._large16():
            return 896
        if self.ops12 and self.motion17b and median(self.motion17b) < .015:
            return 640
        return 448

    def _actor_image16(self, jpeg, pointer, viewport, mouse, large):
        return view16(jpeg, mouse, pointer, viewport, side=large)

    def _coach_has_coverage16b(self, reste):
        return reste >= .55

    def _synth16(self, obs, t, viewport):
        previous = self.pilot16
        super()._synth16(obs, t, viewport)
        if self.pilot16 is not None and self.pilot16 is not previous:
            self.loop16 = Loop16()
            self.in_loop16 = False

    def _pilot_loop16b(self, t):
        start = self.pilot_start16b
        return self.in_loop16 and start is not None and t-start >= 4.


Agent = AgentPhase17B
