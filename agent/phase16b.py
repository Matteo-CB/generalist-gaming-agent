"""Phase 16B integration fixes for the offline visual agent."""
from __future__ import annotations

import re
from functools import partial
from time import perf_counter

import numpy as np

from agent.autopilot15 import Programme15, assainir15, pixels15
from agent.phase13b import AgentPhase13B, GAME_OVER13B
from agent.phase13c import lire_plan13c
from agent.phase14b import Menu14B, boutons14b
from agent.phase15b import agrandir15b
from agent.phase16a import AgentPhase16A, Architecte16, Pilot16, compile_pilot16, jpeg_block16, schema16a, synthese16
from agent.protocole import Action
from agent.sandbox16 import Handoff16, SandboxError16
from agent.vision16 import dhash16, gray16, image16


ACTEUR16B = (
    'Play toward the public goal. Read NOW. Return one line: {"plan":["KEY"],"see":"blue on green line"}. '
    'Write plan first, then a concrete spatial observation of at most 24 characters. Mention an actual defeat '
    'or a visible start/retry control only if shown. Prefer one smooth intent; use continue only when helpful. '
    'Combine at most two legal keys and one pointer operation, with two coordinate digits per axis. '
    'Use discrete taps for grid steps. Avoid opposing directions in one plan. Use LAST to revise failed inputs.'
)
MENU_SEE16B = re.compile(r"\b(?:play button|start button|main menu|retry|start game)\b",re.I)
ALIAS16B = ("up","down","left","right")
PREFERENCES16B = (("ArrowUp","Up","w","z"),("ArrowDown","Down","s"),
                  ("ArrowLeft","Left","a","q"),("ArrowRight","Right","d"))


def directions16b(cap):
    legal={x.casefold():x for x in cap.cles.values()}
    return tuple(next((legal[key.casefold()] for key in keys if key.casefold() in legal),None)
                 for keys in PREFERENCES16B)


def to_grid16b(x,y,width,height):
    coords=(min(99,max(0,int(value*100/max(1,side)))) for value,side in ((x,width),(y,height)))
    return ",".join(f"{value:02d}" for value in coords)


def schema16b(cap,ops):
    spec=schema16a(cap,ops)
    obj=spec["json_schema"]["schema"]
    obj["properties"]={"plan":obj["properties"]["plan"],"see":{"type":"string","maxLength":24}}
    obj["required"]=["plan","see"]
    return spec


def read16b(text,finish):
    see,plan=lire_plan13c(text,finish)
    return (see,plan) if len(see)<=24 else ("",[])


class Menu16B(Menu14B):
    def __init__(self):
        super().__init__()
        self.still_since=None
        self.still_count=0

    def measure(self,t,delta):
        if delta>=.003:
            self.still_since=None
            self.still_count=0
            return
        if self.still_since is None:
            self.still_since=t
        self.still_count+=1

    def probable(self,t):
        return self.still_since is not None and (
            t-self.still_since>=2. or t<4. and self.still_count>=3)


class Decision16B:
    def __init__(self):
        self.prior=None
        self.jump_pending=False
        self.still=0
        self.active=False

    def observe(self,jpeg):
        gray=gray16(np.asarray(image16(jpeg,96)))
        delta=0.
        if self.prior is not None and self.prior.shape==gray.shape:
            delta=float(np.mean(np.abs(gray.astype(np.int16)-self.prior)>22))
        self.prior=gray
        if delta>.22:
            self.jump_pending=True
            self.still=0
            self.active=False
        elif delta>=.003:
            self.jump_pending=False
            self.still=0
            self.active=False
        elif self.jump_pending:
            self.still+=1
            if self.still==4:
                self.active=len(boutons14b(image16(jpeg,224)))>=2
        return delta

    def should_wake(self,t,start):
        return self.active and t-start>=2.


class Architecte16B(Architecte16):
    def controller_instructions(self,instruction,cap,ops,geometry):
        instruction=instruction.replace("h500,500 on the 0..999 pointer grid","w+h50,40 on the 00..99 pointer grid")
        instruction=instruction.replace(
            "api.grid_bfs(goal_ids,wall_ids,move_keys) takes at most three goal IDs, three wall IDs and keys in "
            "[up,down,left,right] order.",
            "Call api.grid_bfs(goal_ids,wall_ids) with up to three IDs for each role; directional keys are mapped automatically.")
        instruction=instruction.replace(
            "must include an allowed prefix, e.g. 'h'+str(x)+','+str(y). A raw coordinate is invalid.",
            "must use api.to_grid(x,y), which converts visual coordinates to XX,YY. Return 'h'+api.to_grid(x,y) "
            "only if h is a legal pointer operation. A raw coordinate is invalid.")
        if ops:
            instruction+=(
                "\nPointer-enabled scene: produce at least one legal pointer action on validation frames. "
                "Combine movement and aiming in one intent where useful, e.g. 'w+h'+api.to_grid(x,y), "
                "or click if only a click makes progress. Keep the pointer operation even when dodging.")
        elif geometry and all(directions16b(cap)):
            instruction+=(
                "\nIf the frame shows a tile board, use grid_bfs. A Python policy for a tile board must call "
                "api.grid_bfs instead of returning a constant direction. Name the walls, accessible goals and avatar.")
        return instruction


class Pilot16B(Pilot16):
    def __init__(self,profile,clusters,geom,scene,warm,*,cap):
        super().__init__(profile,clusters,geom,scene,warm)
        self.moves16b=directions16b(cap)
        self.legal16b=frozenset(cap.cles.values())
        self.calibration16b=warm
        self.grid_cache16b={}

    def bind_api(self,api,rgb,avatar,evidence):
        def grid(goals,walls,keys=None):
            if keys is None or isinstance(keys,(tuple,list)) and tuple(keys)==ALIAS16B:
                keys=self.moves16b
            if (not all(type(x) in (tuple,list) for x in (goals,walls,keys)) or len(keys)!=4
                    or max(len(goals),len(walls))>3 or not all(k in self.table for k in (*goals,*walls))
                    or not all(type(k) is str and k in self.legal16b for k in keys)
                    or len(set(keys))!=4 or self.anchor_id in (*goals,*walls)):
                raise SandboxError16("Grid needs known role IDs and four distinct legal directions")
            signature=tuple(goals),tuple(walls),tuple(keys)
            profile=self.grid_cache16b.get(signature)
            if profile is None:
                if len(self.grid_cache16b)>=8:
                    self.grid_cache16b.clear()
                targets,obstacles,moves=signature
                profile=Programme15("grid_bfs",self.anchor_id,targets,(),obstacles,moves)
                profile=assainir15(profile,tuple(self.table.values()),(self.calibration16b,),self.geom)
                self.grid_cache16b[signature]=profile
            return self.grid(rgb,np.asarray(avatar),profile,evidence)
        return {**api,"grid_bfs":grid,"to_grid":lambda x,y:to_grid16b(x,y,rgb.shape[1],rgb.shape[0])}


def is_grid16b(profile):
    return profile[1].uses_grid if isinstance(profile,tuple) else profile.mode=="grid_bfs"


def compile_pilot16b(profile,plan,cap,ops,width,height):
    if isinstance(profile,tuple):
        direction=dict(zip(ALIAS16B,directions16b(cap)))
        resolved=[]
        for token in plan:
            parts=[direction.get(p.casefold(),p) for p in token.split("+")]
            if not all(parts):
                return None
            resolved.append(agrandir15b("+".join(parts)))
        plan=tuple(resolved)
        if is_grid16b(profile):
            profile=Programme15("grid_bfs",profile[0],(),(),(),directions16b(cap))
    return compile_pilot16(profile,plan,cap,ops,width,height)


def pixels16b(jpeg):
    return pixels15(jpeg,224)


def synthese16b(architect,adjusted,holdout,timeline,pairs,cap,ops,viewport,brief):
    return synthese16(architect,adjusted,holdout,timeline,pairs,cap,ops,viewport,brief,
        pilot_factory=partial(Pilot16B,cap=cap),compiler=compile_pilot16b,pixels=pixels16b,
        geometry_pixels=lambda jpeg:pixels15(jpeg,288),require_pointer=bool(ops))


class AgentPhase16B(AgentPhase16A):
    coach_interval16b=20.
    prompt_acteur13b=ACTEUR16B
    construire_schema13b=staticmethod(schema16b)
    _synthese16=staticmethod(synthese16b)

    def __init__(self,backend=None,architect=None):
        super().__init__(backend,architect or Architecte16B())

    def etat13b(self):
        super().etat13b()
        self.menu14b=Menu16B()
        self.decision16=Decision16B()
        self.pilot_start16b=None
        self.stream_task16=None
        self.next_coach16=self.coach_interval16b
        self.evo_future16b=None
        self.urgent_coached16b=0

    def _init13b(self,obs,tools):
        super()._init13b(obs,tools)
        self.schema13b=schema16b(self.cap,self.ops12)

    def _actor_payload16(self,plan,parsed=None):
        return {"plan":plan,"see":(parsed or {}).get("see","")}

    def _lire_plan_acteur13b(self,text,stop):
        return read16b(text,stop)

    def _actor_idle16b(self):
        return not self.a_venir and (self.stream_task16 is None or self.stream_task16.done())

    def _acteur_disponible13b(self):
        return self._actor_idle16b() and self.coach_venir is None

    def _large16(self):
        return self.delta16<.003 and self.menu14b.probable(self.dernier_temps or 0.)

    def _prompts13b(self,obs):
        steady,dynamic=super()._prompts13b(obs)
        recent=self.sse14[-1].get("see") if self.sse14 else None
        if recent and len(recent)<=24:
            dynamic+="\nLAST_SEEN: "+recent
        return steady,dynamic

    def _observe16(self,obs,t):
        self.delta16=self.decision16.observe(obs.image)
        self.menu14b.measure(t,self.delta16)
        still=self._large16()
        last=self.sse14[-1] if self.sse14 else None
        fresh=last is not None and last is not self.last_status16
        if fresh:
            self.last_status16=last
        see=(last.get("see") or "") if fresh else ""
        if self.delta16>=.004:
            self._state16(t,"PLAYING")
        elif still and GAME_OVER13B.search(see):
            self._state16(t,"GAME_OVER")
        elif still and MENU_SEE16B.search(see) and self.scene_state16!="GAME_OVER":
            self._state16(t,"MENU")
        self.etat_semantique=self.scene_state16
        self.in_loop16=self.loop16.update(t,dhash16(self.decision16.prior))
        if self.scene_state16!="GAME_OVER" and (not self.recent16 or self.tour%4==0):
            self.recent16.append(obs.image)

    def _recevoir_coach12(self,maintenant):
        # Tactical text may update the playbook, but visual evidence owns episode state.
        super(AgentPhase16A,self)._recevoir_coach12(maintenant)
        self.etat_semantique=self.scene_state16

    def _coach_has_coverage16b(self,reste):
        return reste>=.55 or self._large16()

    def _coach13b(self,obs,t,maintenant,reste):
        if (self.pilot16 is not None or self.coach_venir is not None or not self._actor_idle16b()
                or not obs.image or len(self.recent16)<2):
            return False
        urgent=(self.scene_state16=="GAME_OVER" and self.evo16.deaths>self.urgent_coached16b
                and t-self.dernier_coach>=8.)
        if not urgent and (t<self.next_coach16 or not self._coach_has_coverage16b(reste)):
            return False
        stable,dynamic=self._prompts13b(obs)
        frames=tuple(self.recent16)[-3:]
        task=self.coach_pool.submit(AgentPhase13B._vision_coach13b,self,frames,dynamic,stable,self.systeme_coach13b)
        self.coach_venir=(self.index_partie,maintenant,task)
        self.dernier_coach,self.next_coach16=t,t+self.coach_interval16b
        if urgent:
            self.urgent_coached16b=self.evo16.deaths
        self.statistiques["coach_demandes"]+=1
        return True

    def _evo_request16b(self,frames,playbook):
        images=[jpeg_block16(image16(frame,320)) for frame in frames]
        return self.inkling16.request(
            "Review these public frames before failure. Return one concise, testable change to the playbook in English. "
            "Prior strategy: "+playbook[:300],images,512)

    def _synth16(self,obs,t,viewport):
        if self.evo_future16b is not None:
            if not self.evo_future16b.done():
                return
            try:
                advice=self.evo_future16b.result().strip()
                if 0<len(advice)<=240:
                    self.playbook=((self.playbook or "")+" | AUTOPILOT TRIAL: "+advice)[-480:]
                    self.evo16.challenger=True
            except (OSError,ValueError,KeyError,TypeError):
                self.statistiques["evo_erreurs16b"]+=1
            self.evo_future16b=None
        if self.evo_pending16 and self.futur15 is None and self.recent16:
            self.evo_pending16=False
            self.evo_future16b=self.pool15.submit(self._evo_request16b,tuple(self.recent16),self.playbook or "")
            return
        previous=self.pilot16
        super()._synth16(obs,t,viewport)
        if self.pilot16 is not None and self.pilot16 is not previous:
            self.pilot_start16b=t

    def _architecte_occupe16(self):
        return False

    def _pilot_loop16b(self,t):
        return self.in_loop16

    def _live16(self,obs,t,viewport):
        start=perf_counter()
        if self.pilot_start16b is not None and self.decision16.should_wake(t,self.pilot_start16b):
            raise Handoff16("decision_screen")
        if self._pilot_loop16b(t):
            raise Handoff16("loop")
        pilot=self.pilot16
        if obs.program_left_s>.05 and is_grid16b(pilot.profile):
            return Action("skip",{},{"phase":"autopilot16_continuity"})
        frames=obs.frames or ()
        prior=None
        if len(frames)>=2 and .015<=t-frames[-2][0]<=.3 and frames[-2][1]:
            prior=frames[-2][0],pixels16b(frames[-2][1])
        plan,_=pilot.plan(pixels16b(obs.image),t,intermediate=prior)
        action=compile_pilot16b(pilot.profile,plan,self.cap,self.ops12,*viewport)
        ms=1000*(perf_counter()-start)
        self.latences15.append(ms)
        if ms>=8:
            raise Handoff16("budget")
        return action


Agent=AgentPhase16B
