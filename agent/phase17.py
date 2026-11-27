"""Phase 17 generalist visual player and validated AutoPILOT revisions."""
from __future__ import annotations

import json
from collections import deque
from functools import partial
from math import atan2, hypot, pi
from time import perf_counter

import numpy as np

from agent.autopilot15 import Programme15, assainir15, pixels15
from agent.phase13b import GAME_OVER13B
from agent.phase14b import boutons14b
from agent.phase16a import jpeg_block16, synthese16
from agent.phase16b import (
    ACTEUR16B, ALIAS16B, MENU_SEE16B, AgentPhase16B, Architecte16B, Pilot16B,
    compile_pilot16b, is_grid16b, pixels16b, to_grid16b,
)
from agent.protocole import Action
from agent.sandbox16 import Handoff16, SandboxError16
from agent.vision16 import direction16, gray16, image16
from agent.vision17 import Flow17, HudTrend17, Template17, fast_movers17, intercept17, safe_direction17


ACTEUR17=(ACTEUR16B.replace('"blue on green line"','"avatar left, goal right"')
          +" MOVERS rows are XXYY and direction/speed/collision buckets. Directions 0 to 7 clockwise from right. "
           "Speed 0 to 9, collision bucket in 0.2 s steps or ? if unknown.")
NONE17={"mode":{"const":"vlm_only"},"reason":{"type":"string","minLength":1,"maxLength":160}}


def executed_direction17(held, receipt, action, *, frame=None, previous_frame=None, fps=5.):
    """Attribute a released tap only to an acknowledged, already applied reply."""
    held_direction=direction16(held or ())
    if (not action or receipt.get("ok") is not True or receipt.get("notice")
            or receipt.get("tool")!=action.tool):
        return held_direction
    applied=receipt.get("frame")
    if frame is not None and applied is not None and applied>frame:
        return held_direction
    if previous_frame is not None and applied is not None and applied<previous_frame:
        return held_direction
    if action.tool in {"press_key","key_down","hold_keys"}:
        keys=action.params.get("keys") or (action.params.get("key",""),)
        return held_direction or direction16(keys)
    if action.tool=="sequence":
        directions=set()
        elapsed=0
        limit=(frame-applied+1)*1000/max(1.,fps) if frame is not None and applied is not None else 200
        for step in action.params.get("steps",()):
            if elapsed>=limit:
                break
            d=direction16(step.get("keys") or ())
            if d is not None:
                directions.add(d)
            elapsed+=step.get("duration_ms",0)
        if held_direction:
            directions.add(held_direction)
        return next(iter(directions)) if len(directions)==1 else None
    return held_direction


class Architecte17(Architecte16B):
    can_abstain=True

    def controller_schema(self,schema):
        schema["oneOf"].append({"type":"object","properties":NONE17,"required":list(NONE17),
                                "additionalProperties":False})
        return schema

    def controller_instructions(self, instruction, cap, ops, geometry):
        instruction=super().controller_instructions(instruction,cap,ops,geometry)
        instruction=instruction.replace("up to three IDs for each role","up to ten IDs for each role")
        extra=(
            "Choose mode vlm_only with a short reason when semantic reasoning, strategy placement, menus, "
            "or uncertain controls cannot be handled by a bounded controller. An abstention is a good outcome. "
            "Available vision: api.fast_movers() provides x,y,area; api.predict_intercept(obj,speed=0) gives x,y; "
            "api.safe_direction(avatar,hazards,target=None) proposes a legal key or diagonal; "
            "api.find_buttons() gives XX,YY candidates; api.hud_delta() is visual change evidence. "
            "For BFS, exclude the avatar from obstacles and goals; an empty goal list explores the map. "
            "Bounded Python also supports break, continue, +=, -=, powers 0..4, float('inf'), "
            "range up to 64 values, bool and enumerate.\n")
        return extra+instruction


class Pilot17(Pilot16B):
    template_type=Template17

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.flow=Flow17()
        self.hud=HudTrend17()
        self.gray_history=deque(maxlen=3)
        self.movers=()
        self.gravity=0.
        self.last_vertical=None

    def observe_motion(self,before,gray,delay,avatar):
        self.hud.observe(gray)
        self.gray_history.append(gray)
        self.movers=None
        if avatar is not None:
            if self.state.avatar is not None and .05<=delay<=1. and self.scene.get("avatar_falls_at_rest"):
                speed=(avatar[1]-self.state.avatar[1])/delay
                if self.last_vertical is not None:
                    acceleration=(speed-self.last_vertical)/delay
                    # Estimate gravity only while the avatar keeps falling.
                    if speed>self.last_vertical>0:
                        self.gravity=.8*self.gravity+.2*min(600.,acceleration)
                self.last_vertical=speed
            else:
                self.last_vertical=None

    def bind_api(self,api,rgb,avatar,evidence):
        def grid(goals,walls,keys=None):
            if keys is None or type(keys) in (tuple,list) and tuple(keys)==ALIAS16B:
                keys=self.moves16b
            if (not all(type(x) in (tuple,list) for x in (goals,walls,keys)) or len(keys)!=4
                    or max(len(goals),len(walls))>10
                    or not all(type(k) is str and k in self.legal16b for k in keys) or len(set(keys))!=4):
                raise SandboxError16("Grid expects up to ten role IDs and four distinct legal directions")
            def known(values):
                return tuple(dict.fromkeys(k for k in values
                    if type(k) is str and k in self.table and k!=self.anchor_id))
            signature=known(goals),known(walls),tuple(keys)
            profile=self.grid_cache16b.get(signature)
            if profile is None:
                if len(self.grid_cache16b)>=8:
                    self.grid_cache16b.clear()
                targets,obstacles,moves=signature
                profile=Programme15("grid_bfs",self.anchor_id,targets,(),obstacles,moves)
                profile=assainir15(profile,tuple(self.table.values()),(self.calibration16b,),self.geom)
                self.grid_cache16b[signature]=profile
            return self.grid(rgb,np.asarray(avatar),profile,evidence)

        def movers():
            if self.movers is None:
                self.movers=fast_movers17(*self.gray_history) if len(self.gray_history)==3 else ()
            return self.movers

        h,w=rgb.shape[:2]
        return {**api,"grid_bfs":grid,"find_template":lambda *_args:tuple(avatar),
                "to_grid":lambda x,y:to_grid16b(x,y,w,h),"fast_movers":movers,
                "hud_delta":lambda:self.hud.delta,
                "predict_intercept":lambda obj,speed=0:intercept17(obj,avatar,(h,w),speed,self.gravity),
                "safe_direction":lambda point,hazards,target=None:safe_direction17(point,hazards,target,self.moves16b),
                "find_buttons":lambda:tuple(to_grid16b(x,y,1000,1000) for x,y in buttons17(rgb))}


def buttons17(source):
    from PIL import Image
    return boutons14b(Image.fromarray(source)) if isinstance(source,np.ndarray) else boutons14b(source)


def synthese17(architect,adjusted,holdout,timeline,pairs,cap,ops,viewport,brief):
    return synthese16(architect,adjusted,holdout,timeline,pairs,cap,ops,viewport,brief,
        pilot_factory=partial(Pilot17,cap=cap),compiler=compile_pilot16b,pixels=pixels16b,
        geometry_pixels=lambda jpeg:pixels15(jpeg,288),require_pointer=bool(ops))


def telemetry17(current, previous, flow, avatar, dt):
    objects=flow.objects(previous,current,dt,avatar)
    if not objects:
        return "MOVERS: -"
    h,w=current.shape
    def compact(obj):
        x,y,vx,vy,_,ttc,*_=obj
        pos=to_grid16b(x,y,w,h).replace(",","")
        direction=round(4*atan2(vy/h,vx/w)/pi)%8
        speed=min(9,round(hypot(vx/w,vy/h)*10))
        collision=str(min(9,round(max(0.,ttc)*5))) if 0<=ttc<99. else "?"
        return f"{pos} {direction}{speed}{collision}"
    return "MOVERS: "+" ".join(compact(obj) for obj in objects[:3])


class Revision17:
    """Retain the best observed Python controller for a single game's lives."""
    def __init__(self):
        self.champion=None
        self.fitness=None
        self.challenger=None
        self.pending=None
        self.events=[]

    def record(self, pilot, fitness):
        if pilot is None or not isinstance(pilot.profile,tuple):
            return None
        if self.challenger is pilot and self.fitness and fitness[0]<.65*self.fitness[0]:
            self.events.append({"rollback":True,"fitness":fitness,"champion":self.fitness})
            self.challenger=None
            return self.champion
        if self.fitness is None or fitness>self.fitness:
            self.champion,self.fitness=pilot,fitness
            self.events.append({"champion":fitness})
        self.challenger=None
        return None


class AgentPhase17(AgentPhase16B):
    use_menu_buttons17=True
    architect_type17=Architecte17
    prompt_acteur13b=ACTEUR17
    _synthese16=staticmethod(synthese17)

    def __init__(self,backend=None,architect=None):
        super().__init__(backend,architect or self.architect_type17())

    def etat13b(self):
        super().etat13b()
        self.fixed_actor17=None
        self.last_cache_sample17=None
        self.previous_frame17=None
        self.menu_buttons17=()
        self.checked_buttons17=-30.
        self.hud17=HudTrend17()
        self.hud_started17=0.
        self.flow_actor17=None
        self.revision17=Revision17()
        self.replay17=None
        self.life_pilot17=None
        self.mutation17=None
        self.rollback17=None
        self.stage17=None

    def _capture_direction16(self,obs):
        previous,self.previous_frame17=self.previous_frame17,obs.frame
        return executed_direction17((obs.held or {}).get("keys"),obs.last_action or {},
            self.derniere_action10,frame=obs.frame,previous_frame=previous,fps=obs.info.get("fps") or 5.)

    def _large16(self):
        t=self.dernier_temps or 0.
        if not super()._large16():
            return False
        see=(self.sse14[-1].get("see") or "") if self.sse14 else ""
        return bool(t<4. or MENU_SEE16B.search(see) or GAME_OVER13B.search(see) or self.menu_buttons17)

    def _observe16(self,obs,t):
        if self.delta16>=.003:
            self.menu_buttons17=()
        elif (self.use_menu_buttons17 and self.menu14b.probable(t) and t-self.checked_buttons17>=1.
                and self.menu14b.still_count>=4):
            self.menu_buttons17=buttons17(image16(obs.image,224))
            self.checked_buttons17=t
        prev_life=self.evo16.started
        super()._observe16(obs,t)
        self.hud17.observe(self.decision16.prior)
        if prev_life is None and self.evo16.started is not None:
            self.hud_started17=self.hud17.changed
        last=self.sse14[-1] if self.sse14 else None
        if last is not None and last is not self.last_cache_sample17:
            self.last_cache_sample17=last
            if last.get("early"):
                self.statistiques["acteur_tokens_cache"]+=last["tokens_cache"]
                self.statistiques["acteur_tokens_prompt"]+=last["tokens_prompt"]
        # Clear menu evidence as soon as the latest frame moves.
        if self.delta16>=.003:
            self.menu_buttons17=()

    def _state16(self,t,phase):
        before=self.evo16.started
        deaths=self.evo16.deaths
        super()._state16(t,phase)
        if self.evo16.deaths==deaths:
            return
        fitness=(round(t-before,2),round(self.hud17.changed-self.hud_started17,3))
        self.rollback17=self.revision17.record(self.life_pilot17,fitness)
        if (self.rollback17 is None and self.life_pilot17 is not None
                and isinstance(self.life_pilot17.profile,tuple) and self.replay17):
            self.revision17.pending=(self.life_pilot17,fitness,tuple(self.recent16))
        elif self.rollback17 is not None:
            self.evo_pending16=False
        self.life_pilot17=None

    def _train_pilot16(self,replay,cap,ops,viewport,brief):
        sample=(*replay.preparer(),cap,ops,viewport,brief)
        pilot,trials,ms=synthese17(self.inkling16,*sample)
        # The owning episode consumes this result in _synth16 before arming any mutation.
        return pilot,trials,ms,sample

    def _mutation_result17(self, pilot, fitness, frames, sample):
        original=pilot.profile[1].source
        context=(f"Observed GAME_OVER. Fitness (survival seconds, HUD changes): {fitness}. "
                 "Use the last public frames to infer one likely cause of failure. Repair the earlier "
                 "bounded Python code while preserving useful behavior, or choose vlm_only.\nSOURCE:\n"+original)
        class Mutator17:
            can_abstain=True
            def prepare(inner,*args):
                expert=self.inkling16
                original_request=expert.request
                # Use a separate architect so the ordinary generation pipeline and endpoint stay intact.
                class RevisionArchitect17(self.architect_type17):
                    def request(inner_expert,text,images,limit,schema=None):
                        tail=[jpeg_block16(image16(frame,224),75) for frame in frames[-4:]]
                        return original_request(text+"\n"+context,[*images,*tail],limit,schema)
                return RevisionArchitect17().prepare(*args)
        return synthese17(Mutator17(),*sample)

    def _synth16(self,obs,t,viewport):
        playing=self.scene_state16=="PLAYING"
        if self.mutation17 is not None and self.mutation17.done():
            try:
                candidate,trials,_=self.mutation17.result()
                self.revision17.events.append({"mutation":trials})
                if candidate is not None and isinstance(candidate.profile,tuple):
                    self.stage17=candidate
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.revision17.events.append({"mutation_error":type(exc).__name__})
            self.mutation17=None
        if self.futur15 is None and self.mutation17 is None and self.revision17.pending:
            pilot,fitness,frames=self.revision17.pending
            self.revision17.pending=None
            self.mutation17=self.pool15.submit(self._mutation_result17,pilot,fitness,frames,self.replay17)
            self.evo_pending16=False
        if playing and self.pilot16 is None and self.delta16<=.25:
            if self.rollback17 is not None:
                pilot=self.rollback17
                self.pilot16=Pilot17(pilot.profile,tuple(pilot.table.values()),pilot.geom,pilot.scene,
                                     pilot.calibration16b,cap=self.cap)
                self.rollback17,self.stage17=None,None
            elif self.stage17 is not None and self.life_pilot17 is None:
                self.pilot16,self.stage17=self.stage17,None
                self.revision17.challenger=self.pilot16
            if self.pilot16 is not None:
                self.pilot_start16b=t
                self.life_pilot17=self.pilot16
                self.macro_prete=None
        if self.mutation17 is not None:
            return
        if self.futur15 is not None:
            if not self.futur15.done():
                return
            try:
                pilot,trials,ms,sample=self.futur15.result()
                if (pilot is not None and playing and self.delta16<=.25
                        and self.synth_scene16==self.scene_id16 and self.pilot16 is None):
                    self.replay17=sample
                    self.pilot16=self.life_pilot17=pilot
                    self.pilot_start16b=t
                    self.statistiques["architecte_valide15"]+=1
                    self.macro_prete=None
                self.resultats15=trials
                self.statistiques["architecte_ms15"]=ms
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.resultats15=[{"valide":False,"diagnostic":type(exc).__name__}]
            self.futur15=None
            return
        super()._synth16(obs,t,viewport)

    def _prompts13b(self,obs):
        stable,dynamic=super()._prompts13b(obs)
        if self.fixed_actor17 is None:
            self.fixed_actor17=stable
        elif stable!=self.fixed_actor17:
            dynamic=stable+"\n"+dynamic
        dynamic+=f"\nLAST_DELTA: {100*self.delta16:.1f}%"
        self.flow_actor17=tuple((obs.frames or ())[-2:]) or None
        return self.fixed_actor17,dynamic

    def _soumettre_acteur13b(self,*args):
        # Attach telemetry from the same captured observation, computed in the actor worker.
        jpeg,pointer,view,mouse,dyn,stable,system,schema=args
        frames=self.flow_actor17
        if frames:
            self.flow_actor17=None
        pilot=self.life_pilot17
        location=pilot.state.avatar if pilot is not None else None
        anchor=None if location is None else (
            float(location[0])/pilot.calibration16b.shape[1],float(location[1])/pilot.calibration16b.shape[0])
        return super()._soumettre_acteur13b(jpeg,pointer,view,mouse,(dyn,frames,anchor),stable,system,schema)

    def _stream16(self,signal,jpeg,pointer,viewport,mouse,dyn,stable,systeme,schema,*,large,measurements):
        dynamic,frames,anchor=dyn
        if frames and len(frames)==2 and frames[0][1] and frames[1][1]:
            old,now=(gray16(np.asarray(image16(item[1],160))) for item in frames)
            avatar=(anchor[0]*now.shape[1],anchor[1]*now.shape[0]) if anchor is not None else None
            dynamic+="\n"+telemetry17(now,old,Flow17(),avatar,frames[1][0]-frames[0][0])
        return super()._stream16(signal,jpeg,pointer,viewport,mouse,dynamic,stable,systeme,schema,
                                 large=large,measurements=measurements)

    def _actor_messages16(self,image,dyn,stable,systeme):
        return [{"role":"system","content":systeme+"\n"+stable},
                {"role":"user","content":[{"type":"text","text":dyn},jpeg_block16(image,75)]}]

    def _live16(self,obs,t,viewport):
        if self.scene_state16=="GAME_OVER":
            raise Handoff16("game_over")
        return super()._live16(obs,t,viewport)


Agent=AgentPhase17

