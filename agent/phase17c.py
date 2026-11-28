"""Phase 17C: verified corrections to the Phase 17B actor, coach and bounded controllers."""
from __future__ import annotations

import json
import re
from collections import deque
from concurrent.futures import CancelledError
from functools import partial
from threading import Event
from time import perf_counter

import numpy as np
from PIL import ImageChops, ImageStat
from gga.protocol import validate

from agent.autopilot15 import DIRECTIONS15, Programme15, causaliser15, clusters15, pixels15
from agent.phase10 import miniature_diff10
from agent.phase12 import touches_vue12
from agent.phase13b import AgentPhase13B, GAME_OVER13B, HORIZON13B, intention13b
from agent.phase13c import lire_plan13c
from agent.phase14b import AgentPhase14B, REPRISE14B, boutons14b, scene_riche14b, tracer14b
from agent.phase15b import AgentPhase15B, Capture15B, agrandir15b, syntaxe15b
from agent.phase16a import AgentPhase16A, SCROLL16, compile_pilot16, jpeg_block16, synthese16, wheel16
from agent.phase16b import (
    ACTEUR16B, ALIAS16B, MENU_SEE16B, Decision16B, Menu16B, directions16b, is_grid16b, pixels16b, schema16b,
)
from agent.phase17 import Pilot17, buttons17
from agent.phase17b import AgentPhase17B, Architecte17B
from agent.protocole import Action
from agent.sandbox16 import Handoff16, SandboxError16
from agent.sandbox17c import Sandbox17C
from agent.vision16 import Loop16, dhash16, gray16, image16
from agent.vision17c import Template17C, cover17c, decode17c, intercept17c, view17c


SEE17C = 42
HOLD17C = 240
VALIDATION17C = 25.
EJECT17C = 30.
EVO17C = {"type":"object","properties":{"advice":{"type":"string","minLength":1,"maxLength":240}},
          "required":["advice"],"additionalProperties":False}
ERRORS17C = (OSError,ValueError,KeyError,TypeError,CancelledError)
ACTEUR17C = (ACTEUR16B.replace('"blue on green line"','"avatar left, goal right"')
             .replace("at most 24 characters",f"at most {SEE17C} characters")
             + ' On a title or menu screen write "main menu" in see. On a defeat or retry screen write "game over".')
CONTRACT17C = (
    ("api.moving_objects() returns x,y,vx,vy,area,ttc,future_x,future_y rows; ",
     "api.moving_objects() returns tuples (x,y,vx,vy,area,ttc,fx,fy); read a row o by index o[0]..o[7], "
     "never o['x'] or o.get; "),
    ("api.fast_movers() provides x,y,area; api.predict_intercept(obj,speed=0) gives x,y; ",
     "api.fast_movers() returns (x,y,area) tuples; api.predict_intercept(o,speed=0) takes one row o of "
     "api.moving_objects() and returns (x,y); "),
    ("api.find_buttons() gives XX,YY candidates; ",
     "api.find_buttons() returns (x,y) pixel points like api.color_blobs; "),
    ("A raw coordinate is invalid.",
     "A raw coordinate is invalid. api.to_grid(x,y) returns one STRING 'XX,YY': concatenate it, never unpack it."),
    ("No import, while or recursion.",
     "One-level list comprehensions, try/except, // and slices are supported. No import, while, recursion or "
     "lambda, and no min/max(..., key=...): use a plain for-loop to find a minimum. At most 16 API calls per step. "
     "The avatar position is api.find_template(): never search the avatar in api.moving_objects(). "
     "api.grid_bfs(goal_ids,wall_ids) takes lists of cluster ID strings such as 'C3', never points or rows."),
)


def schema17c(cap, ops):
    spec=schema16b(cap,ops)
    spec["json_schema"]["schema"]["properties"]["see"]["maxLength"]=SEE17C
    return spec


def example17c(ops, board=False):
    """One exact, minimal usage example in the idiom of the scene, naming only operations legal in this game."""
    op=next((code for code in ("h","c","m") if code in ops),None)
    if board and op is None:
        return ("\nExact usage example, with the cluster IDs of your goals and walls:\ndef step(frame, api, mem):\n"
                "    key = api.grid_bfs(['GOAL_ID'], ['WALL_ID'])\n    return key if key else 'continue'\n")
    if op is None:
        return ("\nExact usage example:\ndef step(frame, api, mem):\n    for o in api.moving_objects():\n"
                "        if o[5] < 1.0:\n            return api.safe_direction(api.find_template(), [o])\n"
                "    return 'continue'\n")
    return ("\nExact usage example:\ndef step(frame, api, mem):\n    best = None\n    for o in api.moving_objects():\n"
            "        if best is None or o[5] < best[5]:\n            best = o\n    if best is None:\n"
            f"        return 'continue'\n    return '{op}' + api.to_grid(best[6], best[7])\n")


class Architecte17C(Architecte17B):
    controller_tokens=896
    # Twelve lines fit in 1200 characters: reasoning plus source then stay under the token limit.
    source_limit=1200

    def controller_instructions(self, instruction, cap, ops, geometry):
        prompt=super().controller_instructions(instruction,cap,ops,geometry)
        for old,new in CONTRACT17C:
            prompt=prompt.replace(old,new)
        return prompt+example17c(ops,bool(geometry and all(directions16b(cap))))


class Cancelled17C(OSError):
    """A background job belongs to an earlier game or scene."""


class Lease17C:
    """Architect access for one tagged job. A cancelled job performs no further request."""
    def __init__(self, architect, cancel):
        self.architect,self.cancel=architect,cancel
        self.can_abstain=getattr(architect,"can_abstain",False)

    def prepare(self, *args):
        propose=self.architect.prepare(*args)

        def guarded(feedback, previous):
            if self.cancel.is_set():
                raise Cancelled17C("stale job")
            return propose(feedback,previous)
        return guarded

    def request(self, *args, **options):
        if self.cancel.is_set():
            raise Cancelled17C("stale job")
        return self.architect.request(*args,**options)


class NoVeto17C:
    """Click feedback stays textual in LAST. No region is blocked."""
    def __init__(self):
        self.points=deque()

    def bloquer(self, point, t):
        pass

    def refuse(self, point, t):
        return False


class Menu17C(Menu16B):
    """One stillness measure, the 96 px frame delta, feeds both menu detectors."""
    def __init__(self):
        super().__init__()
        self.veto=NoVeto17C()
        self.delta=0.

    def measure(self, t, delta):
        super().measure(t,delta)
        self.delta=delta

    def observer(self, vue, delta, t):
        super().observer(vue,self.delta,t)


class Decision17C(Decision16B):
    def observe(self, jpeg, frame=None):
        gray=gray16(np.asarray(frame if frame is not None else image16(jpeg,96)))
        delta=0.
        if self.prior is not None and self.prior.shape==gray.shape:
            delta=float(np.mean(np.abs(gray.astype(np.int16)-self.prior)>22))
        self.prior=gray
        if delta>.22:
            self.jump_pending,self.still,self.active=True,0,False
        elif delta>=.003:
            self.jump_pending,self.still,self.active=False,0,False
        elif self.jump_pending:
            self.still+=1
            if self.still==4:
                self.active=len(boutons14b(image16(jpeg,224)))>=2
        return delta


class Capture17C(Capture15B):
    def preparer(self, lag=0):
        """Pairs attribute each frame-to-frame motion to the command acknowledged `lag` frames earlier."""
        count=len(self.observations)
        if count<10:
            return None
        obs=tuple(self.observations)
        indices=tuple(np.linspace(0,count-1,10,dtype=int))
        fit=(indices[2],indices[4],indices[6])
        reserve=tuple(i for i in indices if i not in fit)
        held=set(reserve)
        pairs=[(i-1,obs[i-lag][2],i) for i in range(max(1,lag),count)
               if i not in held and i-1 not in held
               and all(.15<=obs[k][0]-obs[k-1][0]<=.55 for k in range(i-lag+1 if lag else i,i+1))]
        return (tuple(obs[i][1] for i in fit),tuple(obs[i][1] for i in reserve),
                tuple(x[1] for x in obs),tuple(pairs))


def causal_peak17c(fit, timeline, pairs, cache):
    considered=pairs[-30:]
    if not any(d is not None for _,d,_ in considered):
        return 0.
    indices=tuple(dict.fromkeys(i for a,_,b in considered for i in (a,b)))
    for i in indices:
        if i not in cache:
            cache[i]=pixels16b(timeline[i])
    order={i:n for n,i in enumerate(indices)}
    transitions=[(order[a],d,order[b]) for a,d,b in considered]
    clusters=causaliser15(clusters15(fit),tuple(cache[i] for i in indices),transitions)
    return max((c.causal_motion for c in clusters if not c.in_hud),default=0.)


def lag17c(replay):
    """Smallest acknowledgement lag, in frames, at which a body follows the commands."""
    chosen,peak,cache,fit=0,-1.,{},None
    for lag in (0,1,2):
        prepared=replay.preparer(lag)
        if prepared is None:
            break
        adjusted,_,timeline,pairs=prepared
        if fit is None:
            fit=tuple(pixels16b(j) for j in adjusted)
        score=causal_peak17c(fit,timeline,pairs,cache)
        if score>peak+1e-9:
            chosen,peak=lag,score
        if score>=.24:
            break
    return chosen


def compile_pilot17c(profile, plan, cap, ops, width, height):
    if not plan or plan==("continue",):
        return None
    if isinstance(profile,tuple):
        grammar=re.compile(syntaxe15b(cap,ops))
        direction=dict(zip(ALIAS16B,directions16b(cap)))
        resolved=[]
        for token in plan:
            parts=[direction.get(p.casefold(),p) for p in token.split("+")]
            if not all(parts):
                return None
            token="+".join(parts)
            # Controller pointers use the two-digit grid only. Any other coordinate form is refused.
            if token!="wait" and not grammar.fullmatch(token):
                return None
            resolved.append(agrandir15b(token))
        plan=tuple(resolved)
        if is_grid16b(profile):
            profile=Programme15("grid_bfs",profile[0],(),(),(),directions16b(cap))
    action=compile_pilot16(profile,plan,cap,ops,width,height)
    if action is not None and action.tool=="sequence" and len(action.params["steps"])==1:
        # A continuous hold covers one 200 ms decision plus a short margin.
        params={"steps":[dict(action.params["steps"][0],duration_ms=HOLD17C)]}
        validate(action.tool,params,width,height)
        action=Action(action.tool,params,action.meta)
    return action


class Pilot17C(Pilot17):
    template_type=Template17C
    budget_live_ms=25.
    budget_dry_ms=35.
    confirm_ticks=2

    def __init__(self, profile, clusters, geom, scene, warm, *, cap):
        super().__init__(profile,clusters,geom,scene,warm,cap=cap)
        self.dry=False
        self.defer=False
        self.acked=False
        self.edge_age=0
        self.edge_view=None
        self.cover_ref=(cover17c(warm,self.table[self.anchor_id],self.template.point)
                        if self.template is not None else 0.)

    def locate(self, rgb, gray):
        if self.scene["camera_centered"]:
            return ((rgb.shape[1]-1)/2,(rgb.shape[0]-1)/2)
        cluster=self.table[self.anchor_id]
        need=.5*self.cover_ref
        # A gray match on scenery that lacks the avatar colour never moves the search window.
        if self.template is not None and (
                point:=self.template.find(gray,lambda p:cover17c(rgb,cluster,p)>=need)) is not None:
            return point
        candidates=self.blobs(rgb,self.anchor_id)
        if not candidates:
            return None
        if self.state.avatar is not None:
            point=min(candidates,key=lambda x:float(np.linalg.norm(x-self.state.avatar)))
        else:
            point=candidates[0]
        self.template=self.template_type(gray,point)
        self.cover_ref=cover17c(rgb,cluster,point)
        return point

    def plan(self, rgb, t, *, intermediate=None, dry=False):
        self.dry,self.defer=dry,False
        return super().plan(rgb,t,intermediate=intermediate,dry=dry)

    def loop_fault(self, t):
        # A repeated thumbnail hash is a loop only while the tracked body makes no progress.
        return bool(self.fixed and self.progress is not None and t-self.progress>=10.)

    def coerce(self, value):
        if self.defer:
            return ("continue",)
        if value is None or type(value) in (tuple,list) and not value:
            return ()
        plan=(value,) if type(value) is str else tuple(value) if type(value) in (tuple,list) else None
        if plan is None or len(plan)>4 or not all(type(x) is str for x in plan):
            raise SandboxError16("Expected one to four action intents")
        return plan

    def grid(self, rgb, avatar, profile, evidence):
        state=self.state
        if self.dry or self.geom is None or avatar is None:
            return super().grid(rgb,avatar,profile,evidence)
        pending=state.attente
        view=self.playfield(rgb)
        changed=False
        if pending is not None:
            self.edge_age+=1
            before=self.edge_view
            changed=bool(before is not None and before.shape==view.shape
                         and np.mean(np.abs(view.astype(np.int16)-before)>18)>=.002)
            # A tap that changed the scene was not blocked, whatever the screen tile of the body.
            state.avance_confirmee=not changed and self.acked and self.edge_age>=self.confirm_ticks
        plan=super().grid(rgb,avatar,profile,evidence)
        origin=state.depart
        if pending is not None and state.attente is not None:
            if changed and origin==pending[0]:
                # The view scrolled under a centred body: walls stored in screen tiles are stale.
                state.attente=None
                if state.murs_observes:
                    state.murs_observes.clear()
                    plan=super().grid(rgb,avatar,profile,evidence)
            elif origin!=pending[0] or self.edge_age>self.confirm_ticks:
                state.attente=None
            else:
                # Same tile one frame after the tap: wait for the next frame before learning a wall.
                self.defer=True
                evidence["attente"]=True
                return ()
        if plan and origin is not None and plan[0] in profile.move_keys:
            dx,dy=DIRECTIONS15[profile.move_keys.index(plan[0])]
            state.attente=(origin,(origin[0]+dx,origin[1]+dy))
            state.avance_confirmee=False
            self.edge_age,self.acked=0,False
            self.edge_view=view
        return plan

    @staticmethod
    def playfield(rgb):
        """Gray play area without the top and bottom HUD bands, to tell a blocked tap from a step."""
        gray=gray16(rgb)
        band=max(1,round(.08*gray.shape[0]))
        return gray[band:-band]

    def reset_map(self):
        state=self.state
        state.visites.clear()
        state.murs_observes.clear()
        state.attente,state.avance_confirmee=None,False
        self.edge_age,self.acked=0,False
        self.edge_view=None

    def bind_api(self, api, rgb, avatar, evidence):
        api=super().bind_api(api,rgb,avatar,evidence)
        h,w=rgb.shape[:2]
        search=api["grid_bfs"]

        def grid(goals, walls, keys=None):
            # Points or object rows silently became an aimless exploration. Say so instead.
            for group in (goals,walls):
                if type(group) not in (tuple,list) or any(type(k) is not str for k in group):
                    raise SandboxError16("grid_bfs takes cluster ID strings such as 'C3' for goals and walls, "
                                         "not points or rows")
            return search(goals,walls,keys)

        return {**api,"grid_bfs":grid,
                "predict_intercept":lambda obj,speed=0:intercept17c(obj,avatar,(h,w),speed,self.gravity),
                "find_buttons":lambda:tuple((x*w/1000,y*h/1000) for x,y in buttons17(rgb))}


def synthese17c(architect, adjusted, holdout, timeline, pairs, cap, ops, viewport, brief):
    return synthese16(architect,adjusted,holdout,timeline,pairs,cap,ops,viewport,brief,
        pilot_factory=partial(Pilot17C,cap=cap),compiler=compile_pilot17c,pixels=pixels16b,
        geometry_pixels=lambda jpeg:pixels15(jpeg,288),require_pointer=bool(ops),
        max_ms=VALIDATION17C,sandbox=Sandbox17C)


class AgentPhase17C(AgentPhase17B):
    architect_type17=Architecte17C
    coach_interval16b=13.
    actor_max_tokens16=96
    prompt_acteur13b=ACTEUR17C
    construire_schema13b=staticmethod(schema17c)
    _synthese16=staticmethod(synthese17c)
    clock17c=staticmethod(perf_counter)

    # ---- episode state -------------------------------------------------------------------------------

    def etat13b(self):
        self._cancel_jobs17c()
        super().etat13b()
        self.menu14b=Menu17C()
        self.decision16=Decision17C()
        self.collecte15b=Capture17C()
        self.jobs17c=[]
        self.essais17c=[]
        self.frame17c=None
        self.seen13b17c=None
        self.brief17c=("","")
        self.over_hint17c=None
        self.over_streak17c=0
        self.menu_hint17c=None
        self.state_since17c=0.
        self.revived17c=False
        self.scene_seen17c=0
        self.scene_changed_at17c=0.
        self.scene_synth17c=0
        self.scene_failures17c=0
        self.scene_closed17c=False
        self.abstentions17c=0
        self.stage_fresh17c=False
        self.life_macros17c=0
        self.budget_strikes17c=0
        self.idle_ticks17c=0
        self.stuck_coached17c=False
        self.freeze_base17c=0
        self.playing_verdict17c=-1.
        self.lag_frames17c=0

    def _init13b(self, obs, tools):
        super()._init13b(obs,tools)
        self.schema13b=schema17c(self.cap,self.ops12)
        controls,description=str(obs.info.get("controls","")),str(obs.info.get("description",""))
        self.brief17c=(controls,description)
        self.touches_vue12=touches_vue12(controls,self.cap.cles.values())

    def fermer11(self):
        self._cancel_jobs17c()
        super().fermer11()

    # ---- actor request -------------------------------------------------------------------------------

    def _lire_plan_acteur13b(self, text, stop):
        return lire_plan13c(text,stop)

    def _prompts13b(self, obs):
        # One VERIFIED_CONTROLS block and one Playbook, both current, in a single message.
        stable,dynamic=AgentPhase15B._prompts13b(self,obs)
        if self.in_loop16 and self.effet13b.repetitions>=2:
            dynamic+="\nLOOP_DETECTED: choose a different route, timing or interaction."
        if self.decision16.active:
            dynamic+="\nDECISION_SCREEN: inspect UI and choose a useful option if one is shown."
        recent=self.sse14[-1].get("see") if self.sse14 else None
        if recent:
            dynamic+="\nLAST_SEEN: "+recent[:SEE17C]
        return stable,dynamic+f"\nLAST_DELTA: {100*self.delta16:.1f}%"

    def _soumettre_acteur13b(self, *args):
        return AgentPhase16A._soumettre_acteur13b(self,*args)

    def _stream16(self, signal, jpeg, pointer, viewport, mouse, dyn, stable, systeme, schema, *, large, measurements):
        return AgentPhase16A._stream16(self,signal,jpeg,pointer,viewport,mouse,dyn,stable,systeme,schema,
                                       large=large,measurements=measurements)

    def _actor_messages16(self, image, dyn, stable, systeme):
        text=stable+"\n"+dyn
        if text.count("Playbook:")!=1 or text.count("VERIFIED_CONTROLS:")!=1:
            self.statistiques["prompt_double17c"]+=1
        return AgentPhase16A._actor_messages16(self,image,dyn,stable,systeme)

    def _large16(self):
        # 896 px only on a confirmed static start, menu or end screen.
        t=self.observed_at17b
        if self.delta16>=.003 or not self.menu14b.probable(t):
            return False
        return t<4. or self.scene_state16 in ("MENU","GAME_OVER")

    def _actor_scale16(self):
        # One resolution per stable regime: no switching while a scene plays.
        side=896 if self._large16() else 640 if self.ops12 else 576
        return side,tuple(self.frames14b)

    def _actor_image16(self, jpeg, pointer, viewport, mouse, large):
        side,frames=large
        image=view17c(jpeg,mouse,pointer,viewport,side)
        if len(frames)==3 and side<896 and (mouse or scene_riche14b(image)):
            tracer14b(image,frames)
        return image

    def _continuous17c(self, plan):
        if not plan or len(plan)!=1:
            return False
        intent=intention13b(plan[0],self.cap.cles.values(),self.ops12)
        return bool(intent) and (intent[1] is None or intent[1][0]=="h")

    def _macro_applicable13b(self, action, plan, reste):
        # Only a continuous hold is merged with its running twin. Clicks and taps always replay.
        if (action.tool!="skip" and reste>.05 and tuple(plan)==self.dernier_plan14b
                and self._continuous17c(plan)):
            return Action("skip",{},{"phase":"maintien14b"})
        return action

    def _frozen17c(self, t):
        since=self.menu14b.still_since
        return since is not None and t-since>=4.

    def _compiler_plan_acteur13b(self, plan, w, h, held):
        if any(SCROLL16.fullmatch(p) for p in plan):
            # History keeps the 0..999 form used by every other pointer intent.
            return [agrandir15b(p) for p in plan],wheel16(plan,self.ops12,w,h,held)
        plan,action=super()._compiler_plan_acteur13b(plan,w,h,held)
        t=self.dernier_temps
        if (action is not None and action.tool=="sequence" and self.touches_vue12 and self._frozen17c(t)):
            self.mouvement12,self.loop12=self.delta16,self.in_loop16
            see=(self.sse14[-1].get("see") or "") if self.sse14 else ""
            action=self._reprise_vue12(action,see,t,w,h,HORIZON13B)
        return plan,action

    def _proposer_relance13b(self, t, w, h, reste):
        action=AgentPhase14B._proposer_relance13b(self,t,w,h,reste)
        if action is None:
            action=AgentPhase13B._proposer_relance13b(self,t,w,h,reste)
        if action is None and reste<=.05 and self._ignored17c(t):
            action=self._degager11(t,w,h,self.cap,*self.brief17c)
        return action

    def _ignored17c(self, t):
        """Frozen for four seconds while inputs keep being sent, and a stuck review did not see active play.

        A still screen alone is normal in a turn-based scene, so a declared start or restart key is never
        pressed on that evidence only.
        """
        since=self.menu14b.still_since
        return bool(self._frozen17c(t) and self.coach_venir is None and self.stuck_coached17c
                    and self.statistiques["macros_emises"]-self.freeze_base17c>=3
                    and self.playing_verdict17c<since)

    # ---- observation ---------------------------------------------------------------------------------

    def _observer13b(self, obs, t):
        mark=(self.index_partie,t)
        if self.seen13b17c==mark:
            return
        self.seen13b17c=mark
        super()._observer13b(obs,t)

    def _quantifier(self, image, obs, t):
        """Phase 11 action-effect measure on the miniature decoded once in _observe16."""
        cached=self.frame17c
        miniature=cached[1] if cached is not None and cached[0] is image else miniature_diff10(image)
        delta=None
        if miniature is not None and self.precedent_visuel is not None:
            delta=ImageChops.difference(miniature,self.precedent_visuel)
            diff=ImageStat.Stat(delta).mean[0]/255.
        else:
            diff=0.
        self.precedent_visuel=miniature
        self.immo=self.immo+1 if diff<.004 else 0
        self.dernier_effet=.65*self.dernier_effet+.35*diff
        if diff>=.020:
            self.degagements=0
            if self.reprise_attendue:
                self.statistiques["changement_apres_unstick"]+=1
                self.reprise_attendue=False
        if delta is None:
            return
        cle=tuple((obs.held or {}).get("keys") or ())
        if cle:
            self.memoire.append(f"{'+'.join(cle)[:42]}>{100*diff:.1f}%")
        if self.calibration_debut is None and cle and (diff>=.004 or self.etat_semantique=="PLAYING"):
            self.calibration_debut=t
        if not cle or self.calibration_debut is None or t-self.calibration_debut>2.8:
            return
        poids=[max(0,v-18) for v in delta.getdata()]
        total=sum(poids)
        if total and len(cle)==1 and len(self.effets[cle[0]])<8:
            x=round(999*sum((i%64)*v for i,v in enumerate(poids))/(63*total))
            y=round(999*sum((i//64)*v for i,v in enumerate(poids))/(39*total))
            self.effets[cle[0]].append((x,y,100*diff))
            self.statistiques["transitions_calibration"]+=1

    def _observe16(self, obs, t):
        self.observed_at17b=t
        small,miniature=decode17c(obs.image)
        self.frame17c=(obs.image,miniature)
        self.delta16=self.decision16.observe(obs.image,small)
        self.menu14b.measure(t,self.delta16)
        self.motion17b.append(self.delta16)
        if self.menu14b.still_count<=1:
            self.freeze_base17c=self.statistiques["macros_emises"]
        if self.delta16>.20:
            # A major transition invalidates the causal sample.
            self.collecte15b=Capture17C()
        life=self.evo16.started
        self._scene17c(t)
        self.hud17.observe(self.decision16.prior)
        if life is None and self.evo16.started is not None:
            self.hud_started17=self.hud17.changed
        self.etat_semantique=self.scene_state16
        self.in_loop16=self.loop16.update(t,dhash16(self.decision16.prior))
        if self.scene_state16!="GAME_OVER" and (not self.recent16 or self.tour%4==0):
            self.recent16.append(obs.image)

    def _scene17c(self, t):
        """Episode state from the complete streamed see, the coach verdict and frame evidence."""
        last=self.sse14[-1] if self.sse14 else None
        fresh=""
        if last is not None and last is not self.last_status16:
            self.last_status16=last
            if last.get("early"):
                self.statistiques["acteur_tokens_cache"]+=last.get("tokens_cache") or 0
                self.statistiques["acteur_tokens_prompt"]+=last.get("tokens_prompt") or 0
            fresh=last.get("see") or ""
            if fresh:
                self.see_exemples.append({"t_s":t,"see":fresh,"plan":last.get("plan")})
                if GAME_OVER13B.search(fresh) or REPRISE14B.search(fresh):
                    self.over_hint17c,self.over_streak17c=t,self.over_streak17c+1
                else:
                    self.over_streak17c=0
                    if MENU_SEE16B.search(fresh):
                        self.menu_hint17c=t
        state=self.scene_state16
        # A sudden change followed by a fixed screen with buttons corroborates a semantic hint. It never
        # sets a state alone: a still game screen also shows contrasted regions.
        still=self.menu14b.still_count>=3 or self.decision16.active
        over=self.over_hint17c is not None and t-self.over_hint17c<=3.
        menu=self.menu_hint17c is not None and t-self.menu_hint17c<=3.
        target=None
        if state=="GAME_OVER":
            moving=len(self.motion17b)==self.motion17b.maxlen and min(self.motion17b)>=.004
            if self.delta16>=.004:
                self.revived17c=True
            # Play resumed: the screen changed since the end screen and the actor no longer reports it.
            if not over and (self.delta16>.20 and t-self.state_since17c>=.4
                             or fresh and self.revived17c or moving):
                target="PLAYING"
        elif over and (still or self.over_streak17c>=2):
            target="GAME_OVER"
        elif menu and still and state!="MENU":
            target="MENU"
        elif self.delta16>=.004 and state!="PLAYING" and not menu:
            target="PLAYING"
        if target is not None:
            self._state16(t,target)

    def _state16(self, t, phase):
        previous=self.scene_state16
        started,deaths=self.evo16.started,self.evo16.deaths
        AgentPhase16A._state16(self,t,phase)
        if phase!=previous:
            self.state_since17c=t
            self.revived17c=False
            if phase=="PLAYING":
                # Never keep title, menu or end frames in the causal sample.
                self.collecte15b=Capture17C()
        if self.evo16.deaths==deaths:
            return
        fitness=(round(t-started,2),round(self.hud17.changed-self.hud_started17,3))
        # A life counts for a controller only if that controller really played it.
        pilot=self.life_pilot17 if self.life_macros17c>=5 else None
        self.rollback17=self.revision17.record(pilot,fitness)
        if (self.rollback17 is None and pilot is not None and isinstance(pilot.profile,tuple) and self.replay17):
            self.revision17.pending=(pilot,fitness,tuple(self.recent16))
        elif self.rollback17 is not None:
            self.evo_pending16=False
        self.life_pilot17,self.life_macros17c=None,0

    # ---- coach ---------------------------------------------------------------------------------------

    def _recevoir_coach12(self, maintenant):
        applied=self.statistiques["coach_appliques"]
        super(AgentPhase16A,self)._recevoir_coach12(maintenant)
        if self.statistiques["coach_appliques"]>applied:
            verdict,t=self.etat_semantique,self.dernier_temps
            if verdict=="GAME_OVER":
                self.over_hint17c,self.over_streak17c=t,2
                if self.scene_state16!="GAME_OVER":
                    self._state16(t,"GAME_OVER")
            elif verdict=="MENU":
                self.menu_hint17c=t
                if self.scene_state16 not in ("MENU","GAME_OVER"):
                    self._state16(t,"MENU")
            elif verdict=="PLAYING":
                self.over_hint17c=self.menu_hint17c=None
                self.playing_verdict17c=t
        self.etat_semantique=self.scene_state16

    def _coach_has_coverage16b(self, reste):
        # A click or a tap leaves nothing to keep alive while the coach uses the actor engine.
        return reste>=.55 or not self._continuous17c(self.dernier_plan14b)

    def _coach13b(self, obs, t, maintenant, reste):
        if (self.pilot16 is not None or self.coach_venir is not None or not self._actor_idle16b()
                or not obs.image or len(self.memoire13b)<3):
            return False
        stuck=(self.effet13b.repetitions>=2 and t-self.dernier_changement13b>=3.) or self._frozen17c(t)
        if not stuck:
            self.stuck_coached17c=False
        death=self.scene_state16=="GAME_OVER" and self.evo16.deaths>self.urgent_coached16b
        urgent=(death and t-self.dernier_coach>=8. or stuck and not self.stuck_coached17c and t-self.dernier_coach>=4.)
        if not urgent and (t<self.next_coach16 or not self._coach_has_coverage16b(reste)):
            return False
        frames=list(self.memoire13b)
        first,second=(min(frames[:-1],key=lambda item:abs(item[0]-(t-age))) for age in (8.,3.))
        views=tuple(item[1] for item in dict.fromkeys((first,second,(t,obs.image))))
        stable,dynamic=self._prompts13b(obs)
        task=self.coach_pool.submit(AgentPhase13B._vision_coach13b,self,views,dynamic,stable,self.systeme_coach13b)
        self.coach_venir=(self.index_partie,maintenant,task)
        self.dernier_coach,self.next_coach16=t,t+self.coach_interval16b
        if death:
            self.urgent_coached16b=self.evo16.deaths
        if stuck:
            self.stuck_coached17c=True
        self.statistiques["coach_demandes"]+=1
        return True

    # ---- background architect jobs -------------------------------------------------------------------

    def _cancel_jobs17c(self):
        for job in getattr(self,"jobs17c",()):
            job["cancel"].set()
            job["future"].cancel()
        self.jobs17c=[]

    def _submit17c(self, kind, function, *args):
        cancel=Event()
        future=self.pool15.submit(function,Lease17C(self.inkling16,cancel),*args)
        self.jobs17c=[job for job in self.jobs17c if not job["future"].done()]
        self.jobs17c.append({"kind":kind,"partie":self.index_partie,"scene":self.scene_id16,
                             "cancel":cancel,"future":future})
        return future

    def _drop17c(self, future):
        for job in self.jobs17c:
            if job["future"] is future:
                job["cancel"].set()
                future.cancel()

    def _record17c(self, trials):
        for trial in trials or ():
            if len(self.essais17c)<60:
                self.essais17c.append({"valide":bool(trial.get("valide")),"mode":trial.get("mode"),
                                       "diagnostic":str(trial.get("diagnostic") or "")[:160]})

    def _train17c(self, lease, replay, cap, ops, viewport, brief):
        lag=lag17c(replay)
        sample=(*replay.preparer(lag),cap,ops,viewport,brief)
        pilot,trials,ms=synthese17c(lease,*sample)
        for trial in trials:
            trial["lag"]=lag
        return pilot,trials,ms,sample

    def _mutation17c(self, lease, pilot, fitness, frames, sample):
        context=(f"Observed GAME_OVER. Fitness (survival seconds, HUD changes): {fitness}. "
                 "Use the last public frames to infer one likely cause of failure. Repair the earlier "
                 "bounded Python code while preserving useful behavior, or choose vlm_only.\nSOURCE:\n"
                 +pilot.profile[1].source)
        tail=[jpeg_block16(image16(frame,224),75) for frame in frames[-2:]]
        kind=self.architect_type17

        class Revision17C(kind):
            def request(expert, text, images, limit, schema=None):
                # One annotated frame and the last two frames before the failure.
                return lease.request(text+"\n"+context,[*images[:1],*tail],limit,schema)

        class Mutator17C:
            can_abstain=True

            def prepare(inner, *args):
                return Lease17C(Revision17C(),lease.cancel).prepare(*args)

        return synthese17c(Mutator17C(),*sample)

    def _evo17c(self, lease, frames, playbook):
        images=[jpeg_block16(image16(frame,320)) for frame in frames]
        # A bounded JSON field keeps the answer short: free text was cut at the token limit.
        reply=lease.request(
            "Review these public frames before failure. Return one concise, testable change to the playbook in English "
            "as JSON {\"advice\":\"...\"}. Prior strategy: "+playbook[:300],images,512,EVO17C)
        advice=json.loads(reply).get("advice","")
        return advice if type(advice) is str else ""

    def _scene_open17c(self):
        return (not self.scene_closed17c and self.abstentions17c<2 and self.scene_failures17c<2
                and self.scene_synth17c<2 and self.synth_count16<8)

    def _activate17c(self, pilot, t, *, challenger=False):
        self.pilot16=self.life_pilot17=pilot
        self.pilot_start16b=t
        # A blocked tile is confirmed only after the measured response delay of the body, plus two frames.
        pilot.confirm_ticks=2+self.lag_frames17c
        self.life_macros17c=self.budget_strikes17c=self.idle_ticks17c=0
        self.macro_prete=None
        if self.a_venir is not None:
            # The pending actor reply belongs to the hand-off that just ended.
            self.a_venir[-1].cancel()
            self.a_venir=None
        self.loop16=Loop16()
        self.in_loop16=False
        if challenger:
            self.revision17.challenger=pilot

    def _collect17c(self, t, playing):
        if self.evo_future16b is not None and self.evo_future16b.done():
            try:
                advice=self.evo_future16b.result().strip()
                if 0<len(advice)<=240:
                    self.playbook=((self.playbook or "")+" | AUTOPILOT TRIAL: "+advice)[-480:]
                    self.evo16.challenger=True
            except ERRORS17C:
                self.statistiques["evo_erreurs16b"]+=1
            self.evo_future16b=None
        if self.mutation17 is not None and self.mutation17.done():
            try:
                candidate,trials,_=self.mutation17.result()
                self.revision17.events.append({"mutation":trials})
                self._record17c(trials)
                if candidate is not None and isinstance(candidate.profile,tuple):
                    self.stage17,self.stage_fresh17c=candidate,False
            except ERRORS17C as exc:
                self.revision17.events.append({"mutation_error":type(exc).__name__})
            self.mutation17=None
        if self.futur15 is not None and self.futur15.done():
            try:
                pilot,trials,ms,sample=self.futur15.result()
                self.resultats15=trials
                self.statistiques["architecte_ms15"]=ms
                self._record17c(trials)
                if trials:
                    self.lag_frames17c=trials[0].get("lag",0)
                if any(trial.get("mode")=="vlm_only" for trial in trials):
                    self.scene_closed17c=True
                    self.abstentions17c+=1
                elif pilot is None:
                    self.scene_failures17c+=1
                if pilot is not None and (not playing or self.synth_scene16==self.scene_id16):
                    self.replay17=sample
                    self.statistiques["architecte_valide15"]+=1
                    if playing and self.delta16<=.25 and self.pilot16 is None:
                        self._activate17c(pilot,t)
                    else:
                        # Keep a validated controller until play resumes.
                        self.stage17,self.stage_fresh17c=pilot,True
            except ERRORS17C as exc:
                self.resultats15=[{"valide":False,"diagnostic":type(exc).__name__}]
                self.scene_failures17c+=1
            self.futur15=None

    def _synth16(self, obs, t, viewport):
        direction=self._capture_direction16(obs)
        playing=self.scene_state16=="PLAYING"
        if self.scene_seen17c!=self.scene_id16:
            self.scene_seen17c,self.scene_changed_at17c=self.scene_id16,t
            self.scene_synth17c=self.scene_failures17c=0
            self.scene_closed17c=False
        if (self.futur15 is not None and not self.futur15.done() and playing
                and self.synth_scene16!=self.scene_id16 and t-self.scene_changed_at17c>=2.):
            # The sampled scene is gone: stop its retries at once.
            self._drop17c(self.futur15)
            self.futur15=None
        self._collect17c(t,playing)
        if playing and self.pilot16 is None and self.delta16<=.25:
            if self.rollback17 is not None:
                pilot=self.rollback17
                self._activate17c(Pilot17C(pilot.profile,tuple(pilot.table.values()),pilot.geom,pilot.scene,
                                           pilot.calibration16b,cap=self.cap),t)
                self.rollback17,self.stage17=None,None
            elif self.stage17 is not None:
                pilot,self.stage17=self.stage17,None
                self._activate17c(pilot,t,challenger=not self.stage_fresh17c)
        busy=self.futur15 is not None or self.mutation17 is not None or self.evo_future16b is not None
        if not busy and self.coach_venir is None:
            if self.revision17.pending:
                pilot,fitness,frames=self.revision17.pending
                self.revision17.pending=None
                self.evo_pending16=False
                self.mutation17=self._submit17c("mutation",self._mutation17c,pilot,fitness,frames,self.replay17)
                busy=True
            elif self.evo_pending16 and self.recent16:
                self.evo_pending16=False
                self.evo_future16b=self._submit17c("evo",self._evo17c,tuple(self.recent16)[-3:],self.playbook or "")
                busy=True
        if (not playing or self.decision16.active or self.pilot16 is not None or self.stage17 is not None
                or self.rollback17 is not None):
            return
        if (len(self.collecte15b.observations)<70 or t-self.last_synth16<25 or busy
                or self.coach_venir is not None or not self._scene_open17c()):
            # Synchronous append: no acknowledgement frame is ever skipped.
            self.collecte15b.ajouter(t,obs.image,direction)
            return
        replay,self.collecte15b=self.collecte15b,Capture17C()
        brief=str(obs.info.get("description",""))+"\n"+str(obs.info.get("controls",""))
        if self.playbook and self.evo16.deaths:
            brief+="\nLive tactical feedback: "+self.playbook[:220]
        self.synth_count16+=1
        self.scene_synth17c+=1
        self.last_synth16=t
        self.synth_scene16=self.scene_id16
        self.futur15=self._submit17c("synthese",self._train17c,replay,self.cap,dict(self.ops12),viewport,brief)

    # ---- AutoPILOT -----------------------------------------------------------------------------------

    def _pilot_loop16b(self, t):
        start,progress=self.pilot_start16b,getattr(self.pilot16,"progress",None)
        return bool(self.in_loop16 and start is not None and t-start>=10.
                    and progress is not None and t-progress>=10.)

    def _live16(self, obs, t, viewport):
        start=self.clock17c()
        if self.scene_state16 in ("GAME_OVER","MENU"):
            raise Handoff16("game_over" if self.scene_state16=="GAME_OVER" else "menu")
        pilot=self.pilot16
        # Light buffers stay current while the controller owns the input.
        self._observer13b(obs,t)
        if self.pilot_start16b is not None and self.decision16.should_wake(t,self.pilot_start16b):
            raise Handoff16("decision_screen")
        if self._pilot_loop16b(t):
            raise Handoff16("loop")
        if self.delta16>.25:
            pilot.reset_map()
        receipt=obs.last_action or {}
        previous=self.derniere_action10
        if (receipt.get("ok") is True and receipt.get("tool")=="sequence" and not receipt.get("notice")
                and previous is not None and previous.meta.get("phase")=="autopilot16"):
            pilot.acked=True
        if obs.program_left_s>.05 and is_grid16b(pilot.profile):
            return Action("skip",{},{"phase":"autopilot16_continuity"})
        frames=obs.frames or ()
        prior=None
        if len(frames)>=2 and .015<=t-frames[-2][0]<=.3 and frames[-2][1]:
            prior=frames[-2][0],pixels16b(frames[-2][1])
        plan,evidence=pilot.plan(pixels16b(obs.image),t,intermediate=prior)
        action=compile_pilot17c(pilot.profile,plan,self.cap,self.ops12,*viewport)
        ms=1000*(self.clock17c()-start)
        self.latences15.append(ms)
        # One slow tick is tolerated. Three in a row return control to the actor.
        self.budget_strikes17c=self.budget_strikes17c+1 if ms>=EJECT17C else 0
        if self.budget_strikes17c>=3:
            raise Handoff16("budget")
        if action is None:
            waiting=evidence.get("attente") or not evidence.get("anchor")
            self.idle_ticks17c=0 if waiting else self.idle_ticks17c+1
            if self.idle_ticks17c>=10:
                raise Handoff16("vide")
            # The controller keeps the input: no silent fall back to the actor for this tick.
            return Action("skip",{},{"phase":"autopilot16_continuity"})
        self.idle_ticks17c=0
        self.life_macros17c+=1
        return action

    def _step10(self, obs, tools, maintenant):
        if self.origin_auto16 is not None and (obs.last_action or {}).get("ok") is False:
            self.statistiques["refus"]+=1
        pilot=self.pilot16
        action=super()._step10(obs,tools,maintenant)
        if pilot is not None and self.pilot16 is None and self.life_pilot17 is pilot and self.life_macros17c<5:
            # A controller that returned control without playing owns neither this life nor a mutation.
            self.life_pilot17=None
        return action


Agent=AgentPhase17C
