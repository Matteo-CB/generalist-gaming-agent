"""Phase 16A: a streamed actor, a separate visual coach and bounded live policies."""
from __future__ import annotations

import base64
import io
import json
import re
from collections import deque
from concurrent.futures import Future, InvalidStateError
from dataclasses import asdict, replace
from time import perf_counter
from urllib.request import Request

import numpy as np
from gga.protocol import validate

from agent.autopilot15 import (
    DIRECTIONS15, EtatPilotage15, Programme15, _grille15, _reflexe15, annoter15, assainir15,
    causaliser15, clusters15, compiler15, delta15, geometrie15, lire15, masque15, points15, schema15,
)
from agent.phase13b import capacites13b
from agent.phase14 import evenements_sse14, plan_partiel14
from agent.phase14b import AgentPhase14B, compiler14b
from agent.phase15a import Architecte15
from agent.phase15b import AgentPhase15B, Capture15B, agrandir15b, schema15b, syntaxe15b
from agent.protocole import Action
from agent.sandbox16 import Handoff16, Sandbox16, SandboxError16
from agent.vision16 import Flow16, Loop16, Template16, causal_scene16, dhash16, direction16, gray16, image16, view16


STATES16 = {"P":"PLAYING","M":"MENU","G":"GAME_OVER","S":"SHOP"}
SCROLL16 = re.compile(r"([un])([0-9]{2}),([0-9]{2})\Z")
CONTROLS16 = (
    'Read the current public scene and act toward Goal. Return compact JSON with plan first and s last: '
    '{"plan":["KEY"],"s":"P"}. s: P playing, M menu, G game over, S shop or decision. '
    'Default to one smooth intent and use continue only when the current input still helps. '
    'Combine at most two keys and one pointer op with +. Mouse coordinates use exactly two digits per axis. '
    'Use separate taps for deliberate grid steps. Avoid opposite directions within one plan. '
    'Use LAST and visual feedback to revise a failed decision. Read and choose visible UI options.'
)


def capacites16a(controls, description, tools):
    cap, ops=capacites13b(controls,description,tools)
    if any(t.name=="scroll" for t in tools) and re.search(r"\b(scroll|wheel)\b",controls,re.I):
        ops.update(u="scroll up",n="scroll down")
    return cap,ops


def schema16a(cap, ops):
    spec=schema15b(cap,ops)
    obj=spec["json_schema"]["schema"]
    plans=obj["properties"]["plan"]
    non_scroll=syntaxe15b(cap,{k:v for k,v in ops.items() if k not in "un"})
    wheel=[op+r"[0-9]{2},[0-9]{2}" for op in "un" if op in ops]
    choices=plans["anyOf"][0]["items"]["anyOf"]
    choices[0]["pattern"]=non_scroll
    if wheel:
        choices.append({"type":"string","pattern":"^(?:"+"|".join(wheel)+")$"})
    plans["anyOf"][1]["items"]["pattern"]=non_scroll
    obj["properties"]={"plan":plans,"s":{"type":"string","enum":list(STATES16)}}
    obj["required"]=["plan","s"]
    return spec


def read16(text, finish):
    try:
        obj=json.loads(text)
    except (TypeError,ValueError):
        return "",[]
    if (finish=="length" or type(obj) is not dict or set(obj)!={"plan","s"} or
            not isinstance(obj["s"],str) or obj["s"] not in STATES16):
        return "",[]
    plan=obj["plan"]
    if not isinstance(plan,list) or not 1<=len(plan)<=4 or not all(type(x) is str for x in plan):
        return "",[]
    return STATES16[obj["s"]],plan


def wheel16(plan, ops, width, height, held):
    match=SCROLL16.fullmatch(plan[0]) if len(plan)==1 else None
    if match is None or match[1] not in ops:
        return None
    if set(held)&{"Control","Meta","ControlLeft","ControlRight","MetaLeft","MetaRight"}:
        return Action("wait",{"duration_ms":50,"release_inputs":True},{"phase":"scroll_release16"})
    x=min(width-1,(int(match[2])*10+5)*width//1000)
    y=min(height-1,(int(match[3])*10+5)*height//1000)
    action=Action("scroll",{"x":x,"y":y,"dy":-100 if match[1]=="u" else 100},{"phase":"scroll16"})
    validate(action.tool,action.params,width,height)
    return action


def jpeg_block16(image, quality=83):
    out=io.BytesIO()
    image.save(out,"JPEG",quality=quality)
    return {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(out.getvalue()).decode("ascii")}}


class Architecte16(Architecte15):
    controller_tokens=1536
    source_limit=2400

    def request(self, text, images, limit, schema=None):
        data={"model":"inkling","temperature":0,"max_tokens":limit,
              "messages":[{"role":"user","content":[{"type":"text","text":text},*images]}]}
        if schema:
            data["response_format"]={"type":"json_schema","json_schema":{
                "name":"bounded_controller","strict":True,"schema":schema}}
        req=Request(self.url,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        with self.opener.open(req,timeout=23) as response:
            choice=json.load(response)["choices"][0]
        if choice.get("finish_reason")=="length":
            raise ValueError("Architect output was truncated")
        return choice["message"].get("content") or ""

    def prepare(self, images, clusters, cap, ops, brief, scene, geometry):
        from PIL import Image

        with Image.open(io.BytesIO(images[-1])) as source:
            image=jpeg_block16(annoter15(source,clusters))
        rows=[asdict(c) for c in clusters]
        best=sorted((c for c in clusters if not c.in_hud),key=lambda c:-c.causal_motion)
        context={"public_brief":brief[:800],"legal_keys":list(cap.cles.values()),"pointer_ops":list(ops),
                 "top_causal_clusters":[c.identifiant for c in best[:4]],
                 **scene,"grid_step_px":geometry.step_px if geometry else None,"clusters":rows}
        alternatives=schema15(clusters,tuple(cap.cles.values()),ops)["oneOf"]
        py={"mode":{"const":"python"},"avatar_id":{"type":"string","enum":[c.identifiant for c in clusters]},
            "source":{"type":"string","maxLength":self.source_limit}}
        schema=self.controller_schema({"oneOf":[*alternatives,{"type":"object","properties":py,"required":list(py),"additionalProperties":False}]})
        instruction=(
            "Write one controller for the public objective and legal controls. Use the ranked causal clusters "
            "to identify the controlled avatar, exclude HUD and walkable ground from walls. "
            "Prefer grid_bfs for a tile board and reflex_action for a moving scene if adequate. For a new policy return mode python, avatar_id and "
            "source containing def step(frame, api, mem). Return one intent string or a list of at most four "
            "legal intents (e.g. a legal key or h500,500 on the 0..999 pointer grid). "
            "frame is a dict with width, height, time and camera_centered. "
            "api.find_template() returns (x,y) in frame pixels or None; api.color_blobs('C1') returns points; "
            "api.moving_objects() returns x,y,vx,vy,area,ttc,future_x,future_y rows; "
            "api.grid_bfs(goal_ids,wall_ids,move_keys) takes at most three goal IDs, three wall IDs and keys in "
            "[up,down,left,right] order. Do not treat ground as walls. api.dhash_loop() returns bool; "
            "api.handoff('reason') returns control to the actor. mem['key'] stores bounded values. "
            "Keep Python short: at most twelve lines. Allowed: finite for-loops, arithmetic, conditions, direct "
            "API calls, mem.get, len, abs, min, max, int and str. No import, while or recursion. A pointer intent "
            "must include an allowed prefix, e.g. 'h'+str(x)+','+str(y). A raw coordinate is invalid. "
            "Return strict JSON.\n"+json.dumps(context,separators=(",",":"),ensure_ascii=False))
        instruction=self.controller_instructions(instruction,cap,ops,geometry)
        def propose(feedback, previous):
            repair=("\nCounterexample: "+feedback+"\nRepair the failure. Prior candidate: "+previous[:600]) if feedback else ""
            return self.request(instruction+repair,[image],self.controller_tokens,schema)
        return propose

    def controller_schema(self, schema):
        return schema

    def controller_instructions(self, instruction, cap, ops, geometry):
        return instruction


def bounded_plan16(value):
    plan=(value,) if isinstance(value,str) else value
    if type(plan) is not tuple or not 1<=len(plan)<=4 or not all(type(x) is str for x in plan):
        raise SandboxError16("Expected one to four action intents")
    return plan


def downward_drift16(clusters, samples):
    anchor=max((c for c in clusters if not c.in_hud),key=lambda c:c.causal_motion,default=None)
    if anchor is None or anchor.causal_motion<.18:
        return False
    motions=[]
    for before,command,after in samples:
        if command is not None:
            continue
        a,b=(points15(masque15(frame,anchor)) for frame in (before,after))
        if not len(a) or not len(b):
            continue
        shifts=b-a[0]
        dx,dy=shifts[np.linalg.norm(shifts,axis=1).argmin()]
        motions.append(dy>=1. and abs(dx)<=max(1.,dy*.5))
    return bool(len(motions)>=3 and sum(motions)>=.75*len(motions))


class Pilot16:
    template_type=Template16
    budget_live_ms=4.
    budget_dry_ms=8.

    def __init__(self, profile, clusters, geom, scene, warm):
        self.profile,self.geom,self.scene=profile,geom,scene
        self.table={c.identifiant:c for c in clusters}
        self.anchor_id=profile[0] if isinstance(profile,tuple) else profile.avatar_id
        self.state=EtatPilotage15(causal=True)
        self.memory={}
        self.previous=None
        self.time=None
        self.template=None
        self.flow=Flow16()
        self.hashes=Loop16()
        self.absent=0
        self.baseline=None
        self.progress=None
        self.fixed=False
        avatar=self.blobs(warm,self.anchor_id)
        if avatar:
            self.template=self.template_type(gray16(warm),avatar[0])

    def blobs(self, frame, ident):
        return tuple(tuple(float(x) for x in pt) for pt in points15(masque15(frame,self.table[ident]))[:8])

    def locate(self, rgb, gray):
        if self.scene["camera_centered"]:
            return ((rgb.shape[1]-1)/2,(rgb.shape[0]-1)/2)
        if self.template is not None and (point:=self.template.find(gray)) is not None:
            return point
        candidates=self.blobs(rgb,self.anchor_id)
        if not candidates:
            return None
        if self.state.avatar is not None:
            point=min(candidates,key=lambda x:float(np.linalg.norm(x-self.state.avatar)))
        else:
            point=candidates[0]
        self.template=self.template_type(gray,point)
        return point

    def grid(self, rgb, avatar, profile, evidence):
        if self.geom is None or avatar is None:
            return ()
        ids=(*profile.target_ids,*profile.hazard_ids,*profile.wall_ids)
        masks={k:masque15(rgb,self.table[k]) for k in set(ids)}
        return _grille15(profile,masks,self.geom,avatar,self.state,evidence)[0]

    def plan(self, rgb, t, *, intermediate=None, dry=False):
        gray=gray16(rgb)
        avatar=self.locate(rgb,gray)
        evidence={"anchor":avatar is not None,"trajet_bfs":False}
        if not dry:
            self.fixed=self.hashes.update(t,dhash16(gray))
        before=self.previous
        delay=t-self.time if self.time is not None else .2
        if intermediate is not None:
            ti,frame=intermediate
            before,delay=gray16(frame),t-ti
        self.observe_motion(before,gray,delay,avatar)
        self.previous,self.time=gray,t
        if avatar is not None:
            self.state.avatar=np.asarray(avatar)
        self.absent=0 if avatar is not None else self.absent+1
        if not dry:
            if self.absent>=5:
                raise Handoff16("ancre_absente")
            if self.loop_fault(t):
                raise Handoff16("loop")
            if self.progress is None:
                self.progress=t
            if avatar is not None:
                radius=2*max(self.geom.step_px) if self.geom else .08*min(gray.shape)
                camera_progress=(self.scene["camera_centered"] and before is not None
                                 and before.shape==gray.shape
                                 and np.mean(np.abs(before.astype(np.int16)-gray)>18)>.015)
                if self.baseline is None or np.linalg.norm(self.state.avatar-self.baseline)>radius or camera_progress:
                    self.progress,self.baseline=t,self.state.avatar
            if t-self.progress>=12:
                raise Handoff16("stagne")
        if avatar is None:
            return (),evidence
        if isinstance(self.profile,tuple):
            def grid(goals,walls,keys):
                if not all(type(x) is tuple for x in (goals,walls,keys)) or len(keys)!=4 or max(len(goals),len(walls))>3:
                    raise SandboxError16("Invalid grid parameters")
                walls=tuple(k for k in walls if not self.table[k].walkable_hint)
                grid16=Programme15("grid_bfs",self.anchor_id,goals,(),walls,keys)
                return self.grid(rgb,self.state.avatar,grid16,evidence)
            api={"find_template":lambda:tuple(avatar),"color_blobs":lambda ident:self.blobs(rgb,ident),
                 "moving_objects":lambda:self.flow.objects(before,gray,delay,avatar),
                 "grid_bfs":grid,"dhash_loop":lambda:self.fixed}
            api=self.bind_api(api,rgb,avatar,evidence)
            frame={"width":gray.shape[1],"height":gray.shape[0],"time":t,"camera_centered":self.scene["camera_centered"]}
            value,self.memory=self.profile[1].run(
                frame,api,self.memory,budget_ms=self.budget_dry_ms if dry else self.budget_live_ms)
            return self.coerce(value),evidence
        p=self.profile
        if p.mode=="grid_bfs":
            return self.grid(rgb,self.state.avatar,p,evidence),evidence
        masks={k:masque15(rgb,self.table[k]) for k in set((*p.target_ids,*p.hazard_ids))}
        motions=self.flow.objects(before,gray,delay,avatar)
        imminent=min((obj for obj in motions if obj[5]<=.35),key=lambda obj:obj[5],default=None)
        if imminent is not None and (p.hazard_ids or len(motions)>=2):
            dx,dy=avatar[0]-imminent[6],avatar[1]-imminent[7]
            flee=max(range(4),key=lambda i:dx*DIRECTIONS15[i][0]+dy*DIRECTIONS15[i][1])
            if p.move_keys[flee]:
                return (p.move_keys[flee],),evidence
        plan,_=_reflexe15(p,masks,self.state.avatar,self.state,evidence,rgb.shape[:2])
        return plan,evidence

    def observe_motion(self, before, gray, delay, avatar):
        pass

    def loop_fault(self, t):
        return self.fixed

    def coerce(self, value):
        return bounded_plan16(value)

    def bind_api(self, api, rgb, avatar, evidence):
        return api


def compile_pilot16(profile, plan, cap, ops, width, height):
    if not plan or plan==("continue",):
        return None
    if not isinstance(profile,tuple) and profile.mode=="grid_bfs":
        if any(key not in cap.cles.values() for key in plan):
            return None
        action=compiler15(profile,plan[:1],cap,ops,width,height)
    else:
        action=compiler14b(list(plan),cap,ops,width,height)
    if action is None or action.tool=="skip":
        return None
    params=action.params
    if action.tool=="sequence":
        steps=[dict(x) for x in params["steps"]]
        if len(steps)==1:
            steps[0]["duration_ms"]=320
        params={"steps":steps}
    validate(action.tool,params,width,height)
    return Action(action.tool,params,{"phase":"autopilot16"})


def synthese16(architect, adjusted, holdout, timeline, pairs, cap, ops, viewport, brief, *,
              pilot_factory=None, compiler=None, pixels=None, geometry_pixels=None, require_pointer=False,
              max_ms=5., sandbox=Sandbox16):
    started=perf_counter()
    pixels=pixels or (lambda j:np.asarray(image16(j)))
    pilot_factory=pilot_factory or Pilot16
    compiler=compiler or compile_pilot16
    fit=tuple(pixels(j) for j in adjusted)
    reserved=tuple(pixels(j) for j in holdout)
    considered=pairs[-30:]
    indices=tuple(dict.fromkeys(i for a,_,b in considered for i in (a,b)))
    images={i:pixels(timeline[i]) for i in indices}
    samples=[(images[a],d,images[b]) for a,d,b in considered]
    scene=causal_scene16(samples)
    ordered={i:n for n,i in enumerate(indices)}
    transitions=[(ordered[a],d,ordered[b]) for a,d,b in considered]
    clusters=causaliser15(clusters15(fit),tuple(images.values()) or fit,transitions)
    scene["avatar_falls_at_rest"]=not scene["camera_centered"] and downward_drift16(clusters,samples)
    terrain=tuple(geometry_pixels(j) for j in adjusted) if geometry_pixels else fit
    geom=geometrie15(terrain,[(d is not None,delta15(a,b)) for a,d,b in samples],fit[0].shape[:2])
    trials=[]
    if not clusters:
        return None,trials,0.
    propose=architect.prepare(adjusted,clusters,cap,ops,brief,scene,geom)
    previous,diagnostic="",""
    for _ in range(3):
        data={}
        try:
            previous=propose(diagnostic,previous)
            obj=json.loads(previous)
            if type(obj) is not dict:
                raise SandboxError16("Controller JSON must be an object")
            if (getattr(architect,"can_abstain",False) and obj.get("mode")=="vlm_only"
                    and type(obj.get("reason")) is str and len(obj["reason"])<=160):
                trials.append({"valide":False,"mode":"vlm_only","reponse":previous,"diagnostic":obj["reason"]})
                break
            anchor=next((c for c in clusters if c.identifiant==obj.get("avatar_id")),None)
            if anchor is None or anchor.in_hud:
                raise SandboxError16("Select a measured, non-HUD avatar ID")
            best=max((c.causal_motion for c in clusters if not c.in_hud),default=0.)
            if anchor.causal_motion<.12 and best>=.24 and not scene["camera_centered"]:
                raise SandboxError16("Selected avatar does not respond to input. Use top_causal_clusters.")
            if obj.get("mode")=="python" and set(obj)=={"mode","avatar_id","source"}:
                profile=(anchor.identifiant,sandbox(obj["source"]))
            else:
                try:
                    eligible=tuple(replace(x,causal_motion=0.) for x in clusters) if scene["camera_centered"] else clusters
                    profile=lire15(previous,eligible,tuple(cap.cles.values()),ops)
                except ValueError as exc:
                    raise SandboxError16("Primitive fields, role separation or controls failed validation") from exc
                profile=assainir15(profile,clusters,fit,geom)
            pilot=pilot_factory(profile,clusters,geom,scene,fit[-1])
            warm=perf_counter()
            try:
                pilot.plan(fit[-1],0.,dry=True)
            except SandboxError16:
                pass
            warm_ms=1000*(perf_counter()-warm)
            pilot=pilot_factory(profile,clusters,geom,scene,fit[-1])
            details=[]
            for i,rgb in enumerate(reserved):
                tic=perf_counter()
                plan,evidence=pilot.plan(rgb,i*.2,dry=True)
                action=compiler(profile,plan,cap,ops,*viewport)
                pointer=bool(action and ("x" in action.params or any("x" in step for step in action.params.get("steps",()))))
                details.append({**evidence,"legal":action is not None,"plan":plan,"pointeur":pointer,
                                "ms":1000*(perf_counter()-tic)})
            anchors=sum(d["anchor"] for d in details)
            paths=sum(d["legal"] and d["trajet_bfs"] for d in details)
            legal=sum(d["legal"] for d in details)
            is_grid=profile[1].uses_grid if isinstance(profile,tuple) else profile.mode=="grid_bfs"
            varied=len({d["plan"] for d in details if d["legal"]})
            pointer_count=sum(d["pointeur"] for d in details)
            good=(len(details)==7 and anchors>=6 and legal>=6 and (not is_grid or paths>=6)
                  and (is_grid or varied>=2)
                  and (not require_pointer or is_grid or pointer_count>=1)
                  and all(not d["plan"] or d["legal"] for d in details)
                  and all(d["ms"]<max_ms for d in details))
            diagnostic=("" if good else
                f"On seven held-out frames: {anchors} avatar anchors, {legal} legal actions, {paths} legal BFS paths, "
                f"{varied} distinct legal actions, maximum {max((d['ms'] for d in details),default=0):.2f} ms. "
                "Require six legal BFS paths for grid policies or at least two distinct actions for reactive ones. "
                "Repair the missing evidence, do not replace the policy with a constant move.")
            if require_pointer and not is_grid and not pointer_count:
                diagnostic+=" No legal pointer action was emitted; use api.to_grid(x,y) and a permitted pointer operation."
            data={"valide":good,"ancrages":anchors,"trajets_bfs":paths,"details":details,"mode":obj["mode"],
                  "actions_distinctes":varied,"temps_prechauffage_ms":warm_ms,"pointeur":pointer_count,
                  "avatar_causal_motion":anchor.causal_motion}
        except (OSError,TypeError,ValueError,AttributeError,KeyError) as exc:
            diagnostic=str(exc) if isinstance(exc,SandboxError16) else f"Candidate failed: {type(exc).__name__}"
            data={"valide":False}
        trials.append({"reponse":previous,"diagnostic":diagnostic,**data})
        if data["valide"]:
            return pilot_factory(profile,clusters,geom,scene,fit[-1]),trials,1000*(perf_counter()-started)
    return None,trials,1000*(perf_counter()-started)




class Decision16:
    def __init__(self):
        self.prior=None
        self.changed=None
        self.active=False

    def observe(self, t, jpeg, state):
        gray=gray16(np.asarray(image16(jpeg,96)))
        delta=0. if self.prior is None or self.prior.shape!=gray.shape else float(
            np.mean(np.abs(gray.astype(np.int16)-self.prior)>22))
        self.prior=gray
        if delta>.15:
            self.changed=t
            self.active=False
        if delta>.006 and delta<=.15:
            self.changed=None
            self.active=False
        if state=="SHOP" or self.changed is not None and .6<=t-self.changed<=2.:
            self.active=True
        if state=="PLAYING" and self.changed is None:
            self.active=False
        return delta


class EvoTest16:
    def __init__(self):
        self.best=None
        self.baseline=None
        self.failures=0
        self.deaths=0
        self.started=None
        self.challenger=False

    def observe(self,t,previous,current,playbook):
        if current=="PLAYING" and self.started is None:
            self.started=t
        if current!="GAME_OVER" or previous=="GAME_OVER" or self.started is None:
            return False,None
        survival=t-self.started
        self.started=None
        self.deaths+=1
        if self.best is None or survival>self.best:
            self.best,self.baseline=survival,playbook
            self.challenger=False
            self.failures=0
        elif self.challenger and survival<.6*self.best:
            self.failures+=1
            if self.failures>=2:
                self.challenger=False
                self.failures=0
                return True,self.baseline
        return True,None


class AgentPhase16A(AgentPhase15B):
    actor_max_tokens16=64
    prompt_acteur13b=CONTROLS16
    construire_schema13b=staticmethod(schema16a)

    def __init__(self, backend=None, architect=None):
        self.inkling16=architect or Architecte16()
        super().__init__(backend)

    def etat13b(self):
        super().etat13b()
        self.decision16=Decision16()
        self.evo16=EvoTest16()
        self.scene_state16="UNKNOWN"
        self.last_status16=None
        self.recent16=deque(maxlen=4)
        self.synth_count16=0
        self.last_synth16=-25.
        self.pilot16=None
        self.delta16=0.
        self.loop16=Loop16()
        self.in_loop16=False
        self.age_auto16=[]
        self.origin_auto16=None
        self.next_coach16=15.
        self.evo_pending16=False
        self.coach_challenger16=False
        self.scene_id16=0

    def _init13b(self,obs,tools):
        super()._init13b(obs,tools)
        cap, ops=capacites16a(str(obs.info.get("controls","")),str(obs.info.get("description","")),tools)
        self.cap,self.ops12=cap,ops
        self.schema13b=schema16a(cap,ops)
        pattern=syntaxe15b(cap,{k:v for k,v in ops.items() if k not in ("u","n")})
        if "u" in ops:
            pattern=rf"(?:{pattern}|[un][0-9]{{2}},[0-9]{{2}})"
            self.systeme12+="\nWheel: u50,50 up, n50,50 down. Use one wheel intent per plan."
        self.grammaire13b=re.compile(pattern)

    def _lire_plan_acteur13b(self,text,stop):
        return read16(text,stop)

    def _compiler_plan_acteur13b(self,plan,w,h,held):
        if any(SCROLL16.fullmatch(p) for p in plan):
            return plan,wheel16(plan,self.ops12,w,h,held)
        return super()._compiler_plan_acteur13b(plan,w,h,held)

    def _actor_image16(self,jpeg,pointer,viewport,mouse,large):
        return view16(jpeg,mouse,pointer,viewport,decision=large)

    def _acteur_disponible13b(self):
        return not self.a_venir

    def _soumettre_acteur13b(self,*args):
        large=self._actor_scale16()
        signal=Future()
        measurements=self.sse14
        def run():
            try:
                self._stream16(signal,*args,large=large,measurements=measurements)
            except (ValueError,TypeError,OSError,KeyError) as exc:
                if not signal.done():
                    try:
                        signal.set_exception(exc)
                    except InvalidStateError:
                        pass
        self.stream_task16=self.executant.submit(run)
        return signal

    def _actor_scale16(self):
        return self._large16()

    def _large16(self):
        return self.decision16.active or self.scene_state16 in ("MENU","SHOP","GAME_OVER")

    def _actor_payload16(self,plan,parsed=None):
        return {"plan":plan,"s":(parsed or {}).get("s","P")}

    def _actor_messages16(self, image, dyn, stable, systeme):
        return [{"role":"system","content":systeme},{"role":"user",
                 "content":[{"type":"text","text":stable+"\n"+dyn},jpeg_block16(image)]}]

    def _stream16(self,signal,jpeg,pointer,viewport,mouse,dyn,stable,systeme,schema,*,large,measurements):
        start=perf_counter()
        image=self._actor_image16(jpeg,pointer,viewport,mouse,large)
        if not hasattr(self.vlm,"opener"):
            result=self.vlm(image,dyn,systeme=systeme,stable=stable,schema=schema)
            payload=json.loads(result[0]) if result[0] else {"plan":["wait"],"s":"P"}
            payload=self._actor_payload16(payload.get("plan",["wait"]),payload)
            signal.set_result((json.dumps(payload),*result[1:],1000*(perf_counter()-start)))
            return
        data={"model":"phase11-qwen","temperature":0,"max_tokens":self.actor_max_tokens16,
              "chat_template_kwargs":{"enable_thinking":False},"stream":True,
              "stream_options":{"include_usage":True},"response_format":schema,
              "messages":self._actor_messages16(image,dyn,stable,systeme)}
        req=Request(self.vlm.url,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        full,finish,first,early="",None,None,None
        tokens,cache=0,0
        try:
            with self.vlm.opener.open(req,timeout=5) as stream:
                for event in evenements_sse14(stream):
                    if event.get("error"):
                        raise ValueError("Actor server returned a streaming error")
                    usage=event.get("usage") or {}
                    tokens=usage.get("prompt_tokens",tokens)
                    cache=(usage.get("prompt_tokens_details") or {}).get("cached_tokens",cache)
                    for choice in event.get("choices",()):
                        fragment=(choice.get("delta") or {}).get("content") or ""
                        finish=choice.get("finish_reason") or finish
                        if fragment and first is None:
                            first=1000*(perf_counter()-start)
                        full+=fragment
                        if len(full)>2048:
                            raise ValueError("Actor output exceeds limit")
                        if early is None and (plan:=plan_partiel14(full)) is not None:
                            early=1000*(perf_counter()-start)
                            if not signal.cancelled():
                                signal.set_result((json.dumps(self._actor_payload16(plan)),0,0,"stop",early))
            complete=1000*(perf_counter()-start)
            state,plan=self._lire_plan_acteur13b(full,finish)
            if not signal.done():
                signal.set_result((full,cache,tokens,finish,complete))
            measurements.append({"premier_token_ms":first,"plan_ms":early,"complet_ms":complete,
                "strict_complet":bool(plan),"plan":plan,"see":state,"finish":finish,
                "tokens_cache":cache,"tokens_prompt":tokens,"image_px":max(image.size),"early":early is not None})
        except (OSError,KeyError,TypeError,ValueError) as exc:
            measurements.append({"strict_complet":False,"erreur":type(exc).__name__})
            raise

    def _prompts13b(self,obs):
        steady,dynamic=super()._prompts13b(obs)
        if self.in_loop16:
            dynamic+="\nLOOP_DETECTED: choose a different route, timing or interaction."
        if self.decision16.active:
            dynamic+="\nDECISION_SCREEN: inspect UI and choose a useful option if one is shown."
        return steady,dynamic

    def _coach16a(self,frames,dynamic,playbook,brief,decision,death):
        start=perf_counter()
        system=("Read the public game frames and give concise tactical advice in English. "
                "Output four lines: STATE: MENU or PLAYING or GAME_OVER; MECHANICS:; STRATEGY:; AVOID:. "
                "State GAME_OVER only when a defeat or restart screen is visible. "
                "For shops or upgrades identify the useful choice and exact grid location when visible.")
        if death:
            system+=" Review the last four frames before death and propose one specific, testable change."
        images=[jpeg_block16(image16(x,896 if decision and i==len(frames)-1 else 352))
                for i,x in enumerate(frames)]
        text=self.inkling16.request(f"{system}\n{brief}\nPrior: {playbook or 'none'}\n{dynamic}",images,512)
        return text,0,0,"stop",1000*(perf_counter()-start)

    def _coach13b(self,obs,t,maintenant,reste):
        # Return False so the parent can launch the actor during this very turn.
        if self.coach_venir is not None or self.futur15 is not None or not self.recent16:
            return False
        urgent=self.decision16.active or self.evo_pending16
        if t<self.next_coach16 and not (urgent and t-self.dernier_coach>=6):
            return False
        frames=tuple(self.recent16)
        if not self.evo_pending16:
            frames=frames[-2:]
        brief="Goal: "+str(obs.info.get("description",""))[:500]+"\nControls: "+str(obs.info.get("controls",""))[:500]
        _,dynamic=self._prompts13b(obs)
        task=self.coach_pool.submit(self._coach16a,frames,dynamic,self.playbook,brief,
                                    self.decision16.active,self.evo_pending16)
        self.coach_venir=(self.index_partie,maintenant,task)
        self.dernier_coach,self.next_coach16=t,t+16.
        self.statistiques["coach_demandes"]+=1
        self.coach_challenger16=self.evo_pending16
        self.evo_pending16=False
        return False

    def _state16(self,t,phase):
        death,rollback=self.evo16.observe(t,self.scene_state16,phase,self.playbook)
        self.scene_state16=phase
        self.evo_pending16=self.evo_pending16 or death
        if rollback is not None:
            self.playbook=rollback
            self.regles12={}

    def _recevoir_coach12(self, maintenant):
        accepted=self.statistiques["coach_appliques"]
        super()._recevoir_coach12(maintenant)
        if self.statistiques["coach_appliques"]>accepted:
            if self.etat_semantique in ("MENU","GAME_OVER"):
                self._state16(self.dernier_temps,self.etat_semantique)
            if self.coach_challenger16:
                self.evo16.challenger=True

    def _observe16(self,obs,t):
        # Evaluate a life transition once per consumed streamed status, independently of actor plans.
        status=self.sse14[-1] if self.sse14 else None
        if status is not None and status is not self.last_status16:
            self.last_status16=status
            phase=status.get("see")
            if phase in STATES16.values():
                self._state16(t,phase)
        self.delta16=self.decision16.observe(t,obs.image,self.scene_state16)
        self.in_loop16=self.loop16.update(t,dhash16(self.decision16.prior))
        if self.scene_state16!="GAME_OVER" and (not self.recent16 or self.tour%4==0):
            self.recent16.append(obs.image)

    def _capture_direction16(self,obs):
        return direction16((obs.held or {}).get("keys",()))

    def _synth16(self,obs,t,viewport):
        if self.futur15 is not None:
            if self.futur15.done():
                try:
                    pilot,trials,ms=self.futur15.result()
                    self.resultats15=trials
                    self.statistiques["architecte_ms15"]=ms
                    if (pilot is not None and self.scene_state16 not in ("GAME_OVER","MENU","SHOP")
                            and self.delta16<=.25 and self.synth_scene16==self.scene_id16):
                        self.pilot16=pilot
                        self.statistiques["architecte_valide15"]+=1
                        self.macro_prete=None
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    self.resultats15=[{"valide":False,"diagnostic":type(exc).__name__}]
                self.futur15=None
            return
        if self.pilot16 is not None or self.synth_count16>=8:
            return
        if self.futur_capture15b is not None and not self.futur_capture15b.done():
            return
        if self.scene_state16 in ("MENU","GAME_OVER","SHOP") or self.decision16.active:
            return
        if len(self.collecte15b.observations)<70 or t-self.last_synth16<25 or self._architecte_occupe16():
            d=self._capture_direction16(obs)
            self.futur_capture15b=self.vision_pool15b.submit(self.collecte15b.ajouter,t,obs.image,d)
            return
        replay=self.collecte15b
        self.collecte15b=Capture15B()
        cap,ops=self.cap,dict(self.ops12)
        brief=str(obs.info.get("description",""))+"\n"+str(obs.info.get("controls",""))
        if self.playbook and self.evo16.deaths:
            brief+="\nLive tactical feedback: "+self.playbook[:220]
        self.synth_count16+=1
        self.last_synth16=t
        self.synth_scene16=self.scene_id16
        self.futur15=self.pool15.submit(self._train_pilot16,replay,cap,ops,viewport,brief)

    def _train_pilot16(self,replay,cap,ops,viewport,brief):
        return self._synthese16(self.inkling16,*replay.preparer(),cap,ops,viewport,brief)

    _synthese16=staticmethod(synthese16)

    def _architecte_occupe16(self):
        return self.coach_venir is not None

    def _live16(self,obs,t,viewport):
        start=perf_counter()
        pilot=self.pilot16
        if self.delta16>.25:
            raise Handoff16("transition")
        if (self.decision16.active or self.scene_state16 in ("MENU","SHOP","GAME_OVER")
                or self.etat_semantique in ("MENU","SHOP","GAME_OVER")):
            raise Handoff16("decision_screen")
        if self.in_loop16:
            raise Handoff16("loop")
        if obs.program_left_s>.05 and not isinstance(pilot.profile,tuple) and pilot.profile.mode=="grid_bfs":
            return Action("skip",{},{"phase":"autopilot16_continuity"})
        frames=obs.frames or ()
        prior=None
        if len(frames)>=2 and .015<=t-frames[-2][0]<=.3 and frames[-2][1]:
            prior=frames[-2][0],np.asarray(image16(frames[-2][1]))
        plan,_=pilot.plan(np.asarray(image16(obs.image)),t,intermediate=prior)
        action=compile_pilot16(pilot.profile,plan,self.cap,self.ops12,*viewport)
        ms=1000*(perf_counter()-start)
        self.latences15.append(ms)
        if ms>=8:
            raise Handoff16("budget")
        return action

    def _step10(self,obs,tools,maintenant):
        t=float(obs.elapsed_s)
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
            self.dernier_temps=t
        if self.cap is None:
            self._init13b(obs,tools)
        if not obs.image:
            return AgentPhase14B._step10(self,obs,tools,maintenant)
        viewport=int(obs.info.get("width",1600)),int(obs.info.get("height",1000))
        if self.origin_auto16 is not None:
            if (obs.last_action or {}).get("ok") is True:
                self.age_auto16.append(1000*(t-self.origin_auto16))
            self.origin_auto16=None
        self._observe16(obs,t)
        if self.delta16>.25:
            self.scene_id16+=1
        self._synth16(obs,t,viewport)
        if self.pilot16 is not None:
            self._recevoir_coach12(maintenant)
            self._coach13b(obs,t,maintenant,0.)
            try:
                action=self._live16(obs,t,viewport)
            except (SandboxError16,KeyError,ValueError,TypeError) as exc:
                self.raison15.append(str(exc) if isinstance(exc,Handoff16) else "invalid_policy")
                self.pilot16=None
                self.macro_prete=None
                self.programme_fin13b=0.
                held=obs.held or {}
                action=(Action("wait",{"duration_ms":50,"release_inputs":True},{"phase":"handoff16"})
                        if (held.get("keys") or held.get("buttons")) and "wait" in self.cap.outils else None)
            if action is not None:
                self.tour+=1
                self.dernier_temps=t
                self.statistiques["decisions"]+=1
                if action.meta.get("phase")=="autopilot16":
                    self.origin_auto16=t
                    self.statistiques["autopilot_decisions15"]+=1
                return self._commander10(action)
        result=AgentPhase14B._step10(self,obs,tools,maintenant)
        if self.scene_state16 in ("MENU","SHOP","GAME_OVER"):
            self.etat_semantique=self.scene_state16
        return result


Agent=AgentPhase16A
