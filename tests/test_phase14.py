import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("gga.protocol")

from agent.phase14 import evenements_sse14, plan_partiel14, trail_ttc14, trajectoires14
from evaluation.phase14_architecte import chemin_grille14, lire_programme14
from evaluation.phase14_banc import DUREES14, comparer14
from outils.tracer_html import tracer_html, vignette14


def test_sse_only_dispatches_a_complete_plan_array():
    assert plan_partiel14('{"plan":["ArrowRight]","h500,') is None
    assert plan_partiel14('{"plan": ["ArrowRight","h500,500"]')==["ArrowRight","h500,500"]
    assert plan_partiel14('{"see":"x","plan":["wait"]}') is None
    assert plan_partiel14('{"plan":[null]') is None
    e=list(evenements_sse14([b': keepalive\n',b'data: {"choices":\n',b'data: []}\n',b'\n',
                             b'data: [DONE]\n',b'\n']))
    assert e==[{"choices":[]}]


def test_trails_preserve_still_frame():
    im=Image.new("RGB",(640,400),(40,40,40))
    raw=io.BytesIO()
    im.save(raw,format="JPEG")
    cadre=raw.getvalue()
    assert np.array_equal(trail_ttc14(im.copy(),(cadre,cadre),cadre),im)
    frames=[]
    for x in (20,25,30):
        pixels=np.zeros((80,128),dtype=np.uint8)
        pixels[26:38,x:x+12]=255
        frames.append(pixels)
    assert 0<len(trajectoires14(frames))<=6


def test_tracer_escapes_logs_and_embeds_actual_jpeg(tmp_path):
    raw=io.BytesIO()
    Image.new("RGB",(100,50)).save(raw,format="JPEG")
    p=tmp_path/"trace.html"
    tracer_html([{"frame":vignette14(raw.getvalue()),"see":"<script>alert(1)</script>"}],p)
    text=p.read_text(encoding="utf8")
    assert "data:image/jpeg;base64," in text
    assert "<script>" not in text and "&lt;script&gt;" in text


def test_cavebots_duration_and_excluding_offline():
    jeux=tuple(DUREES14)
    ep=[{"bras":"13c","jeu":j,"graine":g,"budget_s":t,"dernier_t_s":t-.2,
        "score_local":{"normalized_bounds":[score,score]}}
        for j,t in DUREES14.items() for g in (18997,61073)
        for score in [1 if j=="off_line" else 0]]
    r=comparer14(ep,jeux=jeux,bras=("13c",))
    assert DUREES14["cavebots"]==210
    assert r["moyenne_4_jeux"]["bornes"]["13c"]==[.25,.25]
    assert r["moyenne_3_jeux_hors_offline"]["bornes"]["13c"]==[0,0]
    next(e for e in ep if e["jeu"]=="cavebots")["dernier_t_s"]=90
    assert not comparer14(ep,jeux=jeux,bras=("13c",))["complet"]


def test_bfs_uses_only_free_cells_and_model_output_is_not_executed():
    mur=np.array([[0,1,0],[0,0,0]],dtype=bool)
    assert chemin_grille14(mur,(0,0),(2,0))==[1,3,3,0]
    assert chemin_grille14(mur,(0,0),(1,0)) is None
    with pytest.raises(ValueError):
        lire_programme14("import os\ndef step(frame_rgb, state): return os.getcwd()", "reflex")
    forme="def step(frame_rgb,state): return reflex(frame_rgb,state,[1,2,3],[4,5,6],['w','s','a','d'],40)"
    assert lire_programme14(forme,"reflex")[-1]==40


def test_tracer_notebook_imports_without_running_cli():
    from notebooks.generer_phase14 import corps_banc14

    corps=corps_banc14((("outils/tracer_html.py",()),))
    espace={"__name__":"__main__"}
    exec(compile(corps,"traceur-cell.py","exec"),espace)
    assert callable(espace["tracer_html"])


def test_legacy_agent_without_action_history_can_be_instrumented():
    from types import SimpleNamespace

    from gga.protocol import Action
    from evaluation.phase14_banc import INSTRUMENTATION14

    class AgentAncien:
        def step(self, obs, tools):
            return Action("wait",{"duration_ms":50},{"banc_phase13":{}})

    ob={"Agent":AgentAncien,"Action":Action}
    exec(compile(INSTRUMENTATION14,"instrumentation.py","exec"),ob)
    assert ob["Agent"]().step(SimpleNamespace(),[]).tool=="wait"
