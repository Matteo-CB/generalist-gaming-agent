"""Verify the standalone Phase 24 source on the official relay and exact model tokenizer."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
from types import ModuleType
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from evaluation.bench_hf_rtx6000 import read_prompts, write_json
from notebooks.generer_phase24 import code24
from outils.valider_relais import mesurer_relais


def verifier_relais(source):
    from agent.phase21 import URL21
    from urllib.parse import urlparse

    class Serveur(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            corps=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            profond=corps['chat_template_kwargs']['enable_thinking']
            acteur=self.headers.get('X-GGA-Phase22-Role')=='actor'
            message={'content':'hold ArrowRight 250' if acteur else 'STATE: playing\nPLAN: Inspect the next route'}
            if profond:
                message['reasoning_content']='Check the image before choosing a control.'
            reponse=json.dumps({'choices':[{'message':message,'finish_reason':'stop'}]}).encode()
            self.send_response(200)
            self.send_header('Content-Length',str(len(reponse)))
            self.end_headers()
            self.wfile.write(reponse)

    with ThreadingHTTPServer(('127.0.0.1',urlparse(URL21).port),Serveur) as serveur:
        fil=threading.Thread(target=serveur.serve_forever,daemon=True)
        fil.start()
        try:
            bilan=mesurer_relais(candidat=True,code_agent=source)
        finally:
            serveur.shutdown()
    return bilan


def messages_budget(source):
    m=ModuleType('preuve24')
    sys.modules[m.__name__]=m
    exec(compile(source,'phase24-agent.py','exec'),m.__dict__)
    a=m.Agent()
    a.jeu_t=0.
    a.avec_souris=True
    a.directions=['ArrowLeft','ArrowRight','ArrowUp','ArrowDown']
    a.memoire.lecture(0.,'0')
    a.memoire.apprendre('Gain comes from collecting visible resources before spending them.')
    a.memoire.cause(0.,'Stayed exposed while the nearby moving object approached')
    a.memoire.proposer('aim 300 500; tap Space => pickup',0.,'move 300 500; tap Space')
    a.plan='Inspect the nearest visible path. Gather resources and try the safe route when it opens.'
    image=Image.new('RGB',(1024,1024),(25,69,117))
    cache=io.BytesIO()
    image.save(cache,'JPEG')
    jpeg=cache.getvalue()
    info={'description':'Find the exit and gather resources. Earn points by progressing through the area.',
          'controls':'Move: ArrowLeft, ArrowRight, ArrowUp and ArrowDown. Use the mouse to aim or click. Enter interacts.'}
    for t in (0.,.2,.4,.6,.8,1.,1.2,1.4,1.6,1.8,2.):
        messages=a._inputs24(image,info,t,1,True)
        yield 'acteur',False,56,messages
        a.bloc24.applique('hold ArrowLeft+Mouse 300 510 260')
    for raison,temps,profond,budget in (('demarrage',10.,True,480),('stagnation',31.,True,480),
                                        ('mort',182.,True,480),('veille',240.,False,160)):
        a.images.clear()
        a.images.extend(((temps-4.,jpeg),(temps-1.6,jpeg),(temps-.8,jpeg),(temps-.2,jpeg),(temps,jpeg)))
        a.rappel24.extend(((temps-20.,jpeg),(temps,jpeg)))
        if raison=='mort':
            a.autopsie=temps
            a.vues_autopsie=tuple(a.images)
        yield raison,profond,budget,a._coacher_messages24(info,temps,raison)


def mesurer_jetons(source,modele,*,requetes=messages_budget):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    cfg=json.loads((modele/'preprocessor_config.json').read_bytes())
    facteur=cfg['patch_size']*cfg['merge_size']
    mini,maxi=(cfg['size'][k] for k in ('shortest_edge','longest_edge'))
    enc=Tokenizer.from_file(str(modele/'tokenizer.json'))
    jinja=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    def erreur(message):
        raise ValueError(message)
    jinja.globals.update(raise_exception=erreur)
    template=jinja.from_string((modele/'chat_template.jinja').read_text(encoding='utf-8'))

    def image_tokens(w,h):
        ww,hh=round(w/facteur)*facteur,round(h/facteur)*facteur
        if ww*hh>maxi:
            beta=math.sqrt(w*h/maxi)
            ww,hh=(max(facteur,math.floor(x/beta/facteur)*facteur) for x in (w,h))
        elif ww*hh<mini:
            beta=math.sqrt(mini/(w*h))
            ww,hh=(math.ceil(x*beta/facteur)*facteur for x in (w,h))
        return (ww//facteur)*(hh//facteur)

    stats=[]
    for role,thinking,budget,msgs in requetes(source):
        messages=read_prompts(msgs)
        images=[image_tokens(*p['size']) for msg in messages for p in msg['content'] if p['type']=='image']
        texte=template.render(messages=messages,add_generation_prompt=True,enable_thinking=thinking,add_vision_id=False)
        assert texte.count('<|image_pad|>')==len(images)
        jetons_texte=len(enc.encode(texte,add_special_tokens=False).ids)-len(images)
        total=jetons_texte+sum(images)+budget
        stats.append({'role':role,'images':images,'texte':jetons_texte,'sortie_max':budget,'total':total,
                      'marge_a20':8192-total,'marge_a24':16384-total})
    return {'appels':stats,'marge_a20_min':min(x['marge_a20'] for x in stats),
            'marge_a24_min':min(x['marge_a24'] for x in stats),
            'acteur_median':median(x['total'] for x in stats if x['role'].strip() in {'actor','acteur'})}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dossier',type=Path)
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--mini-only',action='store_true')
    p.add_argument('--final',action='store_true')
    args=p.parse_args()
    args.dossier.mkdir(exist_ok=True,parents=True)
    variantes=(('24-final',False),) if args.final else (('24-strat',False),('24-multi',True))
    for variante,multi in variantes:
        source=code24(memoire_visuelle_blocs=multi,final=args.final)
        rapport={'sha256_agent':hashlib.sha256(source.encode()).hexdigest(),
                 'jetons':mesurer_jetons(source,args.tokenizer)}
        if not args.mini_only:
            rapport['relais']=verifier_relais(source)
        write_json(args.dossier/f'{variante}-validation.json',rapport)
        if not args.mini_only:
            assert rapport['relais']['ok'] and rapport['relais']['parties_reconnues']==32
            assert not rapport['relais']['compteurs_acteur'].get('exceptions21')
        assert rapport['jetons']['marge_a20_min']>=4000
        print(variante,rapport['jetons']['marge_a20_min'],flush=True)


if __name__=='__main__':
    main()
