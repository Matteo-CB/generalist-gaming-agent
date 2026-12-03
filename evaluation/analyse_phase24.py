"""Read Phase 24 engine evidence and evaluate the predeclared promotion criteria."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles

from agent.phase24 import champs24
from evaluation.analyser22 import analyser, jsonl
from evaluation.banc_elargi22 import comparer22
from evaluation.bench_hf_rtx6000 import write_json


def fumee(dossier):
    boot=json.loads((dossier/'boot.json').read_bytes())
    duel=json.loads((dossier/'duel.json').read_bytes())
    appels=list(jsonl(dossier/'calls.jsonl'))
    acteurs=[a for a in appels if a['role']=='actor']
    profonds=[a for a in appels if a.get('thinking') and a['role']=='coach']
    python_oom='out of memory' in (dossier/'sglang.log').read_text(encoding='utf-8',errors='replace').lower()
    vram=max(v['used_mib']/1024 for v in jsonl(dossier/'gpu.jsonl'))
    temps=[a['latency_ms'] for a in acteurs if a.get('http_status')==200]
    temps_par_bras={
        b:[a['latency_ms'] for a in acteurs if a.get('http_status')==200 and a['episode'].split('/')[0]==b]
        for b in duel['arms']
    }
    replis=sum(a.get('http_status')!=200 for a in appels)
    champs=sum(bool(champs24(a.get('reply',''))) for a in profonds)
    pensee=sum(bool(a.get('reasoning_present')) for a in profonds)
    refus=sum(e['refus_sdk'] for e in duel['episodes'])
    erreurs=sum(e['exceptions'] for e in duel['episodes'])
    vides=sum(not a.get('reply','').strip() for a in acteurs)
    p50=median(temps) if temps else None
    bornes={
        'sante':boot.get('health')==200,
        'episodes':len(duel['episodes'])==2*len(duel['arms']) and all(e['rendu']['game_s']==120 for e in duel['episodes']),
        'vram':vram<=92. and not python_oom,
        'latence':bool(temps_par_bras.get('24-strat',temps)) and
                  median(temps_par_bras.get('24-strat',temps))<=280.,
        'profondeur':len(profonds)>0 and champs==len(profonds) and pensee==len(profonds),
        'controle':not any((replis,refus,erreurs,vides)),
    }
    return {'ok':all(bornes.values()),'seuils':bornes,'boot_s':boot['total_ready_s'],
            'vram_pic_gio':vram,'oom':python_oom,'acteur_p50_ms':p50,
            'acteur_p95_ms':quantiles(temps,n=20,method='inclusive')[-1] if len(temps)>1 else None,
            'appels_acteur':len(acteurs),'vides_acteur':vides,'refus':refus,'erreurs':erreurs,
            'transport_erreurs':replis,'appels_profonds':len(profonds),'raisonnements':pensee,
            'reponses_profondes_exploitables':champs,
            'latences_acteur_ms_par_bras':{k:{'p50':median(v),'p95':quantiles(v,n=20,method='inclusive')[-1]}
                                         for k,v in temps_par_bras.items() if len(v)>1}}


def campagne(dossier):
    synthese=analyser(dossier)
    duel=json.loads((dossier/'duel.json').read_bytes())
    bras=duel['arms']
    if '24-final' not in bras:
        return synthese
    plan=duel['plan']
    eps=[e for e in duel['episodes'] if not e.get('endurance')]
    final=synthese['banc']['agregats']['24-final']
    hors_menus=synthese['banc_hors_menus']['agregats']['24-final']
    mesures=synthese['mesures']['24-final']
    comparaisons={r:comparer22(eps,r,'24-final',plan) for r in ('21-base','23-final')}
    comparaisons_hors_menu={r:comparer22(eps,r,'24-final',[p for p in plan if p[0]!='menus20'])
                            for r in comparaisons}
    par_jeu=final['par_jeu']
    scores={g:None if g not in par_jeu else par_jeu[g]['moyenne'] for g in
            ('atelier22','inverse20','donjon20','tir20','salles22')}
    complet=(len(plan)==36 and len({p[1] for p in plan})==4 and len(eps)==108
             and all(v['complet'] for v in synthese['banc']['agregats'].values()))
    conditions={'plan_complet':complet,'score_global':(final['M_core'] or 0.)>=.10,
                'score_hors_menus':(hors_menus['M_core'] or 0.)>=.085,
                'significatif':all(x['ic95'] and x['ic95'][0]>0 for x in comparaisons.values()),
                'majorite_paires':all(v['gagnees']>18 for v in comparaisons.values()),
                'genres':(all((scores[g] or 0)>v for g,v in (('atelier22',.04),('inverse20',.05),('salles22',.03)))
                          and (scores['donjon20'] or 0)>=.10 and (scores['tir20'] or 0)>=.18),
                'latences':(mesures['acteur_ms_p50'] or float('inf'))<=280. and
                           (mesures['acteur_ms_p95'] or float('inf'))<=450.,
                'mecanique':not any((mesures['sdk_refus'],mesures['exceptions_recuperees'],mesures['reponse_vide'],
                                      mesures['strategie_profonde']['fuites_think']))
                            and (mesures['commandes_valides'] or 0)>.99}
    synthese['promotion']={'ok':all(conditions.values()),'conditions':conditions,
                           'apparie':comparaisons,'apparie_hors_menus':comparaisons_hors_menu}
    return synthese


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dossier',type=Path)
    parser.add_argument('--fumee',action='store_true')
    args=parser.parse_args()
    rapport=(fumee if args.fumee else campagne)(args.dossier)
    write_json(args.dossier/('fumee.json' if args.fumee else 'analyse.json'),rapport)
    print(json.dumps(rapport if args.fumee else rapport.get('promotion',rapport['banc']),ensure_ascii=False))
