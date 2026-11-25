"""Campagne vectorisée JAXtari, quatre apprentissages et familles réservées."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import jaxtari
import numpy as np
import optax


CANON = (0, 1, 2, 5, 4, 3)  # attente, feu, haut, bas, gauche, droite
DIM = 14 * 12 * 3
LATENT = 32


def filtre_rgb(rgb):
    reduit = jax.image.resize(rgb.astype(jnp.float32) / 255., (14, 12, 3), "linear", antialias=True)
    return reduit.ravel()


def creer(nom):
    env = jaxtari.make(nom)
    actions = tuple(map(int, env.ACTION_SET))
    correspondance = (0, 1, 3, 4, -1, -1) if nom == "pong" else CANON
    masque = jnp.array([c in actions for c in correspondance])
    indices = jnp.array([actions.index(c) if c in actions else 0 for c in correspondance])
    v_reset = jax.vmap(lambda k: env.reset(k)[1])
    v_image = jax.vmap(lambda s: filtre_rgb(env.render(s)))
    v_act = jax.vmap(lambda e, a: env.step(e, indices[a])[1:4])

    def agir(etat, action):
        def repeter(i, cumul):
            e, r, fin = cumul
            suivant, gain, termine = v_act(e, action)
            e = choisir_arbre(fin, e, suivant)
            return e, r + jnp.where(fin, 0., gain), fin | termine
        z = jnp.zeros(action.shape)
        return jax.lax.fori_loop(0, 4, repeter, (etat, z, z.astype(bool)))

    return v_reset, v_image, agir, masque


def choisir_arbre(masque, a, b):
    return jax.tree.map(lambda x, y: jnp.where(masque.reshape(masque.shape + (1,) * (x.ndim - 1)), x, y), a, b)


def initialiser(cle):
    cles = jax.random.split(cle, 4)
    return {"image": jax.random.normal(cles[0], (DIM+7, LATENT)) / np.sqrt(DIM+7),
            "memoire": jax.random.normal(cles[1], (LATENT,LATENT)) * .022,
            "biais": jnp.zeros(LATENT), "acteur": jax.random.normal(cles[2], (LATENT,6)) * .03,
            "valeur": jax.random.normal(cles[3], (LATENT,)) * .03}


def politique(p, vue, act, rec, h, masque):
    contexte = jnp.concatenate((vue - .25, jax.nn.one_hot(act, 6), jnp.clip(rec, -1, 1)[:, None]), axis=-1)
    h = jnp.tanh(contexte @ p["image"] + h @ p["memoire"] + p["biais"])
    return jnp.where(masque, h @ p["acteur"], -1e6), h @ p["valeur"], h


def expert_pong(etat):
    cible = jnp.where(etat.ball_vel_x > 0., etat.ball_y + 5 * etat.ball_vel_y, etat.ball_y)
    delta = cible - etat.player_y
    return jnp.where(delta < -3, 2, jnp.where(delta > 3, 3, 0)).astype(jnp.int32)


def entrainer(env, protocole, bras, base=None, journal=None):
    reset, image, action_env, masque = env
    n, hor = protocole["environnements_vectorises"], protocole["horizon_rollout"]
    tours = protocole["budget_decisions_par_bras"] // (n*hor)
    graine = jax.random.key(protocole["graines_apprentissage"][0])
    cle, k = jax.random.split(graine)
    etat = reset(jax.random.split(k,n))
    zero = jnp.zeros((n,LATENT))
    # Les trois états temporaux sont remis à zéro au changement d'épisode.
    boucle = (etat, image(etat), jnp.zeros(n,jnp.int32), jnp.zeros(n), zero, zero, cle)
    p = initialiser(jax.random.fold_in(cle,19))
    optim = optax.chain(optax.clip_by_global_norm(.6), optax.adam(.0007))
    opt = optim.init(p)

    def logits(p, vue, prec, rew, h, g):
        l,v,h = politique(p,vue,prec,rew,h,masque)
        if base is not None:
            lg,_,g = politique(base,vue,prec,rew,g,masque)
            l = jnp.where(masque, lg + .55*l, -1e6)
        return l,v,h,g

    @jax.jit
    def collecte(p, etat_initial, proportion, iteration):
        def pas(carry, _):
            e,o,prec,reward,h,g,key = carry
            key, k_action, k_expert, k_reset = jax.random.split(key,4)
            l,v,hn,gn = logits(p,o,prec,reward,h,g)
            tire = jax.random.categorical(k_action,l).astype(jnp.int32)
            prof = expert_pong(e)
            if bras=="dagger":
                tire = jnp.where(jax.random.uniform(k_expert,(n,)) < proportion, prof, tire)
            if bras=="distillation":
                # Le contexte observe des séquences allant d'une stratégie aléatoire vers l'expert.
                tirages = jax.random.categorical(k_action,jnp.where(masque,0.,-1e6),shape=(n,)).astype(jnp.int32)
                phases = jnp.clip((iteration / max(1,tours-1)) + jnp.linspace(-.2,.2,n),0.,1.)
                tire = jnp.where(jax.random.uniform(k_expert,(n,)) < phases,prof,tirages)
            attendu = prof if bras=="dagger" else tire
            suivant,r,done = action_env(e,tire)
            suivant = choisir_arbre(done,reset(jax.random.split(k_reset,n)),suivant)
            info = (o,prec,reward,done,tire,attendu,jax.nn.log_softmax(l),v,r)
            retour = (suivant,image(suivant),jnp.where(done,0,tire),jnp.where(done,0.,r),
                      jnp.where(done[:,None],0.,hn),jnp.where(done[:,None],0.,gn),key)
            return retour, info
        return jax.lax.scan(pas,etat_initial,None,length=hor)

    @jax.jit
    def mettre_a_jour(p,opt,avant,apres,data):
        images,prev,rewards,fins,a,label,log_old,valeurs,retours = data
        _, vnext, _, _ = logits(p,*apres[1:6])
        def gae(carry, entree):
            av,vf = carry
            r,v,d = entree
            suite = 1. - d.astype(r.dtype)
            adv = r + .99 * vf * suite - v + .99 * .94 * suite * av
            return (adv,v),adv
        _, av = jax.lax.scan(gae,(jnp.zeros_like(vnext),vnext),(retours,valeurs,fins),reverse=True)
        cibles = av + valeurs
        av = (av - av.mean()) / (av.std() + 1e-5)

        def perte(p):
            def relecture(carry, obs):
                h,g=carry
                o,pre,rew,d=obs
                l,v,hn,gn=logits(p,o,pre,rew,h,g)
                return (jnp.where(d[:,None],0.,hn),jnp.where(d[:,None],0.,gn)), (l,v)
            _,(l,v) = jax.lax.scan(relecture,avant[4:6],(images,prev,rewards,fins))
            logp = jax.nn.log_softmax(l)
            def reco(z, k):
                return jnp.take_along_axis(z,k[...,None],axis=-1)[...,0]
            if bras in {"dagger","distillation"}:
                return -reco(logp,label).mean()
            r = jnp.exp(reco(logp,a)-reco(log_old,a))
            loss = -jnp.minimum(r*av,jnp.clip(r,.8,1.2)*av).mean()
            entropie = -jnp.sum(jnp.exp(logp)*logp,axis=-1).mean()
            return loss + .36 * jnp.mean((v-cibles)**2) - .012*entropie
        def epoch(carry,_):
            pp,ss=carry
            loss,gr=jax.value_and_grad(perte)(pp)
            updates,ss=optim.update(gr,ss,pp)
            return (optax.apply_updates(pp,updates),ss),loss
        return jax.lax.scan(epoch,(p,opt),None,length=3)

    tic = perf_counter()
    courbe=[]
    for i in range(tours):
        suite, donnees = collecte(p,boucle,max(.08,.6-i/tours),i)
        (p,opt),loss = mettre_a_jour(p,opt,boucle,suite,donnees)
        boucle = suite
        if journal is not None:
            images, precedentes, recompenses, _, actions, *_ = donnees
            pixels = np.asarray(jnp.round(images * 255), dtype=np.uint8)
            journal.append((pixels, np.asarray(precedentes), np.asarray(recompenses), np.asarray(actions)))
        if i % 8 == 0 or i+1 == tours:
            mesures={"transitions":(i+1)*n*hor,"gain_moyen_rollout":float(donnees[-1].sum(axis=0).mean()),
                     "perte":float(loss[-1]),"temps_s":perf_counter()-tic}
            print(bras,mesures,flush=True)
            courbe.append(mesures)
    return p,courbe


def distiller_trajectoires(journal, masque, graine):
    """Imite les décisions successives du PPO en conservant le contexte par trajectoire."""
    modele = initialiser(jax.random.key(graine))
    optim = optax.chain(optax.clip_by_global_norm(.6), optax.adam(.0007))
    opt = optim.init(modele)
    memoire = jnp.zeros((journal[0][0].shape[1], LATENT))

    @jax.jit
    def mettre_a_jour(p, opt, h, donnees):
        images, precedentes, recompenses, actions = donnees

        def perte(p):
            def predire(h, entree):
                pixels, prec, rec = entree
                scores, _, h = politique(p, pixels.astype(jnp.float32) / 255, prec, rec, h, masque)
                return h, jax.nn.log_softmax(scores)
            h_fin, logp = jax.lax.scan(predire, h, (images, precedentes, recompenses))
            accord = jnp.take_along_axis(logp, actions[..., None], axis=-1)
            return -accord.mean(), h_fin

        (valeur, h), gradients = jax.value_and_grad(perte, has_aux=True)(p)
        updates, opt = optim.update(gradients, opt, p)
        return optax.apply_updates(p, updates), opt, h, valeur

    chronologie = []
    debut = perf_counter()
    for i, donnees in enumerate(journal):
        modele, opt, memoire, perte = mettre_a_jour(modele, opt, memoire, donnees)
        if i % 8 == 0 or i + 1 == len(journal):
            chronologie.append({"transitions": (i + 1) * int(np.prod(donnees[-1].shape)),
                                 "perte": float(perte), "temps_s": perf_counter() - debut})
    return modele, chronologie


def evaluer(env, p, bras, graines, budget, base=None, *, episodes=1, conserver=False):
    reset,image,agir,masque = env
    n = len(graines)
    key = jax.random.key(8209)
    e = reset(jnp.stack([jax.random.key(g) for g in graines]))
    zero = jnp.zeros((n,LATENT))
    def jouer(carry,_):
        e,h,g,prec,rew,total,stop,ks = carry
        ks,k=jax.random.split(ks)
        h_avant, g_avant = h, g
        if bras=="hasard":
            l=jnp.where(masque, jnp.zeros((n,6)), -1e6)
        else:
            o=image(e)
            l,_,h=politique(p,o,prec,rew,h,masque)
            if base is not None:
                lb,_,g=politique(base,o,prec,rew,g,masque)
                l=jnp.where(masque,lb+.55*l,-1e6)
        a=jax.random.categorical(k,l).astype(jnp.int32)
        suivant,r,fin=agir(e,a)
        e = choisir_arbre(stop, e, suivant)
        h = jnp.where(stop[:, None], h_avant, h)
        g = jnp.where(stop[:, None], g_avant, g)
        return (e,h,g,jnp.where(stop,prec,a),jnp.where(stop,rew,r),
                total+jnp.where(stop,0.,r),stop|fin,ks),None
    h, g = zero, zero
    par_episode = []
    executer = jax.jit(lambda x: jax.lax.scan(jouer,x,None,length=budget))
    for i in range(episodes):
        if i:
            e = reset(jnp.stack([jax.random.fold_in(jax.random.key(graine), i) for graine in graines]))
        init=(e,h,g,jnp.zeros(n,jnp.int32),jnp.zeros(n),jnp.zeros(n),jnp.zeros(n,bool),key)
        dernier,_=executer(init)
        par_episode.append(np.asarray(dernier[5]).tolist())
        if conserver:
            h, g = dernier[1:3]
    return par_episode[0] if episodes == 1 else par_episode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--protocole",type=Path,default=Path(__file__).with_name("protocole_phase9_jaxtari.json"))
    p.add_argument("--bras",nargs="+",choices=("hasard","dagger","ppo","residu","distillation"),
                   default=["hasard","dagger","ppo","residu","distillation"])
    a=p.parse_args()
    protocole=json.loads(a.protocole.read_text(encoding="utf-8-sig"))
    corps={"protocole":protocole,"versions":{n:version(n) for n in ("jaxtari","jax","optax")},
           "materiel":str(jax.devices()),"variantes":{}}
    poids={}
    entrainement, = protocole["apprentissage"]
    environnements={nom:creer(nom) for nom in dict.fromkeys((entrainement, *protocole["validation"]))}
    if "residu" in a.bras and "dagger" not in a.bras:
        p.error("Le résidu exige la référence DAgger gelée du même lot.")
    for bras in a.bras:
        base=poids.get("dagger") if bras=="residu" else None
        if bras=="residu" and base is None:
            p.error("DAgger précède le résidu.")
        pol,courbe=(None,[]) if bras=="hasard" else entrainer(environnements[entrainement],protocole,bras,base)
        poids[bras]=pol
        scores={}
        for nom in protocole["validation"]:
            env = environnements[nom]
            scores[nom]=evaluer(env,pol,bras,protocole["graines_validation"],protocole["evaluation_decisions"],base)
            print(bras,nom,scores[nom],flush=True)
        corps["variantes"][bras]={"courbe":courbe,"scores":scores}
        a.sortie.write_text(json.dumps(corps,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
