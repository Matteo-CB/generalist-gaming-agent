"""Mesure Gemma et le contrôleur combiné en temps réel sur des scènes originales."""

from random import Random
from time import perf_counter, sleep


def main_roles_gpu():
    W, H, dt = 360, 240, .18
    coach = CoachVisuel(Path(os.environ["GGA_MODELE"]))
    base = capacites_phase8(phase8_minimale(AgentPhase6), fabrique_revelation=GrilleAvecMarquage)
    variantes = {
        "d3344db": candidat_partage_phase9(base, segmentation="historique", methode_roles="historique"),
        "probabiliste": candidat_partage_phase9(base, segmentation="historique", superviseur=False),
        "gemma_semantique": candidat_partage_phase9(base, segmentation="historique"),
    }
    sortie = Path("/kaggle/working/phase9-roles-gpu.json")
    preuves = {"gpu": coach.torch.cuda.get_device_name(), "cadence_s": dt, "episodes": []}
    for k, graine in enumerate((9751, 9767, 9811)):
        ordre = tuple(variantes)[::(-1 if k % 2 else 1)]
        for nom in ordre:
            rng = Random(graine)
            acteur = variantes[nom](coach=coach)
            x, y = .24, rng.uniform(.32, .74)
            cible = (0.76, 0.32)
            observation, phases, mesures = {}, Counter(), []
            progres = meilleur = 1.
            preuves_roles = Counter()
            debut = perf_counter()
            for i in range(66):
                cible = (.68 + .085 * np.sin(i*.18), .49 + .19 * np.cos(i*.095))
                image = Image.new("RGB",(W,H),"#242430")
                d = ImageDraw.Draw(image)
                def coord(q):
                    return q[0]*W,q[1]*H
                px, py = coord((x,y))
                tx, ty = coord(cible)
                d.ellipse((px-11,py-11,px+11,py+11),fill="#76affe")
                d.polygon([(tx-9,ty),(tx,ty-8),(tx+9,ty),(tx,ty+8)],fill="#ff49c1")
                for point,teinte in (((.72,.72),"#ffeb4a"),((.38,.17),"#84e34d"),((.72,.18),"#fff2a0")):
                    cx,cy=coord(point)
                    d.rectangle((cx-14,cy-14,cx+14,cy+14),fill=teinte)
                b=io.BytesIO()
                image.save(b,format="JPEG",quality=80)
                tic=perf_counter()
                a=acteur.step(Observation(b.getvalue(), i*dt, info={
                    "width": W, "height": H,
                    "description":"Guide the blue circle to the moving magenta diamond. The yellow and green squares are decorative.",
                    "controls":"Use the arrow keys to steer. Wait to remain idle."},last_action=observation),[])
                mesures.append(1000*(perf_counter()-tic))
                phases[a.meta.get("phase",a.tool)] += 1
                observation={"ok": True,"tool": a.tool}
                sx,sy=VECTEURS.get(a.params.get("key"),(0,0)) if a.tool=="press_key" else (0,0)
                x,y=np.clip(x+.037*sx,.08,.92),np.clip(y+.037*sy,.08,.92)
                progres=float(np.linalg.norm(np.array((x,y))-cible))
                meilleur=min(meilleur,progres)
                etat=acteur.etat_partage
                for role, coordonnees in (("J",(x,y)),("O",cible)):
                    p=etat.suivi.pistes.get(etat.roles_conseilles.get(role))
                    if p is not None and i*dt <= etat.conseil_jusqua:
                        preuves_roles[role+"_cadres"]+=1
                        preuves_roles[role+"_corrects"]+=hypot(p.objet.x-coordonnees[0],p.objet.y-coordonnees[1]) < .085
                sleep(max(0.,debut+(i+1)*dt-perf_counter()))
            acteur.executant.shutdown(wait=True,cancel_futures=True)
            resultat={"acteur":nom,"graine":graine,"distance_min":meilleur,"distance_fin":progres,"phases":dict(phases),
                      "couverture":dict(acteur.etat_partage.couverture),"conseils":dict(preuves_roles),
                      "latence_ms":np.quantile(mesures,(.5,.95,.99)).tolist()}
            preuves["episodes"].append(resultat)
            preuves["pic_vram_gio"]=coach.torch.cuda.max_memory_reserved()/1024**3
            sortie.write_text(json.dumps(preuves,indent=2)+"\n")
            print(resultat,flush=True)


main_roles_gpu()
