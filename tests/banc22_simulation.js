// Test-only simulator of the Phase 22 offline games: seeded like gga/browser.py, 20 frames per second.
// Usage: node banc22_simulation.js <racine22> <jeu> <graine> <politique> <secondes> [racine20]
// Policies: inactif (no input), aleatoire (input noise on the 200 ms grid), competent (reads the game state).
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const [racine, jeu, graine, politique, secondes, racine20] = process.argv.slice(2);
function flux(depart) {
  let etat = depart >>> 0;
  return () => {
    etat = (etat + 0x6D2B79F5) >>> 0;
    let v = Math.imul(etat ^ (etat >>> 15), etat | 1);
    v ^= v + Math.imul(v ^ (v >>> 7), v | 61);
    return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
  };
}
Math.random = flux(Number(graine) & 0xFFFFFFFF);
const hasard = flux((Number(graine) ^ 0x5BD1E995) >>> 0);   // the noise policy never shifts the page's stream
const noyau = path.join(racine20 || path.join(racine, '..', 'jeux_banc20'), 'noyau20.js');
for (const f of [noyau, path.join(racine, jeu, 'jeu.js')]) vm.runInThisContext(fs.readFileSync(f, 'utf8'));
const N = globalThis.Noyau20;
const partie = new N.Partie(jeu);
const s = partie.s, def = partie.def;
const DT = 0.05;

// Input noise: one draw per decision, held until the next one.
const bruit = { tenues: [], souris: { x: 400, y: 250 } };
function auHasard(i, inp) {
  if (i % 4 === 0) {
    bruit.tenues = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].filter(() => hasard() < 0.3);
    if (hasard() < 0.5) bruit.souris = { x: hasard() * N.L, y: hasard() * N.H };
    if (hasard() < 0.35) inp.pressed.push(['Space', 'Enter', '1', '2', '3'][Math.floor(hasard() * 5)]);
    if (hasard() < 0.25) inp.clicks.push({ ...bruit.souris });
  }
  for (const k of bruit.tenues) inp.held.add(k);
  inp.mouse = { ...bruit.souris };
}

// Scripted test policies read the game state directly: they check the game can be progressed, nothing more.

// plateforme22: run right on a copy of the state, jumping after `saut` frames (never when negative).
function essai22(saut) {
  const c = structuredClone(s), x0 = c.j.x;
  let envol = false;
  for (let i = 0; i < (saut < 0 ? 20 : saut + 32); i++) {
    const inp = N.entree();
    inp.held.add('ArrowRight');
    if (i === saut) inp.pressed.push('Space');
    def.step(c, inp, DT);
    if (c.vies < s.vies || c.ecran !== 'jeu') return false;
    if (c.niveau > s.niveau) return true;
    if (saut >= 0 && i >= saut) {
      if (!c.j.sol) envol = true;
      else if (envol) return c.j.x > x0 + 16;
    }
  }
  return saut < 0 && c.j.x > x0 + 60;
}

function immobile22() {
  const c = structuredClone(s);
  for (let i = 0; i < 8; i++) def.step(c, N.entree(), DT);
  return c.vies === s.vies;
}

// salles22: first door on the way to each room through the open gates.
function portes22() {
  const premiere = new Map([[s.ici, null]]), file = [s.ici];
  while (file.length) {
    const i = file.shift();
    for (const [nom, p] of Object.entries(s.salles[i].portes)) {
      if (premiere.has(p.vers) || (p.verrou !== null && !s.verrous[p.verrou].ouvert)) continue;
      premiere.set(p.vers, premiere.get(i) || nom);
      file.push(p.vers);
    }
  }
  return premiere;
}

// salles22: shortest way to a point on a 10 px grid, around the pillars, the spikes and (optionally) the sparks.
function trajet22(but, prudent) {
  const P = 10, W = 81, H = 51, salle = s.salles[s.ici];
  const futurs = [];
  for (const t of salle.rondes) {
    const q = { ...t }, axe = t.horizontal ? 'x' : 'y';
    for (let k = 0; k <= 12; k++) {
      if (k % 2 === 0) futurs.push({ x: q.x, y: q.y });
      q[axe] += q.v * DT;
      if (q[axe] < q.a || q[axe] > q.b) {
        q[axe] = N.clamp(q[axe], q.a, q.b);
        q.v = -q.v;
      }
    }
  }
  // The fixed part of a room is computed once per room and gate state: walls, pillars and spikes, with two
  // pixels of clearance so that the sliding player never hangs on a corner of the path.
  const cle = `${s.etage}:${s.ici}:${s.verrous.map(v => +v.ouvert).join('')}`;
  if (memoire.cle !== cle) {
    const pique = (x, y) => salle.obstacles.some(o => o.pique
      && Math.hypot(Math.max(o.x - x, 0, x - o.x - o.w), Math.max(o.y - y, 0, y - o.y - o.h)) < 20);
    memoire.cle = cle;
    memoire.fixe = new Uint8Array(W * H);
    for (let k = 0; k < W * H; k++) {
      const x = (k % W) * P, y = Math.floor(k / W) * P;
      memoire.fixe[k] = [[-2, -2], [2, -2], [-2, 2], [2, 2]].every(([dx, dy]) => def.libre(s, x + dx, y + dy))
        && !pique(x, y);
    }
  }
  const menace = new Uint8Array(W * H);
  for (const q of prudent ? futurs : []) {
    for (let gx = Math.max(0, Math.ceil((q.x - 40) / P)); gx <= Math.min(W - 1, Math.floor((q.x + 40) / P)); gx++) {
      for (let gy = Math.max(0, Math.ceil((q.y - 40) / P)); gy <= Math.min(H - 1, Math.floor((q.y + 40) / P)); gy++) {
        if (Math.hypot(q.x - gx * P, q.y - gy * P) < 40) menace[gy * W + gx] = 1;
      }
    }
  }
  const vu = (gx, gy) => gx >= 0 && gy >= 0 && gx < W && gy < H && memoire.fixe[gy * W + gx] === 1
    && menace[gy * W + gx] === 0;
  const pere = new Map(), file = [];
  for (const gx of [Math.floor(s.x / P), Math.ceil(s.x / P)]) {
    for (const gy of [Math.floor(s.y / P), Math.ceil(s.y / P)]) {
      if (def.libre(s, gx * P, gy * P) && !pere.has(gy * W + gx)) { pere.set(gy * W + gx, -1); file.push([gx, gy]); }
    }
  }
  while (file.length) {
    const [gx, gy] = file.shift();
    if (Math.hypot(gx * P - but.x, gy * P - but.y) <= 8) {
      const points = [];
      for (let k = gy * W + gx; k >= 0; k = pere.get(k)) points.unshift({ x: (k % W) * P, y: Math.floor(k / W) * P });
      return points;
    }
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      const k = (gy + dy) * W + gx + dx;
      if (pere.has(k) || !vu(gx + dx, gy + dy) || (dx && dy && !(vu(gx + dx, gy) && vu(gx, gy + dy)))) continue;
      pere.set(k, gy * W + gx);
      file.push([gx + dx, gy + dy]);
    }
  }
  return null;
}

const memoire = { attente: 0, x: null, y: null, cle: null, fixe: null };
function agir(i, inp) {
  const appui = k => { inp.pressed.push(k); };
  const tenir = k => { inp.held.add(k); };
  const clic = (x, y) => { inp.clicks.push({ x, y }); inp.mouse = { x, y }; };
  const vers = (dx, dy, seuil) => {
    if (dx > seuil) tenir('ArrowRight'); else if (dx < -seuil) tenir('ArrowLeft');
    if (dy > seuil) tenir('ArrowDown'); else if (dy < -seuil) tenir('ArrowUp');
  };
  switch (jeu) {
    case 'plateforme22': {
      if (s.ecran !== 'jeu') { appui('Enter'); return; }
      if (s.pause > 0) return;
      if (essai22(-1)) { tenir('ArrowRight'); return; }
      // A hazard ahead: walk on while a later jump still clears it (the last one may leave from the very edge),
      // jump when only an immediate one does.
      const sauts = [], bloque = memoire.x === s.j.x;
      for (let d = 0; d <= 10; d++) if (essai22(d)) sauts.push(d);
      memoire.x = s.j.x;
      if (sauts.some(d => d > 0) && !(bloque && sauts[0] === 0)) { tenir('ArrowRight'); return; }
      if (sauts.length || memoire.attente > 60 || !immobile22()) {
        memoire.attente = 0;
        tenir('ArrowRight');
        appui('Space');
        return;
      }
      memoire.attente += 1;
      return;
    }
    case 'salles22': {
      if (s.ecran !== 'jeu') { appui('Space'); return; }
      const premiere = portes22(), salles = [...premiere.keys()];   // nearest rooms first
      const cible = salles.find(k => s.salles[k].inter && !s.salles[k].inter.actif)
        ?? salles.find(k => s.salles[k].sortie) ?? salles.find(k => !s.salles[k].vue);
      if (cible === undefined) return;
      const salle = s.salles[s.ici], nom = premiere.get(cible);
      let but = salle.inter && !salle.inter.actif ? salle.inter : salle.sortie;
      if (nom) {
        const [cx, cy] = { est: [760, 270], ouest: [40, 270], sud: [400, 470], nord: [400, 70] }[nom];
        const [ax, ay] = { est: [1, 0], ouest: [-1, 0], sud: [0, 1], nord: [0, -1] }[nom];
        but = { x: cx + 30 * ax, y: cy + 30 * ay };   // well past the doorway: the room changes on the way
      }
      let points = trajet22(but, true);
      if (!points) {
        const menace = salle.rondes.some(t => Math.hypot(t.x - s.x, t.y - s.y) < 60);
        points = menace ? trajet22(but, false) : null;
      }
      if (!points) return;
      const fige = memoire.x === s.x && memoire.y === s.y;
      const p = points[Math.min(points.length - 1, fige ? 0 : 2)];
      memoire.x = s.x;
      memoire.y = s.y;
      vers(p.x - s.x, p.y - s.y, fige ? 0.5 : 1.5);
      return;
    }
    case 'atelier22': {
      if (s.ecran !== 'jeu') { clic(400, 328); return; }
      const dedans = s.y >= 350;
      const possible = [3, 2, 1].find(k => def.recettes[k].besoin.every((b, r) => s.sac[r] >= b));
      const vide = s.cases.findIndex(c => !c);
      if (dedans && possible && vide >= 0) {
        const c = def.cases[vide];
        inp.mouse = { x: c.x + c.w / 2, y: c.y + c.h / 2 };
        appui(String(possible));
      }
      // Gather what the pockets still take, the scarce crystals first and unguarded nodes before guarded ones;
      // go home once a lens and a gear can be made, or when nothing is left to pick up.
      const prix = p => N.dist(p, s) * (p.type === 2 ? 0.5 : 1)
        + 4 * s.ennemis.reduce((a, e) => a + Math.max(0, 130 - N.dist(e, p)), 0);
      const utiles = s.noeuds.filter(p => s.sac[p.type] < 3).sort((a, b) => prix(a) - prix(b));
      const plein = s.sac[0] >= 2 && s.sac[1] >= 3 && s.sac[2] >= 2;
      const but = plein || (!utiles.length && possible) ? { x: s.x, y: 372 } : utiles[0];
      if (!but) return;
      // Among the nine moves, the one that ends nearest the goal while keeping clear of the creatures.
      let choix = [0, 0], cout = Infinity;
      const pas = Math.min(52, N.dist(s, but));
      for (const dx of [-1, 0, 1]) {
        for (const dy of [-1, 0, 1]) {
          const n = Math.hypot(dx, dy) || 1;
          const p = { x: N.clamp(s.x + dx / n * pas, 14, 786), y: N.clamp(s.y + dy / n * pas, 52, 408) };
          const peur = p.y >= 350 ? 0 : s.ennemis.reduce((a, e) => a + Math.max(0, 95 - N.dist(e, p)), 0);
          const c = N.dist(p, but) + 8 * peur;
          if (c < cout - 1e-9) { cout = c; choix = [dx, dy]; }
        }
      }
      if (N.dist(s, but) > 6) vers(choix[0], choix[1], 0.5);
      return;
    }
    default:
      throw new Error('jeu inconnu ' + jeu);
  }
}

// FNV-1a over the serialised state: a compact fingerprint of a level or of a whole run.
function empreinte() {
  const texte = JSON.stringify(s, (k, v) => (v instanceof Set ? [...v] : v instanceof Map ? [...v.entries()] : v));
  let h = 0x811C9DC5;
  for (let i = 0; i < texte.length; i++) h = Math.imul(h ^ texte.charCodeAt(i), 0x01000193) >>> 0;
  return h;
}

// salles22: the rooms of the first maze, and for every gate the two rooms it separates and its switch's room.
function plan22() {
  const grilles = s.verrous.map((v, i) => ({
    salles: s.salles.map((p, k) => k).filter(k => Object.values(s.salles[k].portes).some(q => q.verrou === i)),
    interrupteur: s.salles.findIndex(p => p.inter && p.inter.verrou === i) }));
  return { salles: s.salles.length, portes: s.salles.reduce((a, p) => a + Object.keys(p.portes).length, 0) / 2,
    sortie: s.salles.findIndex(p => p.sortie), grilles };
}

// The page draws every frame: a canvas context that accepts anything checks that drawing never throws.
const toile = new Proxy({}, {
  get: (o, k) => (k in o ? o[k] : () => {}),
  set: (o, k, v) => { o[k] = v; return true; },
});

const lectures = [], jalons = {};
let meilleur = null, niveau = null, plan = null, dessins = 0;
for (let i = 0; i < Math.round(Number(secondes) / DT); i++) {
  const inp = N.entree();
  if (politique === 'competent') agir(i, inp);
  else if (politique === 'aleatoire') auHasard(i, inp);
  else if (politique !== 'inactif') throw new Error('politique inconnue ' + politique);
  partie.pas(inp, DT);
  const r = partie.lire();
  if (r.state === 'playing' || r.state === 'terminal') {
    meilleur = meilleur === null ? r.value : Math.max(meilleur, r.value);
  }
  if (niveau === null && r.state === 'playing') {
    niveau = empreinte();
    if (jeu === 'salles22') plan = plan22();
  }
  if (i % 200 === 0) lectures.push(r.state);
  if (i % 5 === 0) {
    def.draw(toile, s, inp);
    dessins += 1;
  }
  if ((i + 1) % 600 === 0) jalons[(i + 1) / 20] = meilleur;
}
process.stdout.write(JSON.stringify({ jeu, graine: Number(graine), politique, meilleur, fin: partie.lire(),
  etats: lectures, jalons, niveau, plan, dessins, empreinte: empreinte() }));
