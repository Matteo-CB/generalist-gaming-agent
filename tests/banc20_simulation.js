// Test-only simulator of the Phase 20 offline games: seeded like gga/browser.py, 20 frames per second.
// Usage: node banc20_simulation.js <racine> <jeu> <graine> <politique> <secondes>
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const [racine, jeu, graine, politique, secondes] = process.argv.slice(2);
let etat = (Number(graine) & 0xFFFFFFFF) >>> 0;
Math.random = () => {
  etat = (etat + 0x6D2B79F5) >>> 0;
  let v = Math.imul(etat ^ (etat >>> 15), etat | 1);
  v ^= v + Math.imul(v ^ (v >>> 7), v | 61);
  return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
};
for (const f of ['noyau20.js', path.join(jeu, 'jeu.js')]) vm.runInThisContext(fs.readFileSync(path.join(racine, f), 'utf8'));
const N = globalThis.Noyau20;
const partie = new N.Partie(jeu);
const s = partie.s;
const DT = 0.05;

// Scripted test policies read the game state directly: they check the game can be progressed, nothing more.
function versCase(dx, dy) {
  return dx > 0 ? 'ArrowRight' : dx < 0 ? 'ArrowLeft' : dy > 0 ? 'ArrowDown' : 'ArrowUp';
}

function bfsGrille(W, H, bloque, depart, but) {
  const k = (x, y) => y * W + x;
  const pere = new Map([[k(...depart), null]]);
  const file = [depart];
  while (file.length) {
    const [x, y] = file.shift();
    if (k(x, y) === but) break;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const nx = x + dx, ny = y + dy, j = k(nx, ny);
      if (nx < 0 || ny < 0 || nx >= W || ny >= H || pere.has(j) || (bloque(j) && j !== but)) continue;
      pere.set(j, k(x, y));
      file.push([nx, ny]);
    }
  }
  if (!pere.has(but)) return null;
  let j = but;
  while (pere.get(j) !== k(...depart) && pere.get(j) !== null) j = pere.get(j);
  return [j % W - depart[0], Math.floor(j / W) - depart[1]];
}

function sokoban(s) {
  const W = 11, D = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  const cleEtat = (j, c) => j + '|' + c.slice().sort((a, b) => a - b).join(',');
  const debut = { j: s.joueur, c: s.caisses.slice(), chemin: [] };
  const vu = new Set([cleEtat(debut.j, debut.c)]);
  const file = [debut];
  while (file.length && vu.size < 40000) {
    const e = file.shift();
    if (e.c.every(k => s.cibles.includes(k))) return e.chemin;
    for (const [dx, dy] of D) {
      const x = e.j % W, y = Math.floor(e.j / W), a = (y + dy) * W + x + dx, b = (y + 2 * dy) * W + x + 2 * dx;
      if (s.mur[a]) continue;
      const c = e.c.slice(), i = c.indexOf(a);
      if (i >= 0) {
        if (s.mur[b] || c.includes(b)) continue;
        c[i] = b;
      }
      const cle = cleEtat(a, c);
      if (vu.has(cle)) continue;
      vu.add(cle);
      file.push({ j: a, c, chemin: [...e.chemin, versCase(dx, dy)] });
    }
  }
  return [];
}

const memoire = { plan: [], essai: 0, carte: {}, depart: null, niveau: -1, reset: -1 };
function agir(t, inp) {
  const appui = k => { inp.pressed.push(k); };
  const tenir = k => { inp.held.add(k); };
  const clic = (x, y) => { inp.clicks.push({ x, y }); inp.mouse = { x, y }; };
  const toutes = Math.round(t / DT) % 2 === 0;
  switch (jeu) {
    case 'esquive20': {
      if (s.ecran !== 'jeu') { appui('Enter'); return; }
      const c = s.cellules.slice().sort((a, b) => N.dist(a, s) - N.dist(b, s))[0];
      if (!c) return;
      if (c.x > s.x + 5) tenir('ArrowRight'); else if (c.x < s.x - 5) tenir('ArrowLeft');
      if (c.y > s.y + 5) tenir('ArrowDown'); else if (c.y < s.y - 5) tenir('ArrowUp');
      return;
    }
    case 'donjon20': {
      if (s.ecran === 'titre') { appui('Space'); return; }
      if (s.ecran === 'fin') { appui('Space'); return; }
      if (!toutes) return;
      const but = s.clef !== null ? s.clef : s.sortie;
      const d = bfsGrille(15, 9, j => s.mur[j] || (j === s.porte && !s.porteCle), s.joueur, but);
      if (d) appui(versCase(...d));
      return;
    }
    case 'caisses20': {
      if (s.ecran === 'titre') { clic(400, 328); return; }
      if (s.pause > 0 || !toutes) return;
      if (memoire.niveau !== s.niveau || memoire.reset !== s.resets) {
        memoire.niveau = s.niveau;
        memoire.reset = s.resets;
        memoire.plan = memoire.abandon ? [] : sokoban(s);
        memoire.abandon = !memoire.plan.length;
      }
      if (memoire.plan.length) appui(memoire.plan.shift());
      return;
    }
    case 'colonie20': {
      if (s.ecran !== 'jeu') { clic(400, 250); return; }
      if (Math.round(t / DT) % 10) return;
      const libre = [...s.cristaux].filter(k => !s.batiments.has(k));
      if (s.or >= 20 && libre.length) {
        inp.mouse = { x: (libre[0] % 16 + 0.5) * 50, y: (Math.floor(libre[0] / 16) + 0.5) * 50 };
        appui('1');
      } else if (s.or >= 40) {
        const y = N.randint(0, 8), x = N.randint(1, 3);
        inp.mouse = { x: (x + 0.5) * 50, y: (y + 0.5) * 50 };
        appui('2');
      }
      return;
    }
    case 'menus20': {
      if (s.ecran === 'titre') { clic(400, 225); return; }
      if (s.ecran === 'difficulte') { clic(285, 260); return; }
      if (s.ecran === 'tuto') { if (toutes) appui('Space'); return; }
      if (s.ecran === 'fin') { clic(300, 335); return; }
      if (s.ecran !== 'jeu') { clic(705, 452); return; }
      const etoile = s.objets.filter(o => !o.bombe && o.y < 450).sort((a, b) => b.y - a.y)[0];
      if (etoile && etoile.x > s.x + 10) tenir('ArrowRight'); else if (etoile && etoile.x < s.x - 10) tenir('ArrowLeft');
      return;
    }
    case 'tir20': {
      if (s.ecran !== 'jeu') { appui('Space'); return; }
      const d = s.drones.slice().sort((a, b) => N.dist(a, s) - N.dist(b, s))[0];
      if (d) { inp.mouse = { x: d.x, y: d.y }; inp.down = true; }
      return;
    }
    case 'inverse20': {
      if (s.ecran !== 'jeu') { appui('x'); return; }
      const fleches = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
      if (memoire.essai < 4) {
        // Generic probing: hold each arrow briefly and record where the orb went.
        const phase = Math.floor(s.t / 0.3);
        if (memoire.depart === null) memoire.depart = { x: s.x, y: s.y };
        if (phase > memoire.essai) {
          memoire.carte[fleches[memoire.essai]] = [Math.sign(Math.round(s.x - memoire.depart.x)),
            Math.sign(Math.round(s.y - memoire.depart.y))];
          memoire.essai += 1;
          memoire.depart = { x: s.x, y: s.y };
        }
        if (memoire.essai < 4) tenir(fleches[memoire.essai]);
        return;
      }
      const dx = s.cible.x - s.x, dy = s.cible.y - s.y;
      for (const [k, [vx, vy]] of Object.entries(memoire.carte)) {
        if ((vx && Math.sign(dx) === vx && Math.abs(dx) > 6) || (vy && Math.sign(dy) === vy && Math.abs(dy) > 6)) tenir(k);
      }
      return;
    }
    default:
      throw new Error('jeu inconnu ' + jeu);
  }
}

const lectures = [];
let meilleur = null;
for (let i = 0; i < Math.round(Number(secondes) / DT); i++) {
  const inp = N.entree();
  if (politique === 'actif') agir(i * DT, inp);
  partie.pas(inp, DT);
  const r = partie.lire();
  if (r.state === 'playing' || r.state === 'terminal') meilleur = meilleur === null ? r.value : Math.max(meilleur, r.value);
  if (i % 200 === 0) lectures.push(r.state);
}
const fin = partie.lire();
process.stdout.write(JSON.stringify({ jeu, graine: Number(graine), politique, meilleur, fin, etats: lectures,
  empreinte: JSON.stringify(s, (k, v) => (v instanceof Set ? [...v] : v instanceof Map ? [...v.entries()] : v)).length }));
