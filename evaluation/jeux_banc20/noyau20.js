// Phase 20 extended benchmark: shared pure core of the offline games (no DOM, also run by node in the tests).
(function (G) {
  const N = G.Noyau20 = G.Noyau20 || {};
  N.L = 800;
  N.H = 500;
  N.jeux = N.jeux || {};
  N.clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  N.rand = (a, b) => a + Math.random() * (b - a);
  N.randint = (a, b) => Math.floor(a + Math.random() * (b - a + 1));
  N.pick = t => t[Math.floor(Math.random() * t.length)];
  N.melanger = t => {
    for (let i = t.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [t[i], t[j]] = [t[j], t[i]];
    }
    return t;
  };
  N.dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  N.dans = (p, r) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;
  N.entree = () => ({ held: new Set(), pressed: [], mouse: { x: N.L / 2, y: N.H / 2 }, down: false, clicks: [] });
  N.appuye = (inp, ...noms) => inp.pressed.some(k => noms.includes(k));
  N.clic = (inp, r) => inp.clicks.some(c => N.dans(c, r));
  // Held movement axes: arrows, optionally WASD.
  N.axes = (inp, wasd = true) => {
    const h = k => inp.held.has(k);
    let dx = (h('ArrowRight') || (wasd && h('d')) ? 1 : 0) - (h('ArrowLeft') || (wasd && h('a')) ? 1 : 0);
    let dy = (h('ArrowDown') || (wasd && h('s')) ? 1 : 0) - (h('ArrowUp') || (wasd && h('w')) ? 1 : 0);
    if (dx && dy) { dx *= Math.SQRT1_2; dy *= Math.SQRT1_2; }
    return [dx, dy];
  };
  // One grid step per arrow press.
  N.pas = inp => {
    for (const k of inp.pressed) {
      if (k === 'ArrowLeft') return [-1, 0];
      if (k === 'ArrowRight') return [1, 0];
      if (k === 'ArrowUp') return [0, -1];
      if (k === 'ArrowDown') return [0, 1];
    }
    return null;
  };
  // The reader contract of gga/state.py: menu screens award nothing, the game-over screen keeps the run's score.
  N.lecture = (ecran, valeur, details) => ({
    state: ecran === 'jeu' ? 'playing' : ecran === 'fin' ? 'terminal' : 'menu', value: valeur, details });
  N.definir = (id, def) => { N.jeux[id] = def; };
  N.Partie = class {
    constructor(id) {
      this.def = N.jeux[id];
      if (!this.def) throw new Error('jeu inconnu ' + id);
      this.s = this.def.init();
      this.t = 0;
    }
    pas(inp, dt) { this.t += dt; this.def.step(this.s, inp, dt); }
    lire() { return this.def.lire(this.s); }
  };
  // Drawing helpers, used only by the page.
  N.texte = (ctx, s, x, y, taille = 20, couleur = '#fff', align = 'center') => {
    ctx.fillStyle = couleur;
    ctx.font = `bold ${taille}px sans-serif`;
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.fillText(s, x, y);
  };
  N.bouton = (ctx, r, label, couleur = '#2d6cdf') => {
    ctx.fillStyle = couleur;
    ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    N.texte(ctx, label, r.x + r.w / 2, r.y + r.h / 2, 20);
  };
  N.fond = (ctx, couleur) => { ctx.fillStyle = couleur; ctx.fillRect(0, 0, N.L, N.H); };
  N.disque = (ctx, x, y, r, couleur) => {
    ctx.fillStyle = couleur;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fill();
  };
})(globalThis);
