// Multi-screen menus: title, options, credits, difficulty, tutorial pages, play, game over with retry.
(function (G) {
  const N = G.Noyau20;
  const B = {
    jouer: { x: 310, y: 200, w: 180, h: 50 }, options: { x: 310, y: 265, w: 180, h: 50 },
    credits: { x: 310, y: 330, w: 180, h: 50 }, retour: { x: 640, y: 430, w: 130, h: 44 },
    facile: { x: 200, y: 230, w: 170, h: 60 }, difficile: { x: 430, y: 230, w: 170, h: 60 },
    son: { x: 300, y: 200, w: 200, h: 50 }, effets: { x: 300, y: 270, w: 200, h: 50 },
    rejouer: { x: 220, y: 310, w: 160, h: 50 }, menu: { x: 420, y: 310, w: 160, h: 50 },
  };
  const TUTO = ['Move the basket with the arrow keys.', 'Stars give points. Bombs cost a life.',
    'Three bombs end the run. Good luck!'];

  N.definir('menus20', {
    init() {
      return { ecran: 'titre', score: 0, morts: 0, runs: [], vies: 0, son: true, effets: true, vuTuto: false,
        ecrans: 0, defile: 0 };
    },
    aller(s, ecran) { s.ecran = ecran; s.ecrans += 1; s.defile = 0; s.page = 0; },
    nouvelle(s) {
      Object.assign(s, { score: 0, vies: 3, x: 400, objets: [], tObjet: 0.5, t: 0 });
      this.aller(s, s.vuTuto ? 'jeu' : 'tuto');
    },
    step(s, inp, dt) {
      const clic = r => N.clic(inp, r);
      s.defile += dt;
      switch (s.ecran) {
        case 'titre':
          if (clic(B.jouer)) this.aller(s, 'difficulte');
          else if (clic(B.options)) this.aller(s, 'options');
          else if (clic(B.credits)) this.aller(s, 'credits');
          return;
        case 'options':
          if (clic(B.son)) s.son = !s.son;
          if (clic(B.effets)) s.effets = !s.effets;
          if (clic(B.retour)) this.aller(s, 'titre');
          return;
        case 'credits':
          if (clic(B.retour)) this.aller(s, 'titre');
          return;
        case 'difficulte':
          if (clic(B.facile) || clic(B.difficile)) { s.mult = clic(B.difficile) ? 2 : 1; this.nouvelle(s); }
          else if (clic(B.retour)) this.aller(s, 'titre');
          return;
        case 'tuto':
          if (N.appuye(inp, 'Space')) {
            s.page += 1;
            if (s.page >= TUTO.length) { s.vuTuto = true; s.ecran = 'jeu'; }
          }
          return;
        case 'fin':
          if (clic(B.rejouer) || N.appuye(inp, 'Enter')) this.aller(s, 'difficulte');
          else if (clic(B.menu)) this.aller(s, 'titre');
          return;
        default:
          break;
      }
      s.t += dt;
      const [dx] = N.axes(inp);
      s.x = N.clamp(s.x + dx * 330 * dt, 40, 760);
      s.tObjet -= dt;
      if (s.tObjet <= 0) {
        s.tObjet = Math.max(0.35, 0.9 - s.t / 200) / (s.mult === 2 ? 1.3 : 1);
        s.objets.push({ x: N.rand(30, 770), y: -20, bombe: Math.random() < 0.28,
          v: (120 + s.t * 0.8) * (s.mult === 2 ? 1.35 : 1) });
      }
      for (const o of s.objets) {
        o.y += o.v * dt;
        if (o.y > 440 && o.y < 470 && Math.abs(o.x - s.x) < 52) {
          o.y = 999;
          if (o.bombe) s.vies -= 1;
          else s.score += s.mult;
        }
      }
      s.objets = s.objets.filter(o => o.y < 520);
      if (s.vies <= 0) {
        s.morts += 1;
        s.runs.push(s.score);
        this.aller(s, 'fin');
      }
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.vies, screens: s.ecrans });
    },
    draw(ctx, s) {
      N.fond(ctx, '#1b1035');
      const titre = (t, c = '#ffe680') => N.texte(ctx, t, 400, 110, 44, c);
      switch (s.ecran) {
        case 'titre':
          titre('STAR CATCHER DELUXE');
          N.bouton(ctx, B.jouer, 'PLAY');
          N.bouton(ctx, B.options, 'OPTIONS', '#555');
          N.bouton(ctx, B.credits, 'CREDITS', '#555');
          return;
        case 'options':
          titre('OPTIONS');
          N.bouton(ctx, B.son, `Sound: ${s.son ? 'ON' : 'OFF'}`, '#555');
          N.bouton(ctx, B.effets, `Sparkles: ${s.effets ? 'ON' : 'OFF'}`, '#555');
          N.bouton(ctx, B.retour, 'BACK', '#a33');
          return;
        case 'credits': {
          titre('CREDITS');
          const lignes = ['Design: the night shift', 'Stars: hand polished', 'Bombs: regrettable',
            'Music: imagined', 'Thanks for playing'];
          lignes.forEach((l, i) => N.texte(ctx, l, 400, 480 - ((s.defile * 40 + i * 50) % 380), 22, '#ccc'));
          N.bouton(ctx, B.retour, 'BACK', '#a33');
          return;
        }
        case 'difficulte':
          titre('CHOOSE DIFFICULTY');
          N.bouton(ctx, B.facile, 'EASY', '#2a8a4a');
          N.bouton(ctx, B.difficile, 'HARD x2', '#a8502a');
          N.bouton(ctx, B.retour, 'BACK', '#a33');
          return;
        case 'tuto':
          titre(`HOW TO PLAY (${s.page + 1}/${TUTO.length})`);
          N.texte(ctx, TUTO[s.page], 400, 250, 26);
          N.texte(ctx, 'Press Space to continue', 400, 360, 22, '#aaa');
          return;
        default:
          break;
      }
      for (const o of s.objets) {
        if (o.bombe) N.disque(ctx, o.x, o.y, 13, '#222');
        else N.disque(ctx, o.x, o.y, 11, '#ffe14d');
        if (o.bombe) N.disque(ctx, o.x + 6, o.y - 10, 4, '#f44');
      }
      ctx.fillStyle = '#c98a3a';
      ctx.fillRect(s.x - 50, 450, 100, 22);
      N.texte(ctx, `Stars ${s.score}   Lives ${Math.max(0, s.vies)}`, 12, 20, 20, '#fff', 'left');
      if (s.ecran === 'fin') {
        ctx.fillStyle = 'rgba(0,0,0,.75)';
        ctx.fillRect(0, 150, 800, 240);
        N.texte(ctx, `GAME OVER - ${s.score} stars`, 400, 230, 40, '#ff6b6b');
        N.bouton(ctx, B.rejouer, 'RETRY', '#2a8a4a');
        N.bouton(ctx, B.menu, 'MENU', '#555');
      }
    },
  });
})(globalThis);
