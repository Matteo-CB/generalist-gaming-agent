// Phase 20 extended benchmark: browser glue (canvas, inputs, trusted reader, frame loop).
(function (G) {
  const N = G.Noyau20;
  const nom = e => (e.key === ' ' ? 'Space' : e.key.length === 1 ? e.key.toLowerCase() : e.key);
  G.lancer20 = function (id) {
    document.body.style.cssText = 'margin:0;background:#000;overflow:hidden';
    const c = document.createElement('canvas');
    c.width = N.L;
    c.height = N.H;
    c.style.cssText = 'display:block;width:100vw;height:100vh';
    document.body.appendChild(c);
    const ctx = c.getContext('2d');
    const partie = new N.Partie(id);
    const inp = N.entree();
    addEventListener('keydown', e => {
      const k = nom(e);
      if (!e.repeat) inp.pressed.push(k);
      inp.held.add(k);
      if (k.startsWith('Arrow') || k === 'Space') e.preventDefault();
    });
    addEventListener('keyup', e => inp.held.delete(nom(e)));
    addEventListener('blur', () => { inp.held.clear(); inp.down = false; });
    const pos = e => {
      const r = c.getBoundingClientRect();
      return { x: (e.clientX - r.left) * N.L / r.width, y: (e.clientY - r.top) * N.H / r.height };
    };
    c.addEventListener('mousemove', e => { inp.mouse = pos(e); });
    c.addEventListener('mousedown', e => {
      inp.mouse = pos(e);
      inp.down = true;
      inp.clicks.push(pos(e));
      e.preventDefault();
    });
    addEventListener('mouseup', () => { inp.down = false; });
    c.addEventListener('contextmenu', e => e.preventDefault());
    globalThis.__ggaGroundTruthRead = () => partie.lire();
    let precedent = null;
    const tick = maintenant => {
      const dt = precedent === null ? 0.05 : Math.min(0.1, Math.max(0, (maintenant - precedent) / 1000));
      precedent = maintenant;
      partie.pas(inp, dt);
      inp.pressed = [];
      inp.clicks = [];
      partie.def.draw(ctx, partie.s, inp);
      requestAnimationFrame(tick);
    };
    partie.def.draw(ctx, partie.s, inp);
    requestAnimationFrame(tick);
  };
})(globalThis);
