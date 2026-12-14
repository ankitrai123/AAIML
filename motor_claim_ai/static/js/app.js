/* Core shell: slide navigation, theme, presentation mode, charts, API helpers.
   Each section holds one or more <div class="slide" data-sub="..."> blocks; every slide
   fits one screen. Prev / next and the arrow keys step through slides. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const sections = $$('.section').map(s => s.id.replace('sec-', ''));
  const inited = {};
  const charts = {};          // id -> {builder, chart}
  let deck = [];              // [{slug, i, el, sub}]
  let pos = 0;

  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const C = () => ({
    blue: css('--blue'), green: css('--green'), amber: css('--amber'), red: css('--red'), violet: css('--violet'),
    teal: css('--teal'), text: css('--text'), muted: css('--muted'), grid: css('--grid'), panel: css('--panel'),
    line: css('--line'), dim: css('--dim'),
  });
  const alpha = (hex, a) => {
    const m = hex.replace('#', '');
    const n = parseInt(m.length === 3 ? m.split('').map(x => x + x).join('') : m, 16);
    return `rgba(${n >> 16 & 255},${n >> 8 & 255},${n & 255},${a})`;
  };

  function applyChartDefaults() {
    const c = C();
    Chart.defaults.font.family = 'Inter, system-ui, sans-serif';
    Chart.defaults.font.size = document.body.classList.contains('present') ? 12.5 : 11;
    Chart.defaults.color = c.muted;
    Chart.defaults.borderColor = c.grid;
    Chart.defaults.plugins.legend.labels.boxWidth = 10;
    Chart.defaults.plugins.legend.labels.boxHeight = 10;
    Chart.defaults.plugins.legend.labels.padding = 8;
    Chart.defaults.plugins.tooltip.backgroundColor = c.panel;
    Chart.defaults.plugins.tooltip.titleColor = c.text;
    Chart.defaults.plugins.tooltip.bodyColor = c.text;
    Chart.defaults.plugins.tooltip.borderColor = c.line;
    Chart.defaults.plugins.tooltip.borderWidth = 1;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.animation.duration = 400;
    Chart.defaults.maintainAspectRatio = false;
  }

  const App = window.App = {
    $, $$, C, alpha,
    sevColor: s => ({ minor: C().green, moderate: C().amber, severe: C().red }[s]),
    trackColor: t => ({ fast_track: C().green, assessor: C().amber, total_loss: C().red }[t]),
    trackName: t => window.TRACK_NAMES[t] || t,
    inr(v, short) {
      if (v === null || v === undefined || isNaN(v)) return '–';
      const neg = v < 0; v = Math.abs(v); let s;
      if (short && v >= 1e7) s = '₹' + (v / 1e7).toFixed(2) + ' Cr';
      else if (short && v >= 1e5) s = '₹' + (v / 1e5).toFixed(1) + ' L';
      else s = '₹' + Math.round(v).toLocaleString('en-IN');
      return (neg ? '−' : '') + s;
    },
    pct: (v, d = 0) => (v === null || v === undefined || isNaN(v)) ? '–' : (v * 100).toFixed(d) + '%',
    num: (v, d = 2) => (v === null || v === undefined || isNaN(v)) ? '–' : Number(v).toFixed(d),
    esc: s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])),
    async get(url) {
      const r = await fetch(url); const j = await r.json();
      if (!r.ok || j.error) throw new Error(j.error || r.statusText);
      return j;
    },
    async post(url, data) {
      const opt = { method: 'POST' };
      if (data instanceof FormData) opt.body = data;
      else { opt.body = JSON.stringify(data || {}); opt.headers = { 'Content-Type': 'application/json' }; }
      const r = await fetch(url, opt); const j = await r.json();
      if (!r.ok || j.error) throw new Error(j.error || r.statusText);
      return j;
    },
    toast(msg, err) {
      const d = document.createElement('div');
      d.className = 'toast-x' + (err ? ' err' : ''); d.textContent = msg;
      $('#toasts').appendChild(d);
      setTimeout(() => d.parentNode && d.parentNode.removeChild(d), err ? 6000 : 3500);
    },
    loading: (el, msg = 'Working…') => { el.innerHTML = `<div class="loading-box"><span class="spinner-x"></span>${msg}</div>`; },
    /* chart registry: builder(colors) returns a Chart.js config; rebuilt on theme / layout change */
    chart(id, builder) {
      const canvas = document.getElementById(id); if (!canvas) return null;
      if (charts[id] && charts[id].chart) charts[id].chart.destroy();
      const chart = new Chart(canvas, builder(C()));
      charts[id] = { builder, chart };
      return chart;
    },
    rebuildCharts() {
      applyChartDefaults();
      Object.entries(charts).forEach(([id, c]) => { if (document.getElementById(id)) App.chart(id, c.builder); });
    },
    _metrics: null,
    metrics() { if (!App._metrics) App._metrics = App.get('/api/metrics'); return App._metrics; },
    _samples: null,
    samples() { if (!App._samples) App._samples = App.get('/api/samples'); return App._samples; },
    debounce(fn, ms = 250) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; },
    show: (slug, i = 0) => go(deck.findIndex(d => d.slug === slug && d.i === i)),
    slideTo: (slug, i) => App.show(slug, i),
    slideCount: () => deck.length,
    /* run fn the first time slide el is shown (lazy init per slide) */
    onSlide(el, fn) {
      let done = false;
      const run = () => { if (done) return; done = true; try { fn(); } catch (e) { console.error(e); } };
      el.addEventListener('slide:show', run);
      if (el.classList.contains('on')) run();
    },
    help(on) { $('#kbdHelp').hidden = !on; },
    seg(el, onChange) {   // segmented control helper
      el.addEventListener('click', e => {
        const b = e.target.closest('button'); if (!b || b.disabled) return;
        $$('button', el).forEach(x => x.classList.toggle('on', x === b));
        onChange(b.dataset.v, b);
      });
    },
    shared: {},           // cross-section state (e.g. last assessed photo)
    probRows(probs, colorFn, names) {
      return Object.entries(probs).map(([k, v]) => `<div class="prob-row"><span>${App.esc(names ? names(k) : k)}</span>
        <div class="bar"><span style="width:${(v * 100).toFixed(1)}%;background:${colorFn(k)}"></span></div>
        <b class="num">${App.pct(v)}</b></div>`).join('');
    },
    sevPill: s => `<span class="pill sev-${s}">${s ? s[0].toUpperCase() + s.slice(1) : '–'}</span>`,
    trackPill: t => `<span class="pill tr-${t}">${App.trackName(t)}</span>`,
  };

  function buildDeck() {
    deck = [];
    $$('.section').forEach(sec => {
      let slides = $$(':scope > .slide', sec);
      if (!slides.length) {   // a section without slide markup is one slide
        const w = document.createElement('div'); w.className = 'slide';
        while (sec.firstChild) w.appendChild(sec.firstChild);
        sec.appendChild(w); slides = [w];
      }
      slides.forEach((el, i) => deck.push({ slug: sec.id.replace('sec-', ''), i, el, sub: el.dataset.sub || '' }));
    });
  }

  function go(p, push = true) {
    if (p < 0 || p >= deck.length || isNaN(p)) p = 0;
    pos = p;
    const d = deck[p], sec = $('#sec-' + d.slug);
    $$('.section').forEach(s => { s.hidden = s !== sec; });
    $$('.slide', sec).forEach(s => s.classList.toggle('on', s === d.el));
    const own = deck.filter(x => x.slug === d.slug);
    $('#crumbTitle').textContent = sec.dataset.title;
    $('#crumbSub').textContent = own.length > 1 ? d.sub || `Part ${d.i + 1}` : d.sub;
    $('#crumbAct').textContent = sec.dataset.act;
    $('#slideDots').innerHTML = own.length > 1 ? own.map(x => `<button class="${x.i === d.i ? 'on' : ''}" data-i="${x.i}" title="${App.esc(x.sub)}"></button>`).join('') : '';
    $$('.nav-item').forEach(a => a.classList.toggle('active', a.dataset.section === d.slug));
    $('#secCount').textContent = `${p + 1} / ${deck.length}`;
    $('#pbLabel').textContent = `${p + 1}/${deck.length} · ${sec.dataset.title}${d.sub ? ' · ' + d.sub : ''}`;
    document.title = sec.dataset.title + ' · The Ninety-Second Claim';
    if (push) history.pushState({ p }, '', (d.slug === 'overview' ? '/' : '/' + d.slug) + (d.i ? '#' + (d.i + 1) : ''));
    if (!inited[d.slug] && window.SECTIONS && SECTIONS[d.slug]) {
      inited[d.slug] = true;
      try { Promise.resolve(SECTIONS[d.slug](sec)).catch(e => { console.error(e); App.toast('Section failed to load: ' + e.message, true); }); }
      catch (e) { console.error(e); App.toast('Section failed to load: ' + e.message, true); }
    }
    d.el.dispatchEvent(new CustomEvent('slide:show'));
    requestAnimationFrame(() => $$('canvas', d.el).forEach(c => { const ch = Chart.getChart(c); if (ch) ch.resize(); }));
    $('#app').classList.remove('mobile-open');
  }
  const step = n => go(Math.min(deck.length - 1, Math.max(0, pos + n)));
  const fromUrl = () => {
    const slug = location.pathname.replace(/^\/+|\/+$/g, '') || 'overview';
    const i = Math.max(0, (parseInt(location.hash.slice(1), 10) || 1) - 1);
    let p = deck.findIndex(d => d.slug === slug && d.i === i);
    if (p < 0) p = Math.max(0, deck.findIndex(d => d.slug === slug));
    return p;
  };

  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('theme', t); } catch (e) { /* private mode */ }
    $('#btnTheme i').className = 'bi ' + (t === 'dark' ? 'bi-sun' : 'bi-moon-stars');
    App.rebuildCharts();
  }
  function present(on) {
    on = on ?? !document.body.classList.contains('present');
    document.body.classList.toggle('present', on);
    $('#btnPresent span').textContent = on ? 'Exit' : 'Present';
    if (on && !document.fullscreenElement && document.documentElement.requestFullscreen)
      document.documentElement.requestFullscreen().catch(() => {});
    if (!on && document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
    setTimeout(App.rebuildCharts, 260);
  }
  App.present = present;

  document.addEventListener('DOMContentLoaded', () => {
    applyChartDefaults();
    buildDeck();
    $$('.nav-item').forEach(a => a.addEventListener('click', e => { e.preventDefault(); App.show(a.dataset.section); }));
    $('#slideDots').addEventListener('click', e => { const b = e.target.closest('button'); if (b) App.show(deck[pos].slug, +b.dataset.i); });
    $('#btnPrev').onclick = $('#pbPrev').onclick = () => step(-1);
    $('#btnNext').onclick = $('#pbNext').onclick = () => step(1);
    $('#btnTheme').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
    $('#btnPresent').onclick = () => present();
    $('#pbExit').onclick = () => present(false);
    $('#btnSidebar').onclick = () => {
      if (window.innerWidth < 700) $('#app').classList.toggle('mobile-open');
      else { $('#app').classList.toggle('collapsed'); setTimeout(App.rebuildCharts, 260); }
    };
    document.addEventListener('fullscreenchange', () => {
      if (!document.fullscreenElement && document.body.classList.contains('present')) present(false);
    });
    window.addEventListener('popstate', () => go(fromUrl(), false));
    document.addEventListener('keydown', e => {
      if (e.target.closest('input,textarea,select,[contenteditable],dialog') || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (k === 'ArrowRight' || k === 'PageDown') { step(1); e.preventDefault(); }
      else if (k === 'ArrowLeft' || k === 'PageUp') { step(-1); e.preventDefault(); }
      else if (k === 'Home') go(0);
      else if (k === 'End') go(deck.length - 1);
      else if (k === 'p' || k === 'P') present();
      else if (k === 'Escape') { if (!$('#kbdHelp').hidden) App.help(false); else present(false); }
      else if (k === 't' || k === 'T') $('#btnTheme').click();
      else if (k === 's' || k === 'S') $('#btnSidebar').click();
      else if (k === '?') App.help($('#kbdHelp').hidden);
      else if (/^[0-9]$/.test(k)) { const i = k === '0' ? 9 : +k - 1; if (sections[i]) App.show(sections[i]); }
    });
    setTheme(document.documentElement.dataset.theme || 'dark');
    go(fromUrl(), false);
    history.replaceState({ p: pos }, '', location.pathname + location.hash);
    App.metrics().then(m => {
      $('#modelChip span').textContent = `Image: ${m.deployed_cnn || 'demo mode'} · Routing: XGBoost`;
    }).catch(() => { $('#modelChip span').textContent = 'metrics unavailable'; });
  });
})();
