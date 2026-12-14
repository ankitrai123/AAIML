/* Core shell: section routing, theme, presentation mode, charts, API helpers. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const sections = $$('.section').map(s => s.id.replace('sec-', ''));
  const inited = {};
  const charts = {};          // id -> {builder, chart}
  let current = null;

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
    Chart.defaults.font.size = document.body.classList.contains('present') ? 13 : 11.5;
    Chart.defaults.color = c.muted;
    Chart.defaults.borderColor = c.grid;
    Chart.defaults.plugins.legend.labels.boxWidth = 10;
    Chart.defaults.plugins.legend.labels.boxHeight = 10;
    Chart.defaults.plugins.tooltip.backgroundColor = c.panel;
    Chart.defaults.plugins.tooltip.titleColor = c.text;
    Chart.defaults.plugins.tooltip.bodyColor = c.text;
    Chart.defaults.plugins.tooltip.borderColor = c.line;
    Chart.defaults.plugins.tooltip.borderWidth = 1;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.animation.duration = 450;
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
    show: (s) => show(s),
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

  function show(slug, push = true) {
    if (!sections.includes(slug)) slug = 'overview';
    current = slug;
    $$('.section').forEach(s => { s.hidden = s.id !== 'sec-' + slug; });
    const sec = $('#sec-' + slug);
    $('#crumbTitle').textContent = sec.dataset.title;
    $('#crumbAct').textContent = sec.dataset.act;
    $$('.nav-item').forEach(a => a.classList.toggle('active', a.dataset.section === slug));
    const i = sections.indexOf(slug);
    $('#secCount').textContent = `${i + 1} / ${sections.length}`;
    $('#pbLabel').textContent = `${i + 1}/${sections.length} · ${sec.dataset.title}`;
    document.title = sec.dataset.title + ' · The Ninety-Second Claim';
    if (push) history.pushState({ slug }, '', slug === 'overview' ? '/' : '/' + slug);
    window.scrollTo({ top: 0 });
    if (!inited[slug] && window.SECTIONS && SECTIONS[slug]) {
      inited[slug] = true;
      try { SECTIONS[slug](sec); } catch (e) { console.error(e); App.toast('Section failed to load: ' + e.message, true); }
    }
    $('#app').classList.remove('mobile-open');
  }
  const step = d => show(sections[Math.min(sections.length - 1, Math.max(0, sections.indexOf(current) + d))]);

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
    $$('.nav-item').forEach(a => a.addEventListener('click', e => { e.preventDefault(); show(a.dataset.section); }));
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
    window.addEventListener('popstate', e => show((e.state && e.state.slug) || location.pathname.slice(1) || 'overview', false));
    document.addEventListener('keydown', e => {
      if (e.target.closest('input,textarea,select,[contenteditable]') || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (k === 'ArrowRight' || k === 'PageDown') { step(1); e.preventDefault(); }
      else if (k === 'ArrowLeft' || k === 'PageUp') { step(-1); e.preventDefault(); }
      else if (k === 'p' || k === 'P') present();
      else if (k === 'Escape') { if (!$('#kbdHelp').hidden) App.help(false); else present(false); }
      else if (k === 't' || k === 'T') $('#btnTheme').click();
      else if (k === 's' || k === 'S') $('#btnSidebar').click();
      else if (k === '?') App.help($('#kbdHelp').hidden);
      else if (/^[0-9]$/.test(k)) { const i = k === '0' ? 9 : +k - 1; if (sections[i]) show(sections[i]); }
    });
    setTheme(document.documentElement.dataset.theme || 'dark');
    show(window.INITIAL_SECTION || 'overview', false);
    history.replaceState({ slug: current }, '', location.pathname);
    App.metrics().then(m => {
      $('#modelChip span').textContent = `Image: ${m.deployed_cnn || 'demo mode'} · Routing: XGBoost`;
    }).catch(() => { $('#modelChip span').textContent = 'metrics unavailable'; });
  });
})();
