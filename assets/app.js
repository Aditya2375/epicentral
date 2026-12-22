/* Aftershock — client-side triage */
(function () {
  'use strict';

  const CAT = window.AFTERSHOCK_CATALOG;
  const RECENT = window.AFTERSHOCK_RECENT;
  const CITIES = window.AFTERSHOCK_CITIES;
  const WORLD = window.AFTERSHOCK_WORLD;
  const MODEL = window.AFTERSHOCK_MODEL;

  const H10Y = 87600, H1Y = 8760, H30D = 720, H5Y = 43800, H72 = 72;
  const KM_AFT = 100, KM_EXPOSURE = 300;
  const DAY = 86400000;
  const R_EARTH = 6371;

  const N = CAT.n;
  const LAT = Int16Array.from(CAT.lat);
  const LON = Int16Array.from(CAT.lon);
  const H = Int32Array.from(CAT.h);
  const MAG = Int16Array.from(CAT.m);
  const DEP = Int16Array.from(CAT.d);
  const T0 = CAT.t0;

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

  function esc(s) {
    return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function lowerBound(arr, value) {
    let lo = 0, hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid] < value) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  function haversine(lat1, lon1, lat2, lon2) {
    const p = Math.PI / 180;
    const dLat = (lat2 - lat1) * p;
    const dLon = (lon2 - lon1) * p;
    const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * p) * Math.cos(lat2 * p) * Math.sin(dLon / 2) ** 2;
    return 2 * R_EARTH * Math.asin(Math.min(1, Math.sqrt(a)));
  }

  /* ---------- features ---------- */
  function featuresAt(lat, lon, mag, depth, tSec) {
    const tH = (tSec - T0 / 1000) / 3600;
    // exclude the last 36 minutes so the scenario event never counts itself as a prior event
    const end = lowerBound(H, tH - 0.6);
    const s10 = lowerBound(H, tH - H10Y);
    const s1 = lowerBound(H, tH - H1Y);
    const s30 = lowerBound(H, tH - H30D);
    const s5 = lowerBound(H, tH - H5Y);

    let reg10 = 0, reg10_6 = 0, since6 = 24 * 3650, since6h = -1;
    for (let i = s10; i < end; i++) {
      const m = MAG[i] / 10;
      const d = haversine(lat, lon, LAT[i] / 100, LON[i] / 100);
      if (d <= 500) {
        if (m >= 5.0) reg10++;
        if (m >= 6.0) reg10_6++;
      }
      if (m >= 6.0 && d <= 200 && H[i] > since6h) { since6h = H[i]; }
    }
    if (since6h > -1) since6 = Math.max(0, tH - since6h);

    let reg1 = 0;
    for (let i = s1; i < end; i++) {
      if (MAG[i] / 10 < 5.0) continue;
      if (haversine(lat, lon, LAT[i] / 100, LON[i] / 100) <= 300) reg1++;
    }
    let d30c = 0;
    for (let i = s30; i < end; i++) {
      if (MAG[i] / 10 < 5.0) continue;
      if (haversine(lat, lon, LAT[i] / 100, LON[i] / 100) <= 300) d30c++;
    }
    let big7km = 5000, big7h = -1;
    for (let i = s5; i < end; i++) {
      if (MAG[i] / 10 < 7.0) continue;
      const d = haversine(lat, lon, LAT[i] / 100, LON[i] / 100);
      if (d < big7km) big7km = d;
      if (H[i] > big7h) big7h = H[i];
    }
    const days7 = big7h > -1 ? Math.max(0, (tH - big7h) / 24) : 1826;

    const f = [
      mag,
      Math.log10(depth + 1),
      Math.log10(1 + reg10),
      Math.log10(1 + reg1),
      Math.log10(1 + d30c),
      Math.log10(1 + Math.min(big7km, 2000)),
      Math.log10(1 + days7),
      Math.log10(1 + Math.min(since6, 87600)),
      Math.abs(lat) / 90,
      Math.log10((reg10 + 1) / (reg10_6 + 1)),
    ];
    return { f, reg10, reg1, d30c, big7km, days7, since6, reg10_6 };
  }

  /* ---------- model ---------- */
  function rawScore(x) {
    let s = MODEL.init_raw;
    const trees = MODEL.trees;
    for (let t = 0; t < trees.length; t++) {
      const tr = trees[t];
      let node = 0;
      while (tr.l[node] !== -1) {
        node = x[tr.f[node]] <= tr.th[node] ? tr.l[node] : tr.r[node];
      }
      s += MODEL.learning_rate * tr.v[node];
    }
    return s;
  }
  const sigmoid = z => 1 / (1 + Math.exp(-z));

  function calibrate(p) {
    const iso = MODEL.isotonic;
    if (!iso || !iso.x || !iso.x.length) return p;
    const xs = iso.x, ys = iso.y;
    if (p <= xs[0]) return ys[0];
    if (p >= xs[xs.length - 1]) return ys[ys.length - 1];
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= p) lo = mid; else hi = mid;
    }
    const span = xs[hi] - xs[lo] || 1;
    const w = (p - xs[lo]) / span;
    return ys[lo] + w * (ys[hi] - ys[lo]);
  }

  function expectedCount(x) {
    const c = MODEL.count;
    let eta = c.intercept;
    for (let i = 0; i < x.length; i++) eta += c.coef[i] * ((x[i] - c.mean[i]) / c.scale[i]);
    return Math.exp(eta);
  }

  function predict(lat, lon, mag, depth, tSec) {
    const ft = featuresAt(lat, lon, mag, depth, tSec);
    const pRaw = sigmoid(rawScore(ft.f));
    return { p: calibrate(pRaw), pRaw, count: expectedCount(ft.f), ft };
  }

  /* ---------- exposure ---------- */
  function exposure(lat, lon) {
    const near = [];
    let pop100 = 0, cities100 = 0;
    for (let i = 0; i < CITIES.length; i++) {
      const c = CITIES[i];
      const d = haversine(lat, lon, c.lat, c.lon);
      if (d > KM_EXPOSURE) continue;
      near.push({ n: c.n, cc: c.cc, p: c.p, d });
      if (d <= KM_AFT) { pop100 += c.p; cities100++; }
    }
    const score = c => c.p / (1 + Math.pow(c.d / 25, 2));
    near.sort((a, b) => score(b) - score(a));
    return { pop100, cities100, top: near.slice(0, 8), total: near.length, nearest: near.length ? Math.round(Math.min.apply(null, near.map(c => c.d))) : null };
  }

  function actualAftershocks(lat, lon, tSec) {
    const tH = (tSec - T0 / 1000) / 3600;
    if (tH + H72 > H[N - 1]) return null;
    const a = lowerBound(H, tH + 0.6);
    const b = lowerBound(H, tH + H72);
    let n = 0, big = 0;
    for (let i = a; i < b; i++) {
      if (MAG[i] / 10 < 5.0) continue;
      if (haversine(lat, lon, LAT[i] / 100, LON[i] / 100) <= KM_AFT) {
        n++;
        if (MAG[i] / 10 >= 6.0) big++;
      }
    }
    return { n, big };
  }

  /* ---------- formatting ---------- */
  const pct = p => (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%';
  const num = n => n.toLocaleString('en-US');
  function fmtPop(n) {
    if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + 'M';
    if (n >= 1e3) return Math.round(n / 1e3) + 'k';
    return String(n);
  }
  function fmtDate(ms) {
    const d = new Date(ms);
    return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
  }

  /* ---------- map ---------- */
  function renderMap(lat, lon) {
    const spanLon = 72, spanLat = 30;
    let x0 = lon - spanLon / 2;
    x0 = Math.max(-180, Math.min(180 - spanLon, x0));
    const y0 = Math.max(-56, Math.min(82 - spanLat, lat - spanLat / 2));
    const vb = [x0.toFixed(2), y0.toFixed(2), spanLon, spanLat];
    const paths = WORLD.map(ring => 'M' + ring.map(pt => pt[0] + ' ' + (-pt[1])).join('L') + 'Z').join('');
    const cosLat = Math.max(0.18, Math.cos(lat * Math.PI / 180));
    const ring = (km, cls, w) => {
      const rx = km / (111.32 * cosLat), ry = km / 110.57;
      return `<ellipse cx="${lon.toFixed(2)}" cy="${(-lat).toFixed(2)}" rx="${rx.toFixed(3)}" ry="${ry.toFixed(3)}" fill="none" stroke="currentColor" stroke-width="${w}" class="${cls}" />`;
    };
    const dots = CITIES.filter(c => Math.abs(c.lat - lat) < spanLat && Math.abs(c.lon - lon) < spanLon)
      .map(c => `<circle cx="${c.lon}" cy="${(-c.lat)}" r="${(0.1 + Math.min(0.34, c.p / 1e7)).toFixed(2)}" fill="#8a8375" opacity=".5" />`).join('');
    return `
      <svg viewBox="${vb.join(' ')}" role="img" aria-label="Map of the epicentre and nearby settlements" preserveAspectRatio="xMidYMid meet">
        <rect x="${x0}" y="${y0}" width="${spanLon}" height="${spanLat}" fill="#ece5d7" />
        <path d="${paths}" fill="#dbd2bf" stroke="#c6bca6" stroke-width="0.08" />
        <g color="#b23a2b" opacity=".85">
          ${ring(KM_AFT, 'ring-a', 0.14)}${ring(200, 'ring-b', 0.12)}${ring(KM_EXPOSURE, 'ring-c', 0.1)}
        </g>
        ${dots}
        <circle cx="${lon.toFixed(2)}" cy="${(-lat).toFixed(2)}" r="0.34" fill="#b23a2b" />
        <circle cx="${lon.toFixed(2)}" cy="${(-lat).toFixed(2)}" r="0.78" fill="none" stroke="#b23a2b" stroke-width="0.1" opacity=".7" />
      </svg>
      <div class="map-cap">100 · 200 · 300 km rings · ${esc(String(Math.round(lat * 100) / 100))}°, ${esc(String(Math.round(lon * 100) / 100))}°</div>`;
  }

  /* ---------- result ---------- */
  function band(p) {
    if (p >= 0.65) return { cls: 'high', label: 'High priority' };
    if (p >= 0.4) return { cls: 'elevated', label: 'Elevated' };
    return { cls: 'watch', label: 'Watch' };
  }

  function render(scenario) {
    const { place, mag, depth, lat, lon, time, source } = scenario;
    const out = predict(lat, lon, mag, depth, time / 1000);
    const exp = exposure(lat, lon);
    const act = actualAftershocks(lat, lon, time / 1000);
    const b = band(out.p);
    const lo = Math.max(0, out.count - Math.sqrt(out.count) * 1.2);
    const hi = out.count + Math.sqrt(out.count) * 1.2;
    const bin = (MODEL.bins || []).find(x => mag >= x.lo && mag < x.hi);

    const rows = exp.top.map(c => `
      <tr>
        <td>${esc(c.n)}<span class="mono small" style="color:var(--muted)"> · ${esc(c.cc)}</span></td>
        <td class="num">${fmtPop(c.p)}</td>
        <td class="num">${Math.round(c.d)} km</td>
        <td style="width:84px"><span class="bar" style="width:${Math.max(3, Math.min(100, (c.p / (exp.top[0].p || 1)) * 100))}%"></span></td>
      </tr>`).join('');

    const inputs = [
      ['Regional rate, 10 y', num(out.ft.reg10) + ' events'],
      ['Local rate, 1 y', num(out.ft.reg1) + ' events'],
      ['Last 30 days, 300 km', num(out.ft.d30c) + ' events'],
      ['Nearest M7+, 5 y', out.ft.big7km >= 2000 ? 'none within 2,000 km' : Math.round(out.ft.big7km) + ' km'],
      ['Time since M7+', out.ft.days7 >= 1826 ? 'none in 5 y' : Math.round(out.ft.days7) + ' days'],
      ['Time since M6+ within 200 km', out.ft.since6 >= 87600 ? 'none in 10 y' : (out.ft.since6 < 48 ? Math.round(out.ft.since6) + ' hours' : Math.round(out.ft.since6 / 24) + ' days')],
    ].map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('');

    const reality = act
      ? `<div class="reality"><strong>What actually happened</strong>
          ${act.n === 0 ? 'No M5.0+ aftershock within 100 km in the following 72 hours.' : `${act.n} M5.0+ aftershock${act.n > 1 ? 's' : ''} within 100 km in the following 72 hours${act.big ? `, ${act.big} of them M6.0+` : ''}.`}
          ${act.n > 0 && out.p < 0.4 ? ' The model was too quiet here.' : ''}${act.n === 0 && out.p > 0.65 ? ' The model was too loud here.' : ''}</div>`
      : '';

    $('#result').innerHTML = `
      <div class="res-head">
        <div>
          <div class="res-place">${esc(place)}</div>
          <div class="res-meta">M${mag.toFixed(1)} · ${depth} km deep · ${fmtDate(time)} 00:00 UTC${source ? ' · ' + esc(source) : ''}</div>
        </div>
        <span class="chip ${b.cls}">${b.label}</span>
      </div>
      <div class="res-main">
        <div>
          <div class="big">${pct(out.p)}<small>chance</small></div>
          <p class="res-label">of at least one M5.0+ aftershock within 72 hours and 100 km</p>
        </div>
        <div>
          <dl class="kv">
            <div><dt>Expected aftershocks</dt><dd>${out.count.toFixed(1)}</dd></div>
            <div><dt>Typical range</dt><dd>${Math.max(0, lo).toFixed(0)}–${hi.toFixed(0)}</dd></div>
            <div><dt>People within 100 km</dt><dd>${exp.pop100 ? fmtPop(exp.pop100) : '—'}</dd></div>
            <div><dt>Cities within 100 km</dt><dd>${exp.cities100 ? exp.cities100 : (exp.nearest ? 'none · ' + exp.nearest + ' km to nearest' : 'none')}</dd></div>
          </dl>
        </div>
      </div>
      <div class="map">${renderMap(lat, lon)}</div>
      <p class="section-label">Closest settlements, by population</p>
      <table class="cities">
        <thead><tr><th>City</th><th class="num">People</th><th class="num">Distance</th><th></th></tr></thead>
        <tbody>${rows || '<tr><td colspan="4" style="color:var(--muted)">No settlement of 50,000+ within 300 km.</td></tr>'}</tbody>
      </table>
      ${reality}
      <p class="section-label">What the model read</p>
      <dl class="kv">${inputs}</dl>
      ${bin ? `<p class="fineprint">For context: of the ${num(bin.n)} mainshocks in the ${bin.lo.toFixed(1)}–${bin.hi.toFixed(1)} band in the training years, ${pct(bin.rate)} produced at least one M5.0+ aftershock in this window.</p>` : ''}
    `;
  }

  /* ---------- event list ---------- */
  let selectedId = null;
  function renderEvents(query) {
    const q = (query || '').trim().toLowerCase();
    const list = RECENT.filter(e => !q || e.p.toLowerCase().includes(q)).slice(0, 60);
    const ul = $('#events');
    if (!list.length) { ul.innerHTML = '<li class="empty">No match. Try a country or region name.</li>'; return; }
    ul.innerHTML = list.map(e => `
      <li><button type="button" data-id="${esc(e.id)}" aria-pressed="${e.id === selectedId}">
        <span class="mag">M${e.m.toFixed(1)}</span>
        <span class="place">${esc(e.p)}</span>
        <span class="when">${esc(fmtDate(e.t))}</span>
      </button></li>`).join('');
  }

  $('#events').addEventListener('click', ev => {
    const btn = ev.target.closest('button[data-id]');
    if (!btn) return;
    const e = RECENT.find(x => x.id === btn.dataset.id);
    if (!e) return;
    selectedId = e.id;
    renderEvents($('#q').value);
    render({ place: e.p, mag: e.m, depth: e.d, lat: e.lat, lon: e.lon, time: e.t, source: 'USGS ComCat' });
  });

  $('#q').addEventListener('input', e => renderEvents(e.target.value));

  /* ---------- tabs + form ---------- */
  $$('.tab').forEach(tab => tab.addEventListener('click', () => {
    $$('.tab').forEach(t => { t.classList.remove('is-active'); t.setAttribute('aria-selected', 'false'); });
    tab.classList.add('is-active');
    tab.setAttribute('aria-selected', 'true');
    $$('.mode').forEach(m => { m.hidden = m.dataset.mode !== tab.dataset.mode; });
  }));

  $('#controls').addEventListener('submit', ev => {
    ev.preventDefault();
    const mag = parseFloat($('#f-mag').value);
    const depth = parseFloat($('#f-depth').value);
    const lat = parseFloat($('#f-lat').value);
    const lon = parseFloat($('#f-lon').value);
    const tval = $('#f-time').value;
    if (!isFinite(mag) || !isFinite(depth) || !isFinite(lat) || !isFinite(lon)) return;
    if (mag < 5.5 || mag > 9.6 || Math.abs(lat) > 90 || Math.abs(lon) > 180 || depth < 0 || depth > 700) {
      $('#result').innerHTML = '<div class="placeholder"><p class="eyebrow">Out of range</p><p>Magnitude 5.5–9.6, latitude ±90, longitude ±180, depth 0–700 km.</p></div>';
      return;
    }
    const time = tval ? Date.parse(tval + 'Z') : Date.now();
    render({
      place: 'Custom event', mag, depth, lat, lon, time: isFinite(time) ? time : Date.now(), source: 'entered by hand',
    });
  });

  /* ---------- validation charts ---------- */
  function renderMetrics() {
    const m = MODEL.metrics;
    const rows = [
      ['Model', m.model],
      ['Magnitude only', m.magnitude_only],
      ['Climatology', m.climatology],
    ];
    $('#metrics').innerHTML = `
      <thead><tr><th>Estimator</th><th class="num">AUC</th><th class="num">Brier</th><th class="num">Log loss</th></tr></thead>
      <tbody>${rows.map(([name, r]) => `<tr><td>${esc(name)}</td><td class="num">${r.auc.toFixed(3)}</td><td class="num">${r.brier.toFixed(3)}</td><td class="num">${r.logloss.toFixed(3)}</td></tr>`).join('')}</tbody>`;
    $('#metrics').insertAdjacentHTML('afterend', `<p class="fineprint" style="margin-top:18px">Expected-count model: mean absolute error ${m.count_mae.toFixed(2)} aftershocks, against ${m.count_mae_base.toFixed(2)} for the training mean. Test period ${m.test_from} to 2026, ${num(m.n_test)} mainshocks, ${pct(m.test_obs_rate)} of which produced at least one M5.0+ aftershock.</p>`);
  }

  function renderReliability() {
    const bins = MODEL.reliability || [];
    const W = 360, Hh = 260, pad = 44;
    const x = v => pad + v * (W - pad - 16);
    const y = v => Hh - pad - v * (Hh - pad - 20);
    let g = '';
    for (let i = 0; i <= 4; i++) {
      const v = i / 4;
      g += `<line x1="${x(0)}" y1="${y(v)}" x2="${x(1)}" y2="${y(v)}" stroke="#d3cbb9" stroke-width=".6"/>`;
      g += `<line x1="${x(v)}" y1="${y(0)}" x2="${x(v)}" y2="${y(1)}" stroke="#d3cbb9" stroke-width=".6"/>`;
      g += `<text x="${x(v)}" y="${Hh - pad + 14}" font-family="IBM Plex Mono, monospace" font-size="8" fill="#6f6a5d" text-anchor="middle">${v.toFixed(2)}</text>`;
      g += `<text x="${pad - 8}" y="${y(v) + 3}" font-family="IBM Plex Mono, monospace" font-size="8" fill="#6f6a5d" text-anchor="end">${v.toFixed(2)}</text>`;
    }
    g += `<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="#8a8375" stroke-width=".8" stroke-dasharray="3 3"/>`;
    g += `<text x="${x(1)}" y="${y(1) - 8}" font-family="IBM Plex Mono, monospace" font-size="8" fill="#6f6a5d" text-anchor="end">perfect</text>`;
    bins.forEach(b => {
      g += `<circle cx="${x(b.pred)}" cy="${y(b.obs)}" r="${Math.max(4, Math.min(11, Math.sqrt(b.n) / 3))}" fill="#b23a2b" opacity=".82"/>`;
    });
    g += `<text x="${x(0.5)}" y="${Hh - 8}" font-family="IBM Plex Mono, monospace" font-size="8" fill="#6f6a5d" text-anchor="middle">forecast probability</text>`;
    g += `<text x="12" y="${y(0.5)}" font-family="IBM Plex Mono, monospace" font-size="8" fill="#6f6a5d" text-anchor="middle" transform="rotate(-90 12 ${y(0.5)})">observed frequency</text>`;
    $('#reliability').innerHTML = g;
  }

  function renderCases() {
    const cases = MODEL.cases || [];
    if (!cases.length) return;
    $('#cases').innerHTML = `
      <thead><tr><th>Earthquake</th><th class="num">M</th><th class="num">Forecast</th><th class="num">Actual</th><th>Call</th></tr></thead>
      <tbody>${cases.map(c => {
        const hit = (c.p >= 0.5) === (c.actual > 0);
        return `<tr><td>${esc(c.name)}<span class="mono small" style="color:var(--muted)"> · ${esc(c.date)}</span></td>
          <td class="num">${c.mag.toFixed(1)}</td><td class="num">${pct(c.p)}</td>
          <td class="num">${c.actual} aftershock${c.actual === 1 ? '' : 's'}</td>
          <td class="${hit ? 'ok' : 'off'}">${hit ? 'Correct' : 'Missed'}</td></tr>`;
      }).join('')}</tbody>`;
  }

  /* ---------- hero seismogram ---------- */
  function seismogram() {
    const cvs = $('#seismo');
    if (!cvs) return;
    const ctx = cvs.getContext('2d');
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const spikes = [];
    const start = lowerBound(H, H[N - 1] - 24 * 900);
    for (let i = start; i < N; i++) {
      spikes.push({ m: MAG[i] / 10, gap: i > start ? Math.min(60, Math.max(2, (H[i] - H[i - 1]) * 2)) : 10 });
    }
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = cvs.clientWidth || 720, h = Number(cvs.getAttribute('height')) || 420;
    cvs.width = w * dpr; cvs.height = h * dpr;
    ctx.scale(dpr, dpr);
    let offset = 0;
    function draw() {
      ctx.clearRect(0, 0, w, h);
      const mid = h * 0.5;
      ctx.beginPath();
      ctx.moveTo(0, mid);
      let x = -offset % 400;
      let idx = 0;
      while (x < w) {
        const s = spikes[idx % spikes.length];
        const amp = Math.min(74, Math.pow(1.62, (s.m - 5)) * 11);
        ctx.lineTo(x, mid);
        ctx.lineTo(x + 1.4, mid - amp);
        ctx.lineTo(x + 2.4, mid + amp * 0.45);
        ctx.lineTo(x + 3.2, mid - amp * 0.22);
        ctx.lineTo(x + 4.4, mid);
        x += 4.4 + Math.min(34, s.gap * 0.5);
        idx++;
      }
      ctx.strokeStyle = '#b23a2b';
      ctx.lineWidth = 1;
      ctx.stroke();
      // baseline
      ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid);
      ctx.strokeStyle = 'rgba(21,20,15,.25)'; ctx.lineWidth = 0.7; ctx.stroke();
      ctx.font = '9px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#6f6a5d';
      ctx.fillText('M5+  ·  90 days', 10, 18);
      if (!reduce) { offset += 0.42; requestAnimationFrame(draw); }
    }
    draw();
  }

  /* ---------- reveal ---------- */
  function reveal() {
    const els = $$('.band-head, .panel, .sources, .hero-facts, .method-grid > div');
    els.forEach(el => el.classList.add('reveal'));
    if (!('IntersectionObserver' in window)) { els.forEach(el => el.classList.add('is-in')); return; }
    const io = new IntersectionObserver(entries => {
      entries.forEach(en => { if (en.isIntersecting) { en.target.classList.add('is-in'); io.unobserve(en.target); } });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    els.forEach(el => io.observe(el));
  }

  /* ---------- boot ---------- */
  const now = new Date();
  const local = new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  $('#f-time').value = local;

  renderEvents('');
  renderMetrics();
  renderReliability();
  renderCases();
  seismogram();
  reveal();

  // default scenario: the most recent M7+ that has a population within 100 km
  let hero = RECENT.find(e => e.m >= 7.0 && exposure(e.lat, e.lon).pop100 > 500000);
  if (!hero) hero = RECENT.find(e => e.m >= 7.0) || RECENT[0];
  if (hero) {
    selectedId = hero.id;
    renderEvents('');
    render({ place: hero.p, mag: hero.m, depth: hero.d, lat: hero.lat, lon: hero.lon, time: hero.t, source: 'USGS ComCat' });
  }
})();
