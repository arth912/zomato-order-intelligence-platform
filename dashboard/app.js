// OrderIQ Kitchen Console (spec F v1). No dependencies, no outside requests.
// Server values are written with textContent only; history lives in sessionStorage.
(function () {
  'use strict';

  var HISTORY_KEY = 'orderiq.history';
  var API_KEY = 'orderiq.apiBase';
  var RISK_SCALE = 0.4; // the risk bar is full at 40%
  var state = { insights: null, restaurants: {}, threshold: null, mae: 4.1 };

  // ---------- small helpers ----------
  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function jsonBlock(id) { return JSON.parse($(id).textContent); }
  function pct(p) { return Math.round(p * 100) + '%'; }
  function slug(s) { return String(s).toLowerCase().replace(/[^a-z]+/g, '-'); }
  function tier(n) { return '₹₹₹'.slice(0, n); }
  function fmtTime(d) {
    return d.toLocaleTimeString('en-IN', { hour: 'numeric', minute: '2-digit' });
  }

  function apiBase() {
    try { return (localStorage.getItem(API_KEY) || '').replace(/\/+$/, ''); } catch (e) { return ''; }
  }

  // The four endpoints the console may call (REQ-F-5).
  var ENDPOINTS = { health: '/health', predict: '/predict', batch: '/predict/batch', assist: '/assist' };

  function api(name, body) {
    var opts = body === undefined ? { method: 'GET' } :
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
    return fetch(apiBase() + ENDPOINTS[name], opts).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (data) {
        if (!r.ok) { var err = new Error('HTTP ' + r.status); err.status = r.status; err.data = data; throw err; }
        return data;
      });
    });
  }

  var FIELD_LABELS = {
    restaurant_id: 'Restaurant', order_ts: 'Order time', city: 'City', items: 'Items',
    order_value_inr: 'Bill value', distance_km: 'Distance', rider_load: "Rider's current orders",
    weather: 'Weather', payment_mode: 'Payment method', promo_used: 'Promo'
  };

  // 422 bodies list field names and messages only; we show those, never the submitted values.
  function errorText(err) {
    if (err && err.status === 422 && err.data && Array.isArray(err.data.detail)) {
      return 'Please check: ' + err.data.detail.map(function (d) {
        var loc = (d.loc || []).filter(function (x) { return isNaN(Number(x)) && x !== 'body' && x !== 'orders'; });
        var f = loc[loc.length - 1];
        return (FIELD_LABELS[f] || f || 'input') + ' (' + (d.msg || 'invalid') + ')';
      }).join('; ');
    }
    if (err && err.status === 413) return 'That request is too large.';
    if (err && err.status) return 'The API answered with an error (' + err.status + '). Try again.';
    return 'Could not reach the API. Check the address under Model report.';
  }

  // ---------- tabs ----------
  function showTab(name) {
    document.querySelectorAll('.chip').forEach(function (b) {
      if (b.dataset.tab === name) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
    });
    document.querySelectorAll('.tab').forEach(function (s) { s.hidden = s.id !== 'tab-' + name; });
    if (history.replaceState) history.replaceState(null, '', '#' + name);
  }

  // ---------- order form ----------
  var form = $('order-form');

  function readOrder() {
    var f = new FormData(form);
    var num = function (k) { var v = f.get(k); return v === null || v === '' ? null : Number(v); };
    var ts = String(f.get('order_ts') || '');
    if (ts.length === 16) ts += ':00';
    return {
      restaurant_id: num('restaurant_id'), order_ts: ts, city: f.get('city'),
      items: num('items'), order_value_inr: num('order_value_inr'),
      distance_km: num('distance_km'), rider_load: num('rider_load'),
      weather: f.get('weather'), payment_mode: f.get('payment_mode'), promo_used: f.get('promo_used') ? 1 : 0
    };
  }

  function fillForm(o) {
    form.elements.restaurant_id.value = String(o.restaurant_id);
    document.querySelector('select[name="city"]').value = o.city;
    form.elements.items.value = o.items;
    form.elements.order_value_inr.value = o.order_value_inr;
    form.elements.distance_km.value = o.distance_km === null ? '' : o.distance_km;
    form.elements.rider_load.value = o.rider_load === null ? '' : o.rider_load;
    form.elements.order_ts.value = o.order_ts.slice(0, 16);
    form.querySelector('input[name="weather"][value="' + o.weather + '"]').checked = true;
    form.querySelector('input[name="payment_mode"][value="' + o.payment_mode + '"]').checked = true;
    form.elements.promo_used.checked = o.promo_used === 1;
    updateRestaurant();
  }

  function updateRestaurant() {
    var r = state.restaurants[form.elements.restaurant_id.value];
    var badge = $('rest-badge');
    badge.className = 'rest-badge';
    if (!r) { badge.textContent = '#'; $('rest-meta').textContent = ''; return; }
    badge.textContent = '#' + r.id;
    badge.classList.add('tint-' + slug(r.cuisine));
    $('rest-meta').textContent = r.rating.toFixed(1) + ' ★ · ' + Math.round(r.prep_min) + ' min prep · ' + tier(r.price_tier);
  }

  function fillRestaurantOptions(filter) {
    var sel = form.elements.restaurant_id;
    var keep = sel.value;
    clear(sel);
    var q = (filter || '').trim().toLowerCase().replace(/^#/, '');
    state.insights.restaurants.forEach(function (r) {
      var label = '#' + r.id + ' · ' + r.cuisine;
      if (q && String(r.id) !== q && r.cuisine.toLowerCase().indexOf(q) === -1) return;
      var o = el('option', null, label + ' · ' + r.rating.toFixed(1) + ' ★');
      o.value = String(r.id);
      sel.appendChild(o);
    });
    if (!sel.options.length) { var none = el('option', null, 'No match, clear the search'); none.value = ''; sel.appendChild(none); }
    if (keep && sel.querySelector('option[value="' + keep + '"]')) sel.value = keep;
    updateRestaurant();
  }

  function setResult(order, p) {
    var r = state.restaurants[String(order.restaurant_id)];
    var eta = p.eta_min;
    var mae = state.mae;
    var lo = Math.max(1, Math.round(eta - mae));
    var hi = Math.round(eta + mae);
    var head = $('eta-head');
    head.classList.add('ready');
    $('eta-kicker').textContent = 'Estimated delivery';
    $('eta-text').textContent = 'Arriving in ' + lo + '–' + hi + ' mins';
    $('eta-sub').textContent = 'model says ' + eta.toFixed(1) + ' min · usually within ±' + mae.toFixed(1) + ' min';

    var placed = new Date(order.order_ts);
    var prep = r ? Math.min(r.prep_min, eta) : null;
    $('t-placed').textContent = fmtTime(placed);
    $('t-prep').textContent = prep === null ? '–' : '~' + Math.round(prep) + ' min';
    $('t-pick').textContent = prep === null ? '–' : fmtTime(new Date(placed.getTime() + prep * 60000));
    $('t-drop').textContent = fmtTime(new Date(placed.getTime() + eta * 60000));
    var steps = $('steps').children;
    for (var i = 0; i < steps.length; i++) steps[i].classList.toggle('done', i < 2);

    var flagged = !!p.cancel_flag;
    var risk = $('risk-text');
    risk.textContent = pct(p.cancel_probability);
    risk.className = 'risk-num ' + (flagged ? 'bad' : 'ok');
    var bar = $('risk-bar');
    bar.className = 'meter-fill ' + (flagged ? 'bad' : 'ok');
    bar.style.width = Math.min(100, p.cancel_probability / RISK_SCALE * 100).toFixed(1) + '%';
    setThresholdMark(p.threshold);
    $('health-card').classList.toggle('flagged', flagged);
    $('risk-verdict').textContent = flagged
      ? 'Above the ' + pct(p.threshold) + ' line. Flag it so a person can check with the customer.'
      : 'Below the ' + pct(p.threshold) + ' line. Nothing to do.';
  }

  function setThresholdMark(t) {
    if (typeof t !== 'number') return;
    state.threshold = t;
    $('risk-mark').style.left = Math.min(100, t / RISK_SCALE * 100).toFixed(1) + '%';
  }

  // ---------- history (sessionStorage only, REQ-F-11) ----------
  function loadHistory() {
    try { return JSON.parse(sessionStorage.getItem(HISTORY_KEY) || '[]'); } catch (e) { return []; }
  }
  function saveHistory(list) {
    try { sessionStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 20))); } catch (e) { /* storage full or off */ }
  }
  function addHistory(order, p) {
    var list = loadHistory();
    list.unshift({ inputs: order, eta_min: p.eta_min, cancel_probability: p.cancel_probability, cancel_flag: p.cancel_flag });
    saveHistory(list);
    renderHistory();
  }
  function renderHistory() {
    var body = $('history-rows');
    clear(body);
    var list = loadHistory();
    if (!list.length) {
      var tr = el('tr'); var td = el('td', 'muted', 'No checks yet.'); td.colSpan = 4; tr.appendChild(td); body.appendChild(tr); return;
    }
    list.slice(0, 8).forEach(function (h) {
      var tr = el('tr');
      tr.appendChild(el('td', 'strong', '#' + h.inputs.restaurant_id));
      tr.appendChild(el('td', null, h.inputs.order_ts.slice(11, 16)));
      tr.appendChild(el('td', null, Math.round(h.eta_min) + ' min'));
      tr.appendChild(el('td', h.cancel_flag ? 'v-flag' : 'v-ok', pct(h.cancel_probability)));
      body.appendChild(tr);
    });
  }

  function onPredict(ev) {
    ev.preventDefault();
    var errBox = $('form-error');
    errBox.hidden = true;
    var order = readOrder();
    var btn = $('predict-btn');
    btn.disabled = true;
    btn.textContent = 'Predicting…';
    api('predict', order).then(function (p) {
      setResult(order, p);
      addHistory(order, p);
    }).catch(function (err) {
      errBox.textContent = errorText(err);
      errBox.hidden = false;
    }).then(function () {
      btn.disabled = false;
      btn.textContent = 'Predict this order';
    });
  }

  // ---------- what-ifs: one batch call (REQ-F-6) ----------
  function applyPreset(base, change) {
    var o = Object.assign({}, base);
    Object.keys(change).forEach(function (k) {
      if (k === 'time') o.order_ts = o.order_ts.slice(0, 11) + change[k] + ':00';
      else o[k] = change[k];
    });
    return o;
  }

  function verdict(p) {
    if (p.cancel_flag) return ['Flag for review', 'v-flag'];
    if (state.threshold && p.cancel_probability >= state.threshold * 0.8) return ['Watch', 'v-watch'];
    return ['Healthy', 'v-ok'];
  }

  function delta(v, base, unit, digits) {
    var d = v - base;
    var s = (d > 0 ? '+' : d < 0 ? '−' : '') + Math.abs(d).toFixed(digits) + unit;
    var tiny = Math.abs(d) < 0.05;
    return el('span', tiny ? 'muted' : d > 0 ? 'up' : 'down', tiny ? 'no change' : s);
  }

  function onWhatIf() {
    var errBox = $('whatif-error');
    errBox.hidden = true;
    var base = readOrder();
    var presets = jsonBlock('presets');
    var orders = [base].concat(presets.map(function (p) { return applyPreset(base, p.set); }));
    var btn = $('whatif-btn');
    btn.disabled = true;
    api('batch', { orders: orders }).then(function (res) {
      var preds = res.predictions;
      var body = $('whatif-rows');
      clear(body);
      var labels = ['Nothing changes'].concat(presets.map(function (p) { return p.label; }));
      preds.forEach(function (p, i) {
        var tr = el('tr');
        var th = el('th', i === 0 ? 'strong' : null, labels[i]); th.scope = 'row'; tr.appendChild(th);
        tr.appendChild(el('td', null, Math.round(p.eta_min) + ' min'));
        var c1 = el('td'); c1.appendChild(i === 0 ? el('span', 'muted', '—') : delta(p.eta_min, preds[0].eta_min, ' min', 1)); tr.appendChild(c1);
        tr.appendChild(el('td', null, pct(p.cancel_probability)));
        var c2 = el('td'); c2.appendChild(i === 0 ? el('span', 'muted', '—') : delta(p.cancel_probability * 100, preds[0].cancel_probability * 100, ' pts', 1)); tr.appendChild(c2);
        var v = verdict(p); tr.appendChild(el('td', v[1], v[0]));
        body.appendChild(tr);
      });
      if (preds[0]) setThresholdMark(preds[0].threshold);
    }).catch(function (err) {
      errBox.textContent = errorText(err);
      errBox.hidden = false;
    }).then(function () { btn.disabled = false; });
  }

  // ---------- help bot ----------
  function addBubble(cls, text) {
    var b = el('div', 'bubble ' + cls, text);
    $('chat-log').appendChild(b);
    $('chat-log').scrollTop = $('chat-log').scrollHeight;
    return b;
  }

  function ask(q) {
    q = (q || '').trim().slice(0, 1000);
    if (!q) return;
    addBubble('me', q);
    var wait = addBubble('bot', 'Looking that up…');
    api('assist', { question: q }).then(function (res) {
      wait.textContent = res.answer;
      if (res.refused) wait.classList.add('refused');
      if (res.doc_id) wait.appendChild(el('span', 'cite', 'From policy ' + res.doc_id));
    }).catch(function (err) {
      wait.classList.add('refused');
      wait.textContent = err && err.status ? 'The help bot could not answer right now (' + err.status + ').' : errorText(err);
    });
  }

  // ---------- Today + report ----------
  function fig(key) { var f = state.insights.figures[key]; return f ? f.value : null; }

  function renderToday() {
    var rmse = fig('eta_test_rmse'), base = fig('eta_baseline_rmse');
    $('c-eta').textContent = rmse.toFixed(1) + ' min';
    $('c-eta-sub').textContent = 'typical ETA miss (RMSE), ' + Math.round((1 - rmse / base) * 100) + '% better than guessing';
    $('c-thr').textContent = pct(fig('cancel_threshold'));
    $('c-hit').textContent = Math.round(fig('support_hit_at_3') * 16) + ' of 16';
    $('c-p95').textContent = Math.round(fig('api_p95_ms')) + ' ms';

    var cards = $('restaurant-cards');
    clear(cards);
    var flags = ['TOP RATED', 'CROWD FAVOURITE', 'LOVED', 'HIGHLY RATED', 'POPULAR'];
    state.insights.restaurants.slice().sort(function (a, b) { return b.rating - a.rating || a.id - b.id; })
      .slice(0, 5).forEach(function (r, i) {
        var b = el('button', 'rcard'); b.type = 'button';
        var art = el('div', 'rcard-art tint-' + slug(r.cuisine));
        art.appendChild(el('span', 'flag', flags[i]));
        art.appendChild(el('span', 'name', r.cuisine));
        b.appendChild(art);
        var body = el('div', 'rcard-body');
        body.appendChild(el('span', 'rcard-title', 'Restaurant #' + r.id));
        var rating = el('span', 'rating'); rating.appendChild(el('b', null, r.rating.toFixed(1) + ' ★'));
        rating.appendChild(document.createTextNode(Math.round(r.prep_min) + ' min prep'));
        body.appendChild(rating);
        body.appendChild(el('span', 'muted small', r.cuisine + ' · ' + tier(r.price_tier)));
        b.appendChild(body);
        b.addEventListener('click', function () {
          fillRestaurantOptions('');
          form.elements.restaurant_id.value = String(r.id);
          updateRestaurant();
          showTab('check');
        });
        cards.appendChild(b);
      });

    var segs = $('segment-cards');
    clear(segs);
    var total = state.insights.segments.reduce(function (s, x) { return s + x.size; }, 0);
    $('seg-note').textContent = 'K-Means, K = ' + fig('segment_k') + ', silhouette ' + fig('segment_silhouette') + ' · ' + total.toLocaleString('en-IN') + ' customer profiles';
    state.insights.segments.forEach(function (s) {
      var c = el('div', 'card stack seg');
      c.appendChild(el('span', 'seg-tag seg-' + (s.segment % 3), Math.round(s.share * 100) + '% · ' + s.size + ' people'));
      c.appendChild(el('span', 'seg-name', s.name));
      c.appendChild(el('span', 'muted', s.monthly_orders.toFixed(1) + ' orders a month, ₹' + Math.round(s.avg_order_value_inr) +
        ' baskets, ' + Math.round(s.promo_share * 100) + '% with promo, ' + Math.round(s.late_night_share * 100) + '% late night.'));
      segs.appendChild(c);
    });
  }

  var FIGURE_ORDER = [
    ['eta_test_rmse', ' min'], ['eta_baseline_rmse', ' min'], ['eta_test_mae', ' min'],
    ['cancel_threshold', ''], ['cancel_fn_cost', '₹'], ['cancel_fp_cost', '₹'],
    ['support_hit_at_3', ''], ['support_mrr', ''], ['anomaly_f1', ''], ['recommender_rmse', ''],
    ['segment_k', ''], ['segment_silhouette', ''], ['api_p50_ms', ' ms'], ['api_p95_ms', ' ms'], ['fpr_gap_max', '']
  ];

  function renderReport() {
    var body = $('figure-rows');
    clear(body);
    FIGURE_ORDER.forEach(function (pair) {
      var f = state.insights.figures[pair[0]];
      if (!f) return;
      var tr = el('tr');
      tr.appendChild(el('td', null, f.label));
      var shown = pair[1] === '₹' ? '₹' + f.value : f.value + pair[1];
      tr.appendChild(el('td', pair[0] === 'fpr_gap_max' ? 'strong v-flag' : 'strong', shown));
      tr.appendChild(el('td', 'src', f.source));
      body.appendChild(tr);
    });
  }

  function renderHealth(h, ok) {
    var pill = $('api-status');
    pill.className = 'status ' + (ok ? 'live' : 'down');
    $('api-status-text').textContent = ok ? 'Kitchen API live' : 'API offline';
    var kv = $('health-kv');
    clear(kv);
    function row(k, v) { kv.appendChild(el('dt', null, k)); kv.appendChild(el('dd', null, v)); }
    if (!ok) { row('Status', 'not reachable'); return; }
    row('Status', h.status);
    row('Threshold', String(h.threshold));
    Object.keys(h.model_versions || {}).sort().forEach(function (k) { row(k.toUpperCase() + ' model', h.model_versions[k]); });
    setThresholdMark(h.threshold);
  }

  function checkHealth() {
    api('health').then(function (h) { renderHealth(h, true); }).catch(function () { renderHealth(null, false); });
  }

  // ---------- start ----------
  function start(insights) {
    state.insights = insights;
    insights.restaurants.forEach(function (r) { state.restaurants[String(r.id)] = r; });
    state.mae = fig('eta_test_mae') || state.mae;
    setThresholdMark(fig('cancel_threshold'));
    fillRestaurantOptions('');
    fillForm(jsonBlock('defaults'));
    renderToday();
    renderReport();
    renderHistory();
  }

  document.addEventListener('DOMContentLoaded', function () {
    document.querySelectorAll('.chip').forEach(function (b) {
      b.addEventListener('click', function () { showTab(b.dataset.tab); });
    });
    document.querySelectorAll('[data-go]').forEach(function (b) {
      b.addEventListener('click', function () { showTab(b.dataset.go); });
    });
    form.addEventListener('submit', onPredict);
    form.elements.restaurant_id.addEventListener('change', updateRestaurant);
    $('items-less').addEventListener('click', function () { form.elements.items.value = Math.max(1, Number(form.elements.items.value) - 1); });
    $('items-more').addEventListener('click', function () { form.elements.items.value = Math.min(50, Number(form.elements.items.value) + 1); });
    $('search-form').addEventListener('submit', function (e) {
      e.preventDefault();
      fillRestaurantOptions($('search').value);
      showTab('check');
    });
    $('whatif-btn').addEventListener('click', onWhatIf);
    $('clear-history').addEventListener('click', function () {
      try { sessionStorage.removeItem(HISTORY_KEY); } catch (e) { /* ignore */ }
      renderHistory();
    });
    $('chat-form').addEventListener('submit', function (e) {
      e.preventDefault(); ask($('chat-input').value); $('chat-input').value = '';
    });
    document.querySelectorAll('[data-q]').forEach(function (b) {
      b.addEventListener('click', function () { ask(b.dataset.q); });
    });
    $('api-base').value = apiBase();
    $('api-form').addEventListener('submit', function (e) {
      e.preventDefault();
      try { localStorage.setItem(API_KEY, $('api-base').value.trim()); } catch (err) { /* ignore */ }
      $('api-saved').textContent = 'Saved.';
      checkHealth();
    });

    var first = (location.hash || '').slice(1);
    if (['today', 'check', 'whatif', 'help', 'report'].indexOf(first) !== -1) showTab(first);

    fetch('insights.json').then(function (r) { return r.json(); }).then(start).catch(function () {
      $('form-error').textContent = 'Could not load insights.json next to this page.';
      $('form-error').hidden = false;
    });
    checkHealth();
  });
})();
