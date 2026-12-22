// Result explorer: tabs pick an environment, a slider picks a training checkpoint, and
// every method's evaluation rollout at that checkpoint plays in a tile below the
// learning curves. One instance per <div class="explorer" data-section="...">.
// Data: window.VALP_SITE.
(function () {
  'use strict';

  var SVG_NS = 'http://www.w3.org/2000/svg';
  var PLOT = { width: 960, height: 250, left: 56, right: 18, top: 12, bottom: 42 };

  function el(tag, attrs, parent) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'text') node.textContent = attrs[k];
      else if (k === 'html') node.innerHTML = attrs[k];
      else node.setAttribute(k, attrs[k]);
    });
    if (parent) parent.appendChild(node);
    return node;
  }

  function svgEl(tag, attrs, parent) {
    var node = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'text') node.textContent = attrs[k];
      else node.setAttribute(k, attrs[k]);
    });
    if (parent) parent.appendChild(node);
    return node;
  }

  function fmtStep(s) {
    return s >= 1e6 ? (s / 1e6) + 'M' : (s / 1e3) + 'k';
  }

  function Explorer(root, data) {
    this.root = root;
    this.name = root.getAttribute('data-section');
    this.sec = data.sections[this.name];
    this.methods = data.methods;
    if (!this.sec) { root.textContent = 'No data for ' + this.name; return; }
    this.steps = this.sec.steps;
    this.stepIndex = this.steps.length - 1;
    this.tabIndex = 0;
    this.visible = false;
    this.build();
    this.select(0);
    var self = this;
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { self.setVisible(e.isIntersecting); });
      }, { rootMargin: '200px' }).observe(root);
    } else {
      this.setVisible(true);
    }
  }

  // ---- layout -------------------------------------------------------------------

  Explorer.prototype.build = function () {
    var self = this;
    var tabs = this.sec.tabs;
    var top = [];
    tabs.forEach(function (t) { if (top.indexOf(t.tab) < 0) top.push(t.tab); });
    var hasSubs = tabs.some(function (t) { return t.sub; });

    var bar = el('div', { class: 'explorer-bar' }, this.root);
    this.tabRow = el('div', { class: 'env-tabs', role: 'group', 'aria-label': 'Environment' }, bar);
    this.tabButtons = top.map(function (key) {
      var t = tabs.filter(function (x) { return x.tab === key; })[0];
      var b = el('button', { type: 'button', class: 'env-tab', text: t.tab_label }, self.tabRow);
      b.addEventListener('click', function () { self.pick(key, self.currentSub()); });
      return { key: key, node: b };
    });
    if (top.length < 2) this.tabRow.style.display = 'none';
    if (hasSubs) {
      this.subRow = el('div', { class: 'variant-pills', role: 'group', 'aria-label': 'Variant' }, bar);
      var subs = [];
      tabs.forEach(function (t) { if (t.sub && subs.indexOf(t.sub) < 0) subs.push(t.sub); });
      this.subButtons = subs.map(function (key) {
        var t = tabs.filter(function (x) { return x.sub === key; })[0];
        var b = el('button', { type: 'button', class: 'variant-pill', text: t.sub_label }, self.subRow);
        b.addEventListener('click', function () { self.pick(self.currentTab(), key); });
        return { key: key, node: b };
      });
    }

    // Curves may come in several evaluation passes (fixed / random goal); show a switch
    // above the plot when there is more than one.
    var curves = this.sec.curves || {};
    var passes = Object.keys(curves.passes || {});
    this.pass = curves.default || passes[0];
    if (passes.length > 1) {
      var order = ['fixed', 'random'];
      passes.sort(function (a, b) { return order.indexOf(a) - order.indexOf(b); });
      var passRow = el('div', { class: 'pass-switch', role: 'group', 'aria-label': 'Goal' }, this.root);
      el('span', { class: 'pass-label', text: 'Curves:' }, passRow);
      this.passButtons = passes.map(function (key) {
        var label = key === 'fixed' ? 'Fixed goal' : key === 'random' ? 'Random goal' : key;
        var b = el('button', { type: 'button', class: 'variant-pill', text: label }, passRow);
        b.addEventListener('click', function () { self.setPass(key); });
        return { key: key, node: b };
      });
    }

    var plotCard = el('figure', { class: 'explorer-plot' }, this.root);
    this.svg = svgEl('svg', { viewBox: '0 0 ' + PLOT.width + ' ' + PLOT.height,
      role: 'img', 'aria-label': 'Evaluation success rate over training' }, plotCard);
    this.legend = el('div', { class: 'plot-legend' }, plotCard);

    var ctl = el('div', { class: 'checkpoint-control' }, this.root);
    el('span', { class: 'checkpoint-label', text: 'Checkpoint' }, ctl);
    var sliderWrap = el('div', { class: 'slider-wrap' }, ctl);
    this.slider = el('input', { type: 'range', min: '0', max: String(this.steps.length - 1),
      step: '1', value: String(this.stepIndex), 'aria-label': 'Training checkpoint' }, sliderWrap);
    var ticks = el('div', { class: 'slider-ticks' }, sliderWrap);
    this.steps.forEach(function (s, i) {
      var tk = el('button', { type: 'button', class: 'slider-tick', text: fmtStep(s) }, ticks);
      tk.addEventListener('click', function () { self.setStep(i); });
    });
    this.stepReadout = el('span', { class: 'checkpoint-readout' }, ctl);
    this.slider.addEventListener('input', function () { self.setStep(+self.slider.value); });

    this.note = el('p', { class: 'explorer-note' }, this.root);
    this.grid = el('div', { class: 'clip-grid' }, this.root);
  };

  Explorer.prototype.currentTab = function () { return this.sec.tabs[this.tabIndex].tab; };
  Explorer.prototype.currentSub = function () { return this.sec.tabs[this.tabIndex].sub; };

  Explorer.prototype.pick = function (tab, sub) {
    var idx = -1;
    this.sec.tabs.forEach(function (t, i) {
      if (idx < 0 && t.tab === tab && (!sub || t.sub === sub)) idx = i;
    });
    if (idx >= 0) this.select(idx);
  };

  Explorer.prototype.select = function (i) {
    this.tabIndex = i;
    var t = this.sec.tabs[i];
    this.tabButtons.forEach(function (b) {
      b.node.classList.toggle('is-active', b.key === t.tab);
      b.node.setAttribute('aria-pressed', b.key === t.tab ? 'true' : 'false');
    });
    (this.subButtons || []).forEach(function (b) {
      b.node.classList.toggle('is-active', b.key === t.sub);
      b.node.setAttribute('aria-pressed', b.key === t.sub ? 'true' : 'false');
    });
    this.buildTiles(t);
    this.drawPlot();
    this.setStep(this.stepIndex);
  };

  // ---- tiles --------------------------------------------------------------------

  Explorer.prototype.buildTiles = function (t) {
    var self = this;
    this.grid.innerHTML = '';
    // balanced rows: at most 5 per row, as even as possible (7 -> 4 + 3)
    var n = t.series.length;
    this.grid.style.setProperty('--cols', n <= 5 ? n : Math.ceil(n / Math.ceil(n / 5)));
    this.tiles = t.series.map(function (key) {
      var m = self.methods[key] || { label: key, color: '#888' };
      var card = el('div', { class: 'clip' + (key === 'valp' ? ' is-ours' : '') }, self.grid);
      var media = el('div', { class: 'clip-media' }, card);
      var video = el('video', { muted: '', loop: '', playsinline: '', preload: 'none' }, media);
      video.muted = true;
      var empty = el('div', { class: 'clip-empty', text: 'No checkpoint' }, media);
      var badge = el('span', { class: 'clip-badge' }, media);
      var cap = el('div', { class: 'clip-caption' }, card);
      var name = el('span', { class: 'clip-name' }, cap);
      el('span', { class: 'swatch', style: 'background:' + m.color }, name);
      el('span', { text: m.label }, name);
      return { key: key, video: video, empty: empty, badge: badge,
               clips: t.clips[key] || {} };
    });
  };

  Explorer.prototype.setStep = function (i) {
    var self = this;
    this.stepIndex = i;
    this.slider.value = String(i);
    var step = this.steps[i];
    this.stepReadout.textContent = fmtStep(step) + ' steps';
    var speeds = {};
    this.tiles.forEach(function (tile) {
      var c = tile.clips[String(step)];
      if (!c) {
        tile.video.removeAttribute('src');
        tile.video.load();
        tile.video.style.visibility = 'hidden';
        tile.empty.style.display = '';
        tile.badge.style.display = 'none';
        return;
      }
      speeds[c.speed] = true;
      tile.empty.style.display = 'none';
      tile.video.style.visibility = '';
      tile.pending = c.video;
      tile.badge.style.display = '';
      tile.badge.textContent = c.ok ? '\u2713 success' : '\u2717 failure';
      tile.badge.className = 'clip-badge ' + (c.ok ? 'is-ok' : 'is-fail');
    });
    var sp = Object.keys(speeds);
    this.note.textContent = sp.length
      ? 'Rollouts play at ' + sp.join('/') + '× real time.'
      : '';
    this.drawMarker();
    if (this.visible) this.loadVideos();
  };

  Explorer.prototype.loadVideos = function () {
    this.tiles.forEach(function (tile) {
      if (!tile.pending) return;
      if (tile.video.getAttribute('src') !== tile.pending) {
        tile.video.setAttribute('src', tile.pending);
        tile.video.load();
      }
      var p = tile.video.play();
      if (p && p.catch) p.catch(function () {});
    });
  };

  Explorer.prototype.setVisible = function (v) {
    this.visible = v;
    if (v) this.loadVideos();
    else this.tiles.forEach(function (t) { t.video.pause(); });
  };

  // ---- plot ---------------------------------------------------------------------

  Explorer.prototype.setPass = function (key) {
    this.pass = key;
    this.drawPlot();
  };

  Explorer.prototype.drawPlot = function () {
    var svg = this.svg;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    this.legend.innerHTML = '';
    var t = this.sec.tabs[this.tabIndex];
    var all = this.sec.curves;
    var curves = all && all.passes ? all.passes[this.pass] : all;
    var env = curves && curves.env && curves.env[t.env_key];
    var self0 = this;
    (this.passButtons || []).forEach(function (b) {
      b.node.classList.toggle('is-active', b.key === self0.pass);
      b.node.setAttribute('aria-pressed', b.key === self0.pass ? 'true' : 'false');
    });
    var xs = this.steps;
    var xMax = xs[xs.length - 1];
    var x = this.x = function (s) {
      return PLOT.left + (PLOT.width - PLOT.left - PLOT.right) * s / xMax;
    };
    var y = function (v) {
      return PLOT.top + (PLOT.height - PLOT.top - PLOT.bottom) * (1 - v);
    };
    // axes
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      svgEl('line', { x1: PLOT.left, x2: PLOT.width - PLOT.right, y1: y(v), y2: y(v),
        class: 'grid-line' }, svg);
      svgEl('text', { x: PLOT.left - 8, y: y(v) + 4, class: 'tick-label', 'text-anchor': 'end',
        text: String(v) }, svg);
    });
    xs.forEach(function (s) {
      svgEl('text', { x: x(s), y: PLOT.height - PLOT.bottom + 18, class: 'tick-label',
        'text-anchor': 'middle', text: fmtStep(s) }, svg);
    });
    svgEl('text', { x: (PLOT.left + PLOT.width) / 2, y: PLOT.height - 4, class: 'axis-label',
      'text-anchor': 'middle', text: 'Environment steps' }, svg);
    svgEl('text', { x: 14, y: (PLOT.top + PLOT.height - PLOT.bottom) / 2, class: 'axis-label',
      'text-anchor': 'middle', transform: 'rotate(-90 14 ' + (PLOT.top + PLOT.height - PLOT.bottom) / 2 + ')',
      text: 'Success Rate' }, svg);
    if (!env) {
      svgEl('rect', { x: PLOT.left + 1, y: PLOT.top, width: PLOT.width - PLOT.left - PLOT.right - 2,
        height: PLOT.height - PLOT.top - PLOT.bottom, class: 'plot-placeholder' }, svg);
      svgEl('text', { x: (PLOT.left + PLOT.width) / 2, y: (PLOT.top + PLOT.height - PLOT.bottom) / 2,
        class: 'placeholder-text', 'text-anchor': 'middle', text: 'Learning curves: coming soon' }, svg);
    } else {
      var self = this;
      t.series.forEach(function (key) {
        var c = env[key];
        if (!c) return;
        var cx = c.steps || curves.curve_steps;   // each curve carries its own step grid
        var m = self.methods[key] || { color: '#888' };
        var up = cx.map(function (s, i) { return x(s) + ',' + y(Math.min(1, c.mean[i] + (c.se ? c.se[i] : 0))); });
        var lo = cx.map(function (s, i) { return x(s) + ',' + y(Math.max(0, c.mean[i] - (c.se ? c.se[i] : 0))); }).reverse();
        svgEl('polygon', { points: up.concat(lo).join(' '), fill: m.color, opacity: 0.15 }, svg);
        svgEl('polyline', { points: cx.map(function (s, i) { return x(s) + ',' + y(c.mean[i]); }).join(' '),
          fill: 'none', stroke: m.color, 'stroke-width': key === 'valp' ? 3 : 2 }, svg);
      });
    }
    this.marker = svgEl('line', { y1: PLOT.top, y2: PLOT.height - PLOT.bottom, class: 'step-marker' }, svg);
    var self2 = this;
    t.series.forEach(function (key) {
      var m = self2.methods[key] || { label: key, color: '#888' };
      var item = el('span', { class: 'legend-item' }, self2.legend);
      el('span', { class: 'swatch', style: 'background:' + m.color }, item);
      el('span', { text: m.label }, item);
    });
    this.drawMarker();
  };

  Explorer.prototype.drawMarker = function () {
    if (!this.marker || !this.x) return;
    var px = this.x(this.steps[this.stepIndex]);
    this.marker.setAttribute('x1', px);
    this.marker.setAttribute('x2', px);
  };

  function init() {
    var data = window.VALP_SITE;
    if (!data) return;
    document.querySelectorAll('.explorer[data-section]').forEach(function (root) {
      new Explorer(root, data);
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
