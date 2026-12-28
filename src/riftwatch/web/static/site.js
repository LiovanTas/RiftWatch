// RiftWatch website behaviour. Pages arrive fully rendered; this only adds interaction.
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const store = {
    get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} },
  };
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

  // -- theme -------------------------------------------------------------------------------
  const themeBtn = $('#theme-toggle');
  if (themeBtn) themeBtn.addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    store.set('rw-theme', next);
  });

  // -- command palette (find a player from any page) ---------------------------------------
  const palette = $('#palette');
  function openPalette() {
    if (!palette) return;
    if (!palette.open) palette.showModal();
    palette.classList.add('open');
    const input = $('input', palette); input.focus(); input.select();
    if (input.value.trim()) input.dispatchEvent(new Event('input'));
  }
  function closePalette() {
    if (!palette?.open) return;
    palette.classList.remove('open');
    palette.close();
  }
  palette?.addEventListener('cancel', e => { e.preventDefault(); closePalette(); });
  $('.palette-close')?.addEventListener('click',closePalette);
  const menu = $('.nav-trigger'), sections = $('#sections');
  if (menu && sections) {
    function setMenu(open) {
      menu.setAttribute('aria-expanded',String(open));
      sections.classList.toggle('expanded',open);
    }
    menu.addEventListener('click', () => setMenu(!sections.classList.contains('expanded')));
    function leave(e) {
      if (!sections.contains(e.target) && !menu.contains(e.target)) setMenu(false);
    }
    document.addEventListener('click', leave);
    document.addEventListener('focusin', leave);
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && sections.classList.contains('expanded')) {
        setMenu(false);
        menu.focus();
      }
    });
    matchMedia('(max-width: 860px)').addEventListener('change', () => setMenu(false));
  }
  for (const link of $$('.site-nav a.on, .tabbar a.on')) link.setAttribute('aria-current','page');
  for (const b of $$('[data-palette]')) b.addEventListener('click', openPalette);
  if (palette) palette.addEventListener('mousedown', (e) => { if (e.target === palette) closePalette(); });
  document.addEventListener('keydown', (e) => {
    if (e.isComposing || e.defaultPrevented) return;
    const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || '');
    if ((e.key === 'k' && (e.ctrlKey || e.metaKey)) || (e.key === '/' && !typing)) {
      if (!$('#q-big')) { e.preventDefault(); openPalette(); }
      else if (e.key === '/' || e.ctrlKey || e.metaKey) { e.preventDefault(); $('#q-big').focus(); }
    } else if (e.key === 'Escape') closePalette();
  });

  // -- recent searches and favourites ------------------------------------------------------
  const RECENT = 'rw-recent', FAVS = 'rw-favs';
  const key = (p) => `${p.region}/${p.name}#${p.tag}`.toLowerCase();
  function remember(p) {
    const list = store.get(RECENT, []).filter((x) => key(x) !== key(p));
    list.unshift(p); store.set(RECENT, list.slice(0, 8));
  }
  const profile = $('[data-profile]');
  if (profile) {
    const p = JSON.parse(profile.dataset.profile);
    if (p.synced) remember(p);
    const star = $('#fav');
    if (star) {
      const isFav = () => store.get(FAVS, []).some((x) => key(x) === key(p));
      star.classList.toggle('on', isFav());
      star.addEventListener('click', () => {
        const favs = store.get(FAVS, []).filter((x) => key(x) !== key(p));
        if (!isFav()) favs.unshift(p);
        store.set(FAVS, favs.slice(0, 12)); star.classList.toggle('on', isFav());
      });
    }
  }
  const profileUrl = (p) => `/players/${p.region}/${encodeURIComponent(p.name + '-' + p.tag)}`;
  function chip(p, removable) {
    return `<a class="chip" href="${profileUrl(p)}">${p.icon ? `<img src="${esc(p.icon)}" alt="">` : ''}` +
      `${esc(p.name)}<span class="muted">#${esc(p.tag)}</span>` +
      (removable ? `<span class="x" data-forget="${esc(key(p))}" title="Remove">&times;</span>` : '') + '</a>';
  }
  const chips = $('#recent-chips');
  function drawChips() {
    if (!chips) return;
    const favs = store.get(FAVS, []), recent = store.get(RECENT, []);
    chips.innerHTML = favs.map((p) => chip(p, false)).join('') +
      recent.filter((p) => !favs.some((f) => key(f) === key(p))).map((p) => chip(p, true)).join('');
  }
  drawChips();
  document.addEventListener('click', (e) => {
    const x = e.target.closest('[data-forget]');
    if (!x) return;
    e.preventDefault();
    store.set(RECENT, store.get(RECENT, []).filter((p) => key(p) !== x.dataset.forget));
    drawChips();
  });

  // -- search with autocomplete ------------------------------------------------------------
  for (const form of $$('form.search')) {
    const input = $('input', form), region = $('select', form), box = $('.suggest', form);
    const saved = store.get('rw-region', null);
    if (saved && region && !form.dataset.fixed) region.value = saved;
    region && region.addEventListener('change', () => store.set('rw-region', region.value));
    let items = [], active = -1, timer = null;
    // Each entry is a player ({name, tag, region}) or a champion ({slug, title}).
    const urlOf = (p) => (p.slug ? `/champions/${encodeURIComponent(p.slug)}` : profileUrl(p));
    const rowOf = (p, i) => `<a href="${esc(urlOf(p))}" data-i="${i}"${p.slug ? ' class="champ"' : ''}><img src="${esc(p.icon || '')}" alt="" loading="lazy">`
      + (p.slug ? `<span class="who"><b>${esc(p.name)}</b> <span>${esc(p.title || 'Champion')}</span></span><span class="reg">CHAMPION</span>`
                : `<span class="who"><b>${esc(p.name)}</b> <span>#${esc(p.tag)}</span></span><span class="reg">${esc(p.region.toUpperCase())}</span>`)
      + '</a>';
    function render(list, title, champs = []) {
      items = [...list, ...champs]; active = -1;
      if (!items.length) { box.classList.remove('open'); return; }
      box.innerHTML = (list.length ? `<div class="head">${title}</div>` + list.map((p, i) => rowOf(p, i)).join('') : '')
        + (champs.length ? '<div class="head">Champions</div>' + champs.map((c, i) => rowOf(c, list.length + i)).join('') : '');
      box.classList.add('open');
    }
    function recentList(query = '') {
      const favs = store.get(FAVS, []), recent = store.get(RECENT, []);
      return [...favs, ...recent.filter((p) => !favs.some((f) => key(f) === key(p)))]
        .filter(p => region.value === 'auto' || p.region === region.value)
        .filter(p => (p.name+'#'+p.tag).toLowerCase().startsWith(query.toLowerCase()))
        .slice(0, 8);
    }
    const status = $('[role=status]', form);
    box.id = input.id + '-results';
    input.setAttribute('role', 'combobox');
    input.setAttribute('aria-autocomplete', 'list');
    input.setAttribute('aria-controls', box.id);
    let generation = 0, request;
    form.closest('dialog')?.addEventListener('close', reset);
    function reset() {
      ++generation;
      request?.abort();
      request = null;
      clearTimeout(timer);
      input.setCustomValidity('');
      input.removeAttribute('aria-activedescendant');
      input.setAttribute('aria-expanded', 'false');
      status.textContent = '';
      render([], '');
    }
    function show(players, title, champs = []) {
      render(players, title, champs);
      input.setAttribute('aria-expanded', String(items.length > 0));
      status.textContent = items.length ? items.length + ' suggestions available' : '';
      $$('a', box).forEach((a, i) => {
        a.id = box.id + '-' + i;
        a.setAttribute('role', 'option');
        a.setAttribute('aria-selected', 'false');
        a.tabIndex = -1;
      });
    }
    function message(text) {
      status.textContent = text;
      box.innerHTML = '<div class="head" role="presentation">' + esc(text) + '</div>';
      box.classList.add('open');
      input.setAttribute('aria-expanded', 'true');
    }
    async function lookup(submit = false) {
      reset();
      const token = generation, q = input.value.trim();
      if (!q) { show(recentList(), 'Recent searches'); return; }
      if (q.length < 2 && !submit) return;
      const local = recentList(q);
      if (local.length) show(local, 'Saved on this device');
      else message('Searching...');
      request = new AbortController();
      const pending = request;
      const deadline = setTimeout(() => pending.abort(), 6500);
      try {
        const r = await fetch('/api/autocomplete?q=' + encodeURIComponent(q) + '&region=' + encodeURIComponent(region.value), {signal: pending.signal});
        if (!r.ok) throw new Error();
        const data = await r.json();
        if (token !== generation) return;
        const champs = q.includes('#') ? [] : data.champions || [];
        const normalize = name => name.toLowerCase().replace(/[ .']/g, '');
        const exact = champs.find(c => normalize(c.name) === normalize(q));
        if (submit && exact) { location.href = urlOf(exact); return; }
        const players = new Map(local.map(p => [key(p), p]));
        for (const player of data.players || []) {
          if (region.value === 'auto' || player.region === region.value) players.set(key(player),player);
        }
        show([...players.values()].slice(0,8), 'Players', champs);
        if (!items.length) message('No suggestions. Check the spelling or search with Name#TAG.');
      } catch {
        if (token !== generation) return;
        if (local.length) show(local, 'Offline results from this device');
        else message('Suggestions unavailable. You can still search with Name#TAG.');
      } finally {
        clearTimeout(deadline);
        if (request === pending) request = null;
      }
    }
    reset();
    input.addEventListener('focus', () => { if (!input.value.trim()) lookup(); });
    input.addEventListener('input', e => {
      reset();
      if (!e.isComposing) timer = setTimeout(() => lookup(), 140);
    });
    region.addEventListener('change', () => lookup());
    input.addEventListener('keydown', (e) => {
      if (e.isComposing) return;
      if (e.key === 'Escape') { reset(); return; }
      if (!items.length) return;
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        active = e.key === 'ArrowDown' ? (active + 1) % items.length
          : active <= 0 ? items.length - 1 : active - 1;
        $$('a', box).forEach((a, i) => {
          a.classList.toggle('on', i === active);
          a.setAttribute('aria-selected', String(i === active));
          if (i === active) {
            input.setAttribute('aria-activedescendant', a.id);
            a.scrollIntoView({block: 'nearest'});
          }
        });
      } else if (e.key === 'Enter' && active >= 0) {
        e.preventDefault(); location.href = urlOf(items[active]);
      }
    });
    document.addEventListener('click', (e) => { if (!form.contains(e.target)) reset(); });
    form.addEventListener('focusout', e => { if (e.relatedTarget && !form.contains(e.relatedTarget)) reset(); });
    form.addEventListener('submit', (e) => {
      input.value = input.value.trim();
      if (!input.value.includes('#')) {
        e.preventDefault();
        lookup(true);
      } else if (!/^[^#]+#[^#]+$/.test(input.value) || input.value.split('#').some(x => !x.trim())) {
        e.preventDefault();
        reset();
        input.setCustomValidity('Enter both parts of your Riot ID, for example Faker#KR1.');
        input.reportValidity();
      }
    });
  }

  // Link each ranked play to both chart layouts. Keep a selection across resizes.
  for (const card of $$('.hero-card')) {
    const buttons = $$('[data-moment]', card);
    if (!buttons.length) continue;
    const readout = $('.moment-readout', card);
    const result = $('.wp-sub', card);
    let selected = null;
    function highlight(n) {
      const change = buttons.find(b => b.dataset.moment === n)?.dataset.change;
      readout.textContent = change || '';
      result.hidden = Boolean(change);
      for (const dot of $$('[data-dot]', card)) dot.classList.toggle('picked', dot.dataset.dot === n);
      for (const button of buttons) {
        button.classList.toggle('picked', button.dataset.moment === n);
        button.setAttribute('aria-pressed', String(button.dataset.moment === selected));
      }
    }
    for (const button of buttons) {
      const n = button.dataset.moment;
      button.addEventListener('pointerenter', e => { if (e.pointerType === 'mouse') highlight(n); });
      button.addEventListener('pointerleave', () => highlight(selected));
      button.addEventListener('focus', () => highlight(n));
      button.addEventListener('blur', () => highlight(selected));
      button.addEventListener('click', () => {
        selected = selected === n ? null : n;
        highlight(selected);
      });
    }
    card.addEventListener('keydown', e => {
      if (e.key === 'Escape') { selected = null; highlight(null); }
    });
  }

  // -- background jobs (update, live game) -------------------------------------------------
  function friendly(message) {
    const m = String(message || '');
    if (/401|403|key was rejected|forbidden/i.test(m)) return "RiftWatch can't reach Riot right now (the site's API key needs renewing). Please try again later.";
    if (/429|rate.?limit|too many/i.test(m)) return 'Too many lookups at once. Please wait a minute and try again.';
    if (/isn.t in a game|not in a game|no active game/i.test(m)) return "This player isn't in a game right now.";
    if (/not ?found|404|no account|unknown riot id/i.test(m)) return 'No player with that Riot ID in this region. Check the name, the #TAG and the region.';
    if (/503|not configured/i.test(m)) return "Looking up new players isn't switched on for this site.";
    return 'Something went wrong talking to Riot. Please try again.';
  }
  async function runJob(url, status) {
    const r = await fetch(url, {method: 'POST'});
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || body.error || r.statusText);
    let job = body.job;
    while (job.status === 'queued' || job.status === 'running') {
      if (status) status.textContent = job.progress && job.progress.length ? job.progress[job.progress.length - 1] : 'Waiting for Riot...';
      await new Promise((res) => setTimeout(res, 700));
      job = await (await fetch('/api/jobs/' + job.id)).json();
    }
    if (job.status === 'failed') throw new Error(job.error || 'failed');
    return job;
  }
  for (const btn of $$('[data-sync]')) {
    btn.addEventListener('click', async () => {
      const status = $(btn.dataset.status || '#sync-status');
      btn.disabled = true;
      const label = btn.innerHTML;
      btn.innerHTML = '<span class="spinner"></span> Updating';
      try {
        const job = await runJob(btn.dataset.sync, status);
        if (job.result && job.result.redirect) { location.href = job.result.redirect; return; }
        status.textContent = 'Done'; location.reload();
      }
      catch (e) { btn.disabled = false; btn.innerHTML = label; status.textContent = friendly(e.message); status.title = e.message; }
    });
  }
  const auto = $('[data-autosync]');
  if (auto) {
    const status = $('#auto-status');
    runJob(auto.dataset.autosync, status)
      .then((job) => {
        if (job.result && job.result.redirect) { status.textContent = 'Found them in another region...'; location.href = job.result.redirect; return; }
        status.textContent = 'Done! Loading the profile...'; location.reload();
      })
      .catch((e) => {
        $('.spinner', auto)?.remove();
        $('#auto-title').textContent = /not ?found|404|no account/i.test(e.message) ? 'Player not found' : 'Could not load this player';
        status.textContent = friendly(e.message); status.title = e.message;
        $('#auto-retry').hidden = false;
      });
  }
  for (const btn of $$('[data-scout]')) {
    btn.addEventListener('click', async () => {
      const status = $('#scout-status');
      btn.disabled = true;
      try { const job = await runJob(btn.dataset.scout, status); location.search = '?tab=live&job=' + job.id; }
      catch (e) { btn.disabled = false; status.textContent = friendly(e.message); status.title = e.message; }
    });
  }

  // -- match rows: expand, inner tabs, more ------------------------------------------------
  document.addEventListener('click', async (e) => {
    const retry = e.target.closest('[data-game-retry]');
    const exp = retry ? $('.m-expand',retry.closest('.match')) : e.target.closest('.m-expand');
    if (exp) {
      const match = exp.closest('.match'), detail = $('.m-detail', match);
      const expanded = retry || match.classList.toggle('open');
      exp.setAttribute('aria-expanded', String(Boolean(expanded)));
      exp.setAttribute('aria-label', expanded ? 'Hide the full game' : 'Show the full game');
      if (!expanded || detail.dataset.loaded || detail.hasAttribute('aria-busy')) return;
      if (retry) exp.focus({preventScroll:true});
      detail.setAttribute('aria-busy','true');
      detail.innerHTML = '<div class="empty" role="status">Loading match details...</div>';
      try {
        const r = await fetch(exp.dataset.detail, {signal: AbortSignal.timeout(15000)});
        if (!r.ok) throw new Error();
        const html = await r.text();
        if (!html.trim()) throw new Error();
        detail.innerHTML = html;
        detail.dataset.loaded = '1';
      } catch {
        detail.innerHTML = '<div class="empty"><p role="alert">Could not load this game. Your match history is still here.</p><button class="btn" type="button" data-game-retry>Try again</button></div>';
      } finally {
        detail.removeAttribute('aria-busy');
      }
      return;
    }
    const go = e.target.closest('[data-goto-pane]');
    if (go) {                                   // a link inside a pane to another tab of the same game
      const root = go.closest('.m-detail, .detail-root');
      const btn = $$('.d-tabs button', root).find((b) => b.dataset.pane === go.dataset.gotoPane);
      if (btn) { btn.click(); btn.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' }); }
      return;
    }
    const tab = e.target.closest('.d-tabs button');
    if (tab) {
      const root = tab.closest('.m-detail, .detail-root');
      $$('.d-tabs button', root).forEach((b) => b.classList.toggle('on', b === tab));
      $$('.d-pane', root).forEach((p) => p.classList.toggle('on', p.dataset.pane === tab.dataset.pane));
      const pane = $$('.d-pane', root).find((p) => p.dataset.pane === tab.dataset.pane);
      if (pane && pane.dataset.mapUrl && !pane.dataset.loaded) loadMap(pane);
      return;
    }
    const more = e.target.closest('[data-more]');
    if (more) {
      more.disabled = true;
      more.textContent = 'Load older games';
      const offset = Number(more.dataset.offset);
      try {
        const days = $$('#match-list .day-group');
        const lastDay = days.length ? days[days.length - 1].dataset.day : '';
        const r = await fetch(`${more.dataset.more}&offset=${offset}&after_day=${encodeURIComponent(lastDay)}`);
        if (!r.ok) throw new Error();
        const html = await r.text();
        $('#match-list').insertAdjacentHTML('beforeend', html);
        const added = (html.match(/class="match /g) || []).length;
        more.dataset.offset = offset + added;
        if (added < 20) more.remove(); else more.disabled = false;
      } catch {
        more.disabled = false;
        more.textContent = 'Could not load more games. Try again';
      }
    }
  });

  // Match fragments are loaded after page startup. Scope each disclosure to one player.
  function toggleHonour(button, open) {
    const group = button.closest('.match-honours');
    for (const other of $$('.match-honour', group)) {
      other.setAttribute('aria-expanded', String(open && other === button));
    }
    const reason = $('.honour-reason', group);
    reason.hidden = !open;
    reason.textContent = open ? button.dataset.reason : '';
  }
  document.addEventListener('click', e => {
    const award = e.target.closest('.score-award');
    if (award) {
      const dialog = document.createElement('dialog');
      dialog.className = 'award-dialog';
      dialog.setAttribute('aria-label', 'Match award');
      const title = document.createElement('h3');
      title.textContent = award.dataset.award + ' \u00b7 ' + award.dataset.score + '/10';
      const note = document.createElement('p');
      note.textContent = 'Highest match performance score on the ' +
        (award.dataset.award === 'MVP' ? 'winning' : 'losing') +
        ' team. The score compares KDA, kill participation, deaths, and damage, gold, farm and vision per minute across all ten players. Ties go to the lower participant ID.';
      const close = document.createElement('button');
      close.className = 'btn';
      close.textContent = 'Close';
      close.addEventListener('click', () => dialog.close());
      dialog.addEventListener('close', () => { dialog.remove(); award.focus(); }, {once:true});
      dialog.append(title, note, close);
      document.body.append(dialog);
      dialog.showModal();
      return;
    }
    const button = e.target.closest('.match-honour');
    if (button) toggleHonour(button, button.getAttribute('aria-expanded') !== 'true');
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && e.target.matches('.match-honour')) toggleHonour(e.target, false);
  });

  // -- tooltips for both server-rendered and newly inserted game rows
  const tip = document.createElement('div');
  tip.id = 'tip';
  tip.setAttribute('role','tooltip');
  document.body.append(tip);
  let owner, previousDescription;
  function dismissTip() {
    if (!owner) return;
    if (previousDescription === null) owner.removeAttribute('aria-describedby');
    else owner.setAttribute('aria-describedby', previousDescription);
    owner = null;
    tip.style.display = 'none';
  }
  function revealTip(el) {
    if (!el?.dataset.tip) return dismissTip();
    if (owner === el) return;
    dismissTip();
    owner = el;
    previousDescription = el.getAttribute('aria-describedby');
    el.setAttribute('aria-describedby', [previousDescription,'tip'].filter(Boolean).join(' '));
    const [title,...body] = el.dataset.tip.split('\n');
    tip.innerHTML = '<b>'+esc(title)+'</b><span>'+esc(body.join(' '))+'</span>';
    tip.style.display = 'block';
    const r = el.getBoundingClientRect();
    const x = r.left + (r.width-tip.offsetWidth)/2;
    const y = r.bottom + 8 + tip.offsetHeight <= innerHeight-8 ? r.bottom+8 : r.top-tip.offsetHeight-8;
    tip.style.left = Math.max(8,Math.min(innerWidth-tip.offsetWidth-8,x))+'px';
    tip.style.top = Math.max(8,y)+'px';
  }
  // Keep the tooltip available for every metric, including loaded match details.
  const metricSelector = '[data-tip]';
  function fallbackIcon(img) {
    if (!img.matches('.m-champ .portrait img, .slot img, .m-comp img')) return;
    const label = document.createElement('span');
    label.className = 'missing-icon';
    label.setAttribute('role','img');
    label.setAttribute('aria-label',img.alt || 'Unavailable icon');
    label.textContent = img.alt?.trim().slice(0,2) || '?';
    img.replaceWith(label);
  }
  document.addEventListener('error', e => {
    if (e.target instanceof HTMLImageElement) fallbackIcon(e.target);
  },true);
  for (const img of document.querySelectorAll('.m-champ .portrait img, .slot img, .m-comp img')) {
    if (img.complete && !img.naturalWidth) fallbackIcon(img);
  }
  function prepareMetrics(root) {
    if (root.nodeType !== 1 || root === tip) return;
    for (const el of [ ...(root.matches(metricSelector) ? [root] : []), ...root.querySelectorAll(metricSelector)]) {
      if (!el.closest('a[href],button,summary,select,input,textarea,[tabindex]') &&
          !el.querySelector('a[href],button,summary,[tabindex]')) el.tabIndex = 0;
    }
  }
  prepareMetrics(document.body);
  new MutationObserver(records => {
    if (owner && !owner.isConnected) dismissTip();
    for (const record of records) record.addedNodes.forEach(prepareMetrics);
  }).observe(document.body,{childList:true,subtree:true});
  document.addEventListener('pointerover', e => {
    if (e.pointerType === 'mouse') revealTip(e.target.closest('[data-tip]'));
  });
  document.addEventListener('pointerout', e => {
    if (owner && !owner.contains(e.relatedTarget) && e.pointerType === 'mouse') dismissTip();
  });
  document.addEventListener('focusin', e => revealTip(e.target.closest('[data-tip]')));
  document.addEventListener('focusout', dismissTip);
  document.addEventListener('click', e => {
    const el = e.target.closest('[data-tip]');
    if (!el || el.closest('a,button')) dismissTip();
    else revealTip(el);
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') dismissTip(); });
  window.addEventListener('scroll',dismissTip,true);
  window.addEventListener('resize',dismissTip);

  // -- sortable tables and quick filter ----------------------------------------------------
  for (const th of $$('table.data th[data-sort]')) {
    th.addEventListener('click', () => {
      const table = th.closest('table'), body = $('tbody', table);
      const i = [...th.parentElement.children].indexOf(th);
      const asc = th.classList.contains('sorted') && !th.classList.contains('asc');
      $$('th', table).forEach((h) => h.classList.remove('sorted', 'asc'));
      th.classList.add('sorted'); if (asc) th.classList.add('asc');
      const val = (tr) => {
        const c = tr.children[i]; const v = c.dataset.v ?? c.textContent.trim();
        const n = parseFloat(v); return isNaN(n) ? v.toLowerCase() : n;
      };
      const rows = [...body.rows].sort((a, b) => {
        const x = val(a), y = val(b);
        return (x < y ? -1 : x > y ? 1 : 0) * (asc ? 1 : -1);
      });
      body.append(...rows);
      if (table.dataset.renumber !== undefined) rows.forEach((r, k) => { if (r.cells[0]) r.cells[0].textContent = k + 1; });
    });
  }
  for (const input of $$('input[data-filter]')) {
    input.addEventListener('input', () => {
      const q = input.value.trim().toLowerCase();
      const matches = $$(input.dataset.filter);
      for (const tr of matches) tr.hidden = !!q && !tr.dataset.name.includes(q);
      const empty = input.closest('.panel')?.querySelector('[data-no-champions]');
      if (empty) empty.hidden = matches.some(tr => !tr.hidden);
      for (const row of $$('.tier-row')) row.hidden = !$$('.tile', row).some((t) => !t.hidden);
    });
  }
  for (const sel of $$('select[data-nav]')) {
    sel.addEventListener('change', () => {
      const url = new URL(location.href); url.searchParams.set(sel.name, sel.value);
      if (!sel.value) url.searchParams.delete(sel.name);
      location.href = url.toString();
    });
  }

  // -- rank progression ------------------------------------------------------------------
  // Points come on one ladder scale (400 a tier, 100 a division, plus LP; views.rank_history).
  // Snapshots are exact; the line between them is estimated from each game's result, and the
  // stretch before the first snapshot is estimated with nothing to correct it (dashed).
  const TIER_SHORT = ['Iron', 'Bronze', 'Silver', 'Gold', 'Plat', 'Emerald', 'Diamond'];
  const divLabel = (score) => {
    if (score >= 2800) return 'Master';
    const tier = Math.floor(score / 400), div = Math.floor((score % 400) / 100);
    return `${TIER_SHORT[tier] || ''} ${['IV', 'III', 'II', 'I'][div]}`;
  };
  for (const box of $$('.rankprog')) {
    const data = JSON.parse(box.dataset.rank);
    const state = { queue: 'solo', range: 0 };
    const svg = $('.rp-chart', box), tip = $('.rp-tip', box), foot = $('.rp-foot', box);
    let shown = [], X = null;
    const W = 720, H = 210, L = 64, R = 12, T = 10, B = 24;
    function draw() {
      const h = data[state.queue] || { points: [] };
      let pts = h.points || [];
      if (state.range) {
        const cut = Date.now() - state.range * 864e5;
        const before = pts.filter((p) => p.t < cut).pop();
        pts = [...(before ? [{ ...before, t: cut, kind: 'edge' }] : []), ...pts.filter((p) => p.t >= cut)];
      }
      shown = pts;
      if (!pts.length) { svg.innerHTML = ''; foot.textContent = 'No ranked data for this period.'; return; }
      const t0 = pts[0].t, t1 = Math.max(pts[pts.length - 1].t, t0 + 1);
      let lo = Math.min(...pts.map((p) => p.score)), hi = Math.max(...pts.map((p) => p.score));
      lo = Math.floor((lo - 40) / 100) * 100; hi = Math.ceil((hi + 40) / 100) * 100;
      if (hi - lo < 200) { hi += 100; lo -= 100; }
      lo = Math.max(lo, 0);
      const x = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
      const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
      X = x;
      let g = '';
      for (let v = lo; v <= hi; v += 100) {
        const tierLine = v % 400 === 0;
        g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" class="${tierLine ? 'tier' : 'div'}"/>`;
        if (v < hi) g += `<text x="${L - 8}" y="${y(v + 50) + 4}" text-anchor="end" class="lab${tierLine ? '' : ''}">${divLabel(v)}</text>`;
      }
      const firstSnap = pts.findIndex((p) => p.kind === 'snapshot');
      const path = (list) => list.map((p, i) => `${i ? 'L' : 'M'}${x(p.t).toFixed(1)},${y(p.score).toFixed(1)}`).join('');
      const early = firstSnap > 0 ? pts.slice(0, firstSnap + 1) : [];
      const rest = firstSnap > 0 ? pts.slice(firstSnap) : pts;
      if (early.length > 1) g += `<path d="${path(early)}" class="line est"/>`;
      if (rest.length > 1) g += `<path d="${path(rest)}" class="line"/>`;
      g += pts.filter((p) => p.kind === 'snapshot').map((p) => `<circle cx="${x(p.t)}" cy="${y(p.score)}" r="4.5" class="snap"/>`).join('');
      const fmt = (t) => new Date(t).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
      g += `<text x="${L}" y="${H - 6}" class="lab">${fmt(t0)}</text><text x="${W - R}" y="${H - 6}" text-anchor="end" class="lab">${fmt(t1)}</text>`;
      g += `<line class="cursor" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>`;
      svg.innerHTML = g;
      const change = Math.round(pts[pts.length - 1].score - pts[0].score);
      const games = pts.filter((p) => p.kind === 'game');
      const wins = games.filter((p) => p.win).length;
      foot.innerHTML = `<span><b class="${change >= 0 ? 'up' : 'down'}">${change >= 0 ? '+' : ''}${change} LP</b> ${state.range ? `over ${state.range} days` : 'this season'}${games.length ? ` &middot; ${wins}W ${games.length - wins}L` : ''}</span>`
        + `<span>Peak <b>${esc(h.peak || '-')}</b> &middot; now <b>${esc(h.current || '-')}</b></span>`
        + `<span class="muted">Dots are rank snapshots RiftWatch took when the player was updated; the line between them is estimated from each game's result (about 22 LP a game)${h.points.length && h.points[0].kind === 'start' ? ', and the dashed start of the season has no snapshot to check it against' : ''}.</span>`;
    }
    svg.addEventListener('mousemove', (e) => {
      if (!shown.length || !X) return;
      const box2 = svg.getBoundingClientRect();
      const vx = ((e.clientX - box2.left) / box2.width) * W;
      let best = shown[0];
      for (const p of shown) if (Math.abs(X(p.t) - vx) < Math.abs(X(best.t) - vx)) best = p;
      const cur = $('line.cursor', svg);
      cur.setAttribute('x1', X(best.t)); cur.setAttribute('x2', X(best.t)); cur.setAttribute('visibility', 'visible');
      const when = new Date(best.t).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
      const what = best.kind === 'snapshot' ? 'Rank snapshot (exact)' : best.kind === 'game' ? (best.win ? 'Win' : 'Loss') + ' (estimated LP)' : 'Estimated';
      tip.innerHTML = `<b>${esc(best.label)}</b><span>${when}</span><span>${what}</span>`;
      tip.style.left = Math.min(((X(best.t) / W) * box2.width) + 10, box2.width - 200) + 'px';
      tip.hidden = false;
    });
    svg.addEventListener('mouseleave', () => { tip.hidden = true; const cur = $('line.cursor', svg); if (cur) cur.setAttribute('visibility', 'hidden'); });
    for (const nav of $$('[data-rp]', box)) {
      nav.addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (!b) return;
        $$('button', nav).forEach((x) => x.classList.toggle('on', x === b));
        state[nav.dataset.rp] = nav.dataset.rp === 'range' ? Number(b.dataset.v) : b.dataset.v;
        draw();
      });
    }
    draw();
  }

  // -- gold graph: exact gold at the minute under the pointer ------------------------------
  // The chart is drawn server-side in a 720-wide viewBox with 40 px on the left and 8 on the
  // right (views.gold_chart); the pointer's x maps back to a minute on the same scale.
  const hideGold = (wrap) => { wrap.classList.toggle('hover', false); $('.gold-tip', wrap).hidden = true; $('.gold-cursor', wrap).hidden = true; };
  document.addEventListener('mousemove', (e) => {
    const wrap = e.target.closest('.gold-wrap');
    for (const other of $$('.gold-wrap.hover')) if (other !== wrap) hideGold(other);
    if (!wrap) return;
    const data = wrap._gold || (wrap._gold = JSON.parse(wrap.dataset.gold));
    const series = data.series;
    if (!series || series.length < 2) return;
    const svg = $('svg', wrap), box = svg.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * 720;
    const i = Math.max(0, Math.min(series.length - 1, Math.round(((x - 40) / (720 - 48)) * (series.length - 1))));
    const m = series[i];
    const k = (v) => (v / 1000).toFixed(1) + 'k';
    const lead = m.diff === 0 ? 'Even' : `${m.diff > 0 ? 'Blue' : 'Red'} +${k(Math.abs(m.diff))}`;
    const yours = data.team ? (data.team === 100 ? m.diff : -m.diff) : null;
    let html = `<b>Minute ${m.minute}</b><span>Blue ${k(m.blue)} &middot; Red ${k(m.red)} &middot; ${lead}</span>`;
    if (m.me != null) {
      html += `<span class="you">You: ${m.me.toLocaleString()} gold</span>`;
      if (m.opp != null) {
        const d = m.me - m.opp;
        html += `<span>${esc(data.opp)}: ${m.opp.toLocaleString()} (you ${d >= 0 ? '+' : ''}${d.toLocaleString()})</span>`;
      }
    }
    if (yours != null) html += `<span class="${yours >= 0 ? 'up' : 'down'}">Your team ${yours >= 0 ? 'ahead' : 'behind'} by ${Math.abs(yours).toLocaleString()}</span>`;
    const tip = $('.gold-tip', wrap), cur = $('.gold-cursor', wrap);
    tip.innerHTML = html;
    const px = ((40 + (720 - 48) * (i / (series.length - 1))) / 720) * box.width;
    cur.style.left = px + 'px';
    tip.style.left = Math.max(0, Math.min(px + 12, box.width - 250)) + 'px';
    tip.hidden = false;
    cur.hidden = false;
    wrap.classList.toggle('hover', true);
  });

  // Buttons that reload the page (no inline handlers: the content security policy forbids them).
  document.addEventListener('click', (e) => { if (e.target.closest('[data-reload]')) location.reload(); });

  // -- win chance: blue's chance at the moment under the pointer ----------------------------
  // Drawn server-side in a 720-wide viewBox with 40 px on the left and 8 on the right
  // (views.win_chart); x maps back to a second of the game on the same scale.
  const hideWin = (wrap) => { wrap.classList.toggle('hover', false); $('.gold-tip', wrap).hidden = true; $('.gold-cursor', wrap).hidden = true; };
  document.addEventListener('mousemove', (e) => {
    const wrap = e.target.closest('.win-wrap');
    for (const other of $$('.win-wrap.hover')) if (other !== wrap) hideWin(other);
    if (!wrap) return;
    const data = wrap._win || (wrap._win = JSON.parse(wrap.dataset.win));
    const series = data.series;
    if (!series || series.length < 2 || !data.end) return;
    const svg = $('svg', wrap), box = svg.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * 720;
    const sec = Math.max(0, Math.min(data.end, ((x - 40) / (720 - 48)) * data.end));
    let point = series[0];
    for (const p of series) { if (p[0] <= sec) point = p; else break; }
    const blue = point[1], clock = `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, '0')}`;
    let html = `<b>${clock}</b><span>Blue ${Math.round(blue)}% &middot; Red ${Math.round(100 - blue)}%</span>`;
    if (data.team) {
      const mine = data.team === 100 ? blue : 100 - blue;
      html += `<span class="${mine >= 50 ? 'up' : 'down'}">Your team: ${Math.round(mine)}% to win</span>`;
    }
    const tip = $('.gold-tip', wrap), cur = $('.gold-cursor', wrap);
    tip.innerHTML = html;
    const px = ((40 + (720 - 48) * (sec / data.end)) / 720) * box.width;
    cur.style.left = px + 'px';
    tip.style.left = Math.min(Math.max(px + 12, 0), box.width - 250) + 'px';
    tip.hidden = false;
    cur.hidden = false;
    wrap.classList.toggle('hover', true);
  });

  // Delegate so game details loaded from a profile work just like standalone games.
  function inspectWin(slider) {
    const review = slider.closest('.win-review');
    const wrap = review.previousElementSibling;
    const data = wrap._win || (wrap._win = JSON.parse(wrap.dataset.win));
    const sec = slider.valueAsNumber;
    let point = data.series[0];
    for (const sample of data.series) {
      if (sample[0] > sec) break;
      point = sample;
    }
    const blue = Math.round(point[1]);
    const clock = Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0');
    const label = clock + ' \u00b7 Blue ' + blue + '% \u00b7 Red ' + (100 - blue) + '%';
    $('output', review).textContent = label;
    slider.setAttribute('aria-valuetext', label);
    hideWin(wrap);
    let marker = $('.win-marker', wrap);
    if (!marker) {
      marker = document.createElement('i');
      marker.className = 'gold-cursor win-marker';
      wrap.append(marker);
    }
    marker.style.left = (40 + 672 * sec / data.end) / 7.2 + '%';
  }
  document.addEventListener('input', e => {
    if (e.target.matches('.win-controls input')) inspectWin(e.target);
  });
  function selectPlay(select) {
    const review = select.closest('.win-review');
    const option = select.selectedOptions[0];
    const {before, after, how, turn} = option.dataset;
    const button = $('[data-jump-win]', review);
    button.dataset.jumpWin = Math.ceil(Number(option.value) / 1000);
    button.textContent = 'Jump to ' + option.textContent.split(' ')[0];
    $('.play-change', review).textContent =
      (turn === '1' ? 'Turning point \u00b7 ' : '') + 'Blue ' + Math.round(before) + '% \u2192 ' + Math.round(after) + '%' + (how ? ' \u00b7 ' + how : '');
    const slider = $('input', review);
    slider.value = button.dataset.jumpWin;
    inspectWin(slider);
  }
  document.addEventListener('change', e => {
    if (e.target.matches('.play-select select')) selectPlay(e.target);
  });
  document.addEventListener('click', e => {
    const jump = e.target.closest('[data-jump-win], [data-rewind]');
    const wrap = e.target.closest('.win-wrap');
    if (!jump && !wrap) return;
    const review = jump ? jump.closest('.win-review') : wrap.nextElementSibling;
    if (!review?.matches('.win-review')) return;
    const slider = $('input', review);
    if (jump) {
      const target = Number($('[data-jump-win]', review).dataset.jumpWin);
      slider.value = jump.hasAttribute('data-rewind') ? Math.max(0, target - 60) : target;
      slider.focus({preventScroll: true});
    } else {
      const mark = e.target.closest('[data-play-ms]');
      const select = $('.play-select select', review);
      if (mark && select) {
        select.value = mark.dataset.playMs;
        if (select.selectedIndex >= 0) return selectPlay(select);
      }
      const box = $('svg', wrap).getBoundingClientRect();
      slider.value = Math.round(((e.clientX - box.left) / box.width * 720 - 40) / 672 * slider.max);
    }
    inspectWin(slider);
  });

  // -- high-elo map: the game minute by minute on the minimap -------------------------------
  async function loadMap(pane) {
    pane.dataset.loaded = '1';
    pane.innerHTML = '<div class="empty"><span class="spinner"></span><p>Replaying the game against high-elo play...</p></div>';
    let data;
    try {
      const r = await fetch(pane.dataset.mapUrl);
      if (!r.ok) throw new Error();
      data = await r.json();
    } catch { pane.innerHTML = '<div class="empty">Could not load the map for this game.</div>'; delete pane.dataset.loaded; return; }
    const last = data.minutes.length - 1;
    const start = data.first ?? Math.min(3, last);
    const ticks = data.minutes.map((m) => m.advice && ['moment', 'good'].includes(m.advice.kind)
      ? `<i class="${m.advice.kind}" style="left:${(100 * m.minute) / Math.max(1, last)}%" title="Minute ${m.minute}"></i>` : '').join('');
    pane.innerHTML = `
      <div class="hmap">
        <div class="replay-tools">
          <label>Speed <select class="rw-speed"><option value=".5">0.5&times;</option><option value="1" selected>1&times;</option><option value="2">2&times;</option><option value="4">4&times;</option></select></label>
          <label>Trail <select class="rw-route"><option value="">Off</option><option value="me">My path</option><option value="jg">Junglers</option></select></label>
          <select aria-label="Jump to event" class="rw-events"><option value="">Jump to event</option></select>
          <span class="rw-motion">Recorded positions</span>
        </div>
        <div class="hmap-stage">
          <img class="bg" src="${esc(data.map)}" alt="Summoner's Rift">
          <svg class="arrows" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <defs>
              <marker id="ah-you" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" class="you"/></marker>
              <marker id="ah-pro" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" class="pro"/></marker>
            </defs>
            <g class="rw-lines"></g>
            <line class="you" marker-end="url(#ah-you)"/><line class="pro" marker-end="url(#ah-pro)"/>
          </svg>
          <div class="pits"><i class="pit dragon" data-tip="Dragon is up" hidden></i><i class="pit baron" data-tip="Baron is up" hidden></i><i class="pit herald" data-tip="Voidgrubs or Rift Herald are up" hidden></i></div>
          <div class="events"></div>
          <div class="dots">${data.players.map((p) => `<div class="dot t${p.team}${p.me ? ' me' : ''}" data-pid="${p.pid}" data-tip="${esc(p.name)}&#10;${esc(p.champion)}${p.role ? ' · ' + esc(p.role) : ''}"><img src="${esc(p.icon)}" alt=""></div>`).join('')}</div>
        </div>
        <div class="hmap-side">
          <div class="clock"><b>Minute <span class="min"></span></b><span class="kind"></span></div>
          <div class="state"></div>
          <div class="said"></div>
          <div class="why"></div>
          <div class="opts"></div>
          <div class="feed"></div>
          <div class="rw-items"></div>
          <div class="hmap-sum">${data.compared
            ? `<span><b>${data.agreement}%</b> of minutes ${data.first} to ${data.last} matched the most common high-elo choice</span><span><b>${data.moments}</b> key moment${data.moments === 1 ? '' : 's'} where you went against a strong consensus</span><span class="muted">Compared with ${data.games ? Number(data.games).toLocaleString() + ' ' : ''}Grandmaster and Challenger games in the ${esc(data.role.toLowerCase())} role. Shares are how often those players chose each option in similar spots, not a guarantee it would have worked.</span>`
            : '<span class="muted">No high-elo model covers this role yet, so this is a replay of positions, kills and objectives only.</span>'}</div>
          <div class="legend"><span><i class="l-you"></i>your move to the next minute</span><span><i class="l-pro"></i>most common high-elo choice</span></div>
        </div>
        <div class="hmap-controls">
          <button class="btn play" type="button" aria-label="Play">&#9654;</button>
          <button class="btn step" data-d="-1" type="button" aria-label="Previous minute">&lsaquo;</button>
          <div class="track"><div class="ticks">${ticks}</div><input type="range" min="0" max="${last}" value="${start}" aria-label="Minute"></div>
          <button class="btn step" data-d="1" type="button" aria-label="Next minute">&rsaquo;</button>
          <span class="keys"><button class="btn kprev" type="button" aria-label="Previous key moment">&lsaquo; Key moment</button><span class="kcount"></span><button class="btn knext" type="button" aria-label="Next key moment">Key moment &rsaquo;</button></span>
        </div>
      </div>`;
    const controls = $('.replay-tools', pane);
    const jumps = $('.rw-events', pane);
    const route = $('.rw-route', pane);
    const speed = $('.rw-speed', pane);
    const motion = $('.rw-motion', pane);
    const items = data.items || [];
    const deaths = data.deaths || [];
    function reviewDeath(d) {
      stop();
      show(d.minute);
      const card = $$('.rw-death', pane).find(el => el.dataset.stamp === String(d.timestamp))
        || $('.rw-death', pane);
      card?.focus({preventScroll:true});
      card?.scrollIntoView({block:'nearest'});
    }
    const events = [...items, ...(data.fights || []), ...deaths];
    for (const m of data.minutes) {
      for (const e of m.events || []) if (e.text && (e.kind !== 'kill' || e.mine)) {
        events.push({ minute: m.minute, label: e.text });
      }
    }
    for (const e of events.sort((a,b) => a.minute-b.minute)) jumps.add(new Option(e.label, e.minute));
    jumps.hidden = !events.length;
    if (deaths.length) {
      const rewind = document.createElement('button');
      rewind.className = 'btn rw-rewind';
      rewind.type = 'button';
      rewind.textContent = 'Review deaths (' + deaths.length + ')';
      rewind.addEventListener('click', () => {
        stop();
        const next = deaths.find(d => d.minute > Number(range.value)) || deaths[0];
        reviewDeath(next);
      });
      controls.append(rewind);
    }
    const range = $('input[type=range]', pane);
    if (data.stops?.length) {
      const nav = document.createElement('div');
      nav.className = 'rw-stops';
      const note = document.createElement('p');
      note.textContent = 'Review ' + data.champion + ' decisions. Percentages show model estimates of high-elo choices. A different choice can still be right.';
      nav.append(note);
      for (const s of data.stops) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.textContent = s.minute + ':00 ' + s.title + ' \u00b7 ' + s.label + (s.share == null ? '' : ' (' + s.share + '%)');
        btn.addEventListener('click', () => { stop(); show(s.minute); });
        nav.append(btn);
      }
      controls.before(nav);
    }
    function trail(i) {
      const ids = route.value === 'me' ? [data.me] : route.value === 'jg' ? data.junglers || [] : [];
      const lines = $('.rw-lines', pane);
      lines.replaceChildren();
      for (const id of ids) {
        const team = data.players.find(p => p.pid === id)?.team;
        for (let n = Math.max(1, i-4); n <= i; n++) {
          const a = data.minutes[n-1].pos[id], b = data.minutes[n].pos[id];
          if (!a || !b) continue;
          const line = document.createElementNS('http://www.w3.org/2000/svg','line');
          for (const [k,v] of Object.entries({x1:a.x,y1:a.y,x2:b.x,y2:b.y})) line.setAttribute(k,v);
          line.setAttribute('class',team === 100 ? 'blue-trail' : 'red-trail');
          lines.append(line);
        }
      }
      motion.textContent = ids.length ? 'Recorded dots \u00b7 dashed trails estimated over 5 min' : 'Recorded positions';
    }
    route.addEventListener('change', () => { stop(); show(Number(range.value)); });
    jumps.addEventListener('change', () => {
      if (jumps.value !== '') { stop(); show(Number(jumps.value)); jumps.value = ''; }
    });
    const you = $('line.you', pane), pro = $('line.pro', pane);
    const kindText = { moment: 'Key moment', good: 'Matched high elo', agree: 'Most common choice', differ: 'Less common choice', neutral: '' };
    // Minutes where the player went against a strong high-elo consensus, in order. Previous
    // and Next stop at the ends rather than wrapping, so two moments don't flip back and forth.
    const moments = data.minutes.map((m, i) => (m.advice && m.advice.kind === 'moment' ? i : -1)).filter((i) => i >= 0);
    const kprev = $('.kprev', pane), knext = $('.knext', pane), kcount = $('.kcount', pane);
    function showKeys(i) {
      const at = moments.indexOf(i);
      kcount.textContent = at >= 0 ? `${at + 1} of ${moments.length}` : `${moments.length} key moment${moments.length === 1 ? '' : 's'}`;
      kprev.disabled = !moments.some((k) => k < i);
      knext.disabled = !moments.some((k) => k > i);
    }
    function show(i) {
      const m = data.minutes[i];
      range.value = i;
      showKeys(i);
      trail(i);
      $('.rw-items', pane).textContent = items.filter(e => e.minute === i).map(e => e.label).join(' / ');
      $('.min', pane).textContent = m.minute;
      for (const dot of $$('.dot', pane)) {
        const p = m.pos[dot.dataset.pid];
        dot.hidden = !p;
        if (p) { dot.style.left = p.x + '%'; dot.style.top = p.y + '%'; }
      }
      const me = m.pos[String(data.me)];
      const line = (el, to) => {
        if (!me || !to) { el.style.display = 'none'; return; }
        el.style.display = '';
        el.setAttribute('x1', me.x); el.setAttribute('y1', me.y); el.setAttribute('x2', to.x); el.setAttribute('y2', to.y);
      };
      line(you, m.next);
      line(pro, m.advice && m.advice.target);
      $('.events', pane).innerHTML = m.events.map((e) => `<i class="ev ${e.kind} t${e.team}${e.mine ? ' mine' : ''}" style="left:${e.x}%;top:${e.y}%" data-tip="${esc(e.text || e.kind)}"></i>`).join('');
      for (const [name, at] of Object.entries(data.pits || {})) {
        const pit = $(`.pit.${name}`, pane);
        if (pit) { pit.hidden = !(m.up || []).includes(name); pit.style.left = at.x + '%'; pit.style.top = at.y + '%'; }
      }
      const herald = $('.pit.herald', pane);
      if (herald && data.pits) { herald.style.left = data.pits.baron.x + '%'; herald.style.top = data.pits.baron.y + '%'; herald.hidden = !(m.up || []).includes('herald') || (m.up || []).includes('baron'); }
      const st = m.state || {};
      const k1 = (v) => `${v >= 0 ? '+' : '-'}${(Math.abs(v) / 1000).toFixed(1)}k`;
      const timer = (label, mins) => (mins <= 0 ? `<span class="chip up">${label} up</span>` : mins <= 2 ? `<span class="chip soon">${label} in ${Math.floor(mins)}:${String(Math.round((mins % 1) * 60)).padStart(2, '0')}</span>` : '');
      $('.state', pane).innerHTML = `
        <div class="chips2">
          <span class="chip ${st.lead >= 0 ? 'good' : 'bad'}">Team ${k1(st.lead || 0)} gold</span>
          ${st.chance == null ? '' : `<span class="chip">Win chance ${Number(st.chance)}%</span>`}
          ${st.gold_share == null ? '' : `<span class="chip">Your gold share ${Number(st.gold_share)}%</span>`}
          <span class="chip">Dragons ${(st.dragons || [0, 0]).join('-')}</span>
          ${timer('Dragon', st.dragon_in ?? 9)}${m.minute >= 19 ? timer('Baron', st.baron_in ?? 9) : ''}
        </div>
        <div class="you-line">${st.dead ? '<b class="down">You were dead</b>' : `You: <b>level ${st.level ?? '-'}</b> &middot; <b>${st.hp ?? '-'}%</b> health &middot; <b>${(st.unspent || 0).toLocaleString()}</b> gold unspent`}${st.cs_diff != null && st.opp ? ` &middot; <b class="${st.cs_diff >= 0 ? 'up' : 'down'}">${st.cs_diff >= 0 ? '+' : ''}${st.cs_diff}</b> CS vs ${esc(st.opp)}` : ''}${(st.allies_near || st.enemies_near) ? ` &middot; ${st.allies_near} ${st.allies_near === 1 ? 'ally' : 'allies'}, ${st.enemies_near} ${st.enemies_near === 1 ? 'enemy' : 'enemies'} near` : ''}</div>`;
      const feed = [];
      for (const d of deaths.filter(d => d.minute === i)) {
        feed.push(`<div class="rw-death" tabindex="-1" data-stamp="${esc(d.timestamp)}">
          <h5>${esc(d.label)} &middot; snapshot at ${esc(d.snapshot)}</h5>
          ${d.facts.map(f => '<p>'+esc(f)+'</p>').join('')}
          <p><b>${esc(d.prompt)}</b></p></div>`);
      }
      for (const fight of (data.fights || []).filter(f => f.minute === i)) {
        const stats = fight.personal, lead = fight.lead;
        const signed = n => (n > 0 ? '+' : '') + Number(n).toLocaleString();
        const involvement = stats && (stats.kills || stats.deaths || stats.assists)
          ? 'Your K/D/A ' + [stats.kills,stats.deaths,stats.assists].map(Number).join(' / ')
          : 'No recorded kill, death or assist for you';
        feed.push(`<section class="rw-fight">
          <h5>${esc(fight.label)} through ${esc(fight.end)}</h5>
          ${stats ? `<p><b>${involvement}</b></p>` : ''}
          <p>Allies: ${esc(fight.allies.join(', '))}<br>Enemies: ${esc(fight.enemies.join(', '))}</p>
          ${fight.shutdown || fight.enemy_shutdown ? `<p>Shutdown gold &middot; Your team ${Number(fight.shutdown || 0)} &middot; Enemy ${Number(fight.enemy_shutdown || 0)}</p>` : ''}
          ${lead ? `<p>Team gold lead <b>${signed(lead.before)} &rarr; ${signed(lead.after)}</b> (${signed(lead.change)})</p>
            <p class="muted small">${esc(lead.start)} to ${esc(lead.end)} across the whole map, including farm and objectives.</p>` : ''}
          ${fight.sequence?.length ? `<details><summary>Kill order (${fight.sequence.length})</summary>
            <ol>${fight.sequence.map(e => `<li><b>${esc(e.time)}</b> &middot; ${e.ally ? 'Ally' : 'Enemy'} ${esc(e.killer)} killed ${esc(e.victim)}
              ${e.assists.length ? `<br>Assisted by ${esc(e.assists.join(', '))}` : ''}</li>`).join('')}</ol>
          </details>` : ''}
          <p class="muted small">Nearby kills are grouped into estimated fights. Only credited kills, assists and deaths identify participants.</p>
        </section>`);
        if (fight.followups?.length) {
          feed.push(`<h5>Objectives in the next 60 seconds</h5><ul>${
            fight.followups.map(text => '<li>'+esc(text)+'</li>').join('')
          }</ul><p class="muted small">Shown by timing. The fight may not have caused these outcomes.</p>`);
        }
      }
      if ((m.this_minute || []).length) feed.push(`<h5>This minute</h5><ul>${m.this_minute.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`);
      if (m.advice && (m.advice.next || []).length) {
        const lc = m.advice.lead_change;
        feed.push(`<h5>What happened next</h5><ul>${m.advice.next.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`
          + (lc ? `<p class="lc">Your team's gold lead went from <b>${k1(lc.from)}</b> to <b class="${lc.to - lc.from >= 0 ? 'up' : 'down'}">${k1(lc.to)}</b> over the next ${lc.minutes} minutes.</p>` : ''));
      }
      $('.feed', pane).innerHTML = feed.join('');
      const a = m.advice;
      const kind = $('.kind', pane);
      kind.className = 'kind ' + (a ? a.kind : '');
      kind.textContent = a ? kindText[a.kind] : '';
      if (!a) {
        $('.said', pane).innerHTML = data.compared && (m.minute < data.first || m.minute > data.last)
          ? `<p class="muted">${m.minute < data.first ? 'The comparison starts at minute ' + data.first + ', once players have left base.' : 'The high-elo models were trained on minutes ' + data.first + ' to ' + data.last + ' of their games; later minutes show the game state and what happened.'}</p>` : '';
        $('.opts', pane).innerHTML = '';
        $('.why', pane).innerHTML = '';
        return;
      }
      $('.why', pane).innerHTML = ((a.why || []).length
        ? `<h5>${a.kind === 'moment' || a.kind === 'differ' ? `Why ${esc(a.best.toLowerCase())} fit this moment` : 'What the game looked like'}</h5><ul>${a.why.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : '')
        + (pane.dataset.ask && (a.kind === 'moment' || a.kind === 'differ')
          ? `<div class="ask" data-minute="${i}">${asked[i] ? asked[i] : `<button class="btn ask-btn" type="button">Ask the coach about this minute</button>`}</div>` : '');
      $('.said', pane).innerHTML = `<p>You <b>${esc(a.did)}</b>${a.did_share != null ? ` &middot; <span class="share">${a.did_share}%</span> of high-elo players did this here` : ''}.</p>`
        + (a.kind === 'moment' || a.kind === 'differ' ? `<p>Most chose <b class="pro-text">${esc(a.best.toLowerCase())}</b> (${a.best_share}%).</p>` : '');
      $('.opts', pane).innerHTML = a.options.map((o) => `<div class="opt${o.mine ? ' mine' : ''}"><span>${esc(o.label)}${o.mine ? ' <em>you</em>' : ''}</span><div class="bar"><i style="width:${o.share}%"></i></div><b>${o.share}%</b></div>`).join('');
      if (a.comparison?.length === 2) {
        const [mine, alt] = a.comparison;
        const gold = n => (n > 0 ? '+' : '') + n.toLocaleString();
        $('.opts', pane).insertAdjacentHTML('beforeend', `<section class="action-outlook">
          <h4>Three minutes after the play</h4>
          <table aria-label="Estimated outcomes in similar high-elo games">
            <thead><tr><th scope="col">Estimate</th><th scope="col">${esc(mine.label)} (you)</th><th scope="col">${esc(alt.label)}</th></tr></thead>
            <tbody>
              <tr><th scope="row">Team takes objective</th><td>${mine.objective}%</td><td>${alt.objective}%</td></tr>
              <tr><th scope="row">You die</th><td>${mine.death}%</td><td>${alt.death}%</td></tr>
              <tr><th scope="row">Change in gold lead</th><td>${gold(mine.gold)}</td><td>${gold(alt.gold)}</td></tr>
            </tbody>
          </table>
          <p>Estimates from similar high-elo games. Other differences between those games can affect the outcome.</p>
        </section>`);
      }
    }
    let timer = null;
    const stop = () => {
      if (timer !== null) cancelAnimationFrame(timer);
      timer = null;
      $('.play', pane).innerHTML = '&#9654;';
      $('.play', pane).setAttribute('aria-label', 'Play');
      if (motion.dataset.moving) {
        delete motion.dataset.moving;
        show(Number(range.value));
      }
    };
    // AI notes for single minutes, kept so moving the slider back shows them again.
    const asked = {};
    pane.addEventListener('click', async (e) => {
      const btn = e.target.closest('.ask-btn');
      if (!btn) return;
      const box = btn.closest('.ask'), minute = Number(box.dataset.minute);
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner"></span> Asking the coach...';
      try {
        const r = await fetch(`${pane.dataset.mapUrl}/${minute}/explain`, { method: 'POST' });
        const note = await r.json();
        if (!r.ok) throw new Error(note.detail || 'failed');
        asked[minute] = `<div class="coach-note">${note.explanation ? `<p>${esc(note.explanation)}</p>` : ''}${note.tip ? `<p class="tip"><b>Next time:</b> ${esc(note.tip)}</p>` : ''}<span class="muted small">AI coach, from the facts above; every number is checked against them.</span></div>`;
        box.innerHTML = asked[minute];
      } catch (err) {
        box.innerHTML = `<p class="muted small">${esc(friendly(String(err.message || err)))}</p>`;
      }
    });
    range.addEventListener('input', () => { stop(); show(Number(range.value)); });
    $('.play', pane).addEventListener('click', () => {
      if (timer !== null) return stop();
      $('.play', pane).innerHTML = '&#10074;&#10074;';
      if (Number(range.value) >= last) show(0);
      $('.play', pane).setAttribute('aria-label', 'Pause');
      let time = performance.now(), progress = 0;
      const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
      const dots = $$('.dot', pane);
      function frame(now) {
        const i = Number(range.value);
        if (document.hidden || !pane.getClientRects().length || i >= last) return stop();
        progress += Math.max(0, now-time)*Number(speed.value)/1100;
        time = now;
        if (progress >= 1) {
          progress = 0;
          delete motion.dataset.moving;
          show(i+1);
          if (i+1 === last) return stop();
        } else if (!reduced) {
          motion.dataset.moving = '1';
          motion.textContent = 'Estimated movement between snapshots';
          for (const dot of dots) {
            const a = data.minutes[i].pos[dot.dataset.pid], b = data.minutes[i+1].pos[dot.dataset.pid];
            if (!a || !b) continue;
            dot.style.left = (a.x + progress*(b.x-a.x)) + '%';
            dot.style.top = (a.y + progress*(b.y-a.y)) + '%';
          }
        }
        timer = requestAnimationFrame(frame);
      }
      timer = requestAnimationFrame(frame);
    });
    for (const b of $$('.step', pane)) b.addEventListener('click', () => { stop(); show(Math.min(last, Math.max(0, Number(range.value) + Number(b.dataset.d)))); });
    knext.addEventListener('click', () => {
      stop();
      const now = Number(range.value);
      const next = moments.find((k) => k > now);
      if (next !== undefined) show(next);
    });
    kprev.addEventListener('click', () => {
      stop();
      const now = Number(range.value);
      const prev = moments.filter((k) => k < now).pop();
      if (prev !== undefined) show(prev);
    });
    if (!moments.length) $('.keys', pane).hidden = true;
    show(start);
    if (pane.closest('.detail-root')) {
      pane.addEventListener('review-death', () => {
        const stamp = deathStamp();
        if (!stamp) return;
        $('.rw-unavailable', pane)?.remove();
        const entry = deaths.find(d => d.timestamp === stamp);
        if (entry) return reviewDeath(entry);
        const note = document.createElement('p');
        note.className = 'rw-unavailable';
        note.setAttribute('role','status');
        note.textContent = 'No reliable snapshot before this death. Choose another moment below.';
        pane.prepend(note);
        note.scrollIntoView({block:'nearest'});
      });
      pane.dispatchEvent(new Event('review-death'));
    }
  }

  function deathStamp() {
    const match = /^#death-([1-9][0-9]{0,8})$/.exec(location.hash);
    return match ? Number(match[1]) : null;
  }
  function openDeath() {
    if (!deathStamp()) return;
    const root = $('.detail-root');
    if (!root) return;
    const tab = $('.d-tabs button[data-pane="map"]', root);
    const pane = $('.d-pane[data-map-url]', root);
    if (tab && pane) {
      tab.click();
      pane.dispatchEvent(new Event('review-death'));
    } else {
      if ($('.rw-unavailable', root)) return;
      const note = document.createElement('p');
      note.className = 'rw-unavailable';
      note.textContent = 'Map replay is unavailable for this match. The match summary is below.';
      root.prepend(note);
    }
  }
  window.addEventListener('hashchange', openDeath);
  openDeath();

  // -- why a matchup is good or bad ------------------------------------------------------
  let whyBox = null;
  function whyModal() {
    if (whyBox) return whyBox;
    whyBox = document.createElement('div');
    whyBox.className = 'why-modal';
    whyBox.setAttribute('role', 'dialog');
    whyBox.setAttribute('aria-modal', 'true');
    whyBox.innerHTML = '<div class="box"><button class="x" type="button" aria-label="Close">&times;</button><div class="body"></div></div>';
    document.body.append(whyBox);
    const close = () => whyBox.classList.remove('open');
    whyBox.addEventListener('click', (e) => { if (e.target === whyBox || e.target.closest('.x')) close(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
    return whyBox;
  }
  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-why]');
    if (!btn) return;
    const box = whyModal(), body = $('.body', box);
    const [i1, i2] = (btn.dataset.icons || '').split(' ');
    const head = `<div class="head"><img src="${esc(i1)}" alt=""><span class="vs-word">vs</span><img src="${esc(i2)}" alt=""><h3>${esc(btn.dataset.title)}</h3></div>`;
    body.innerHTML = head + '<div class="empty"><span class="spinner"></span><p>Reading both kits and the lane numbers... a new matchup takes about 20 seconds the first time.</p></div>';
    box.classList.add('open');
    try {
      const r = await fetch(btn.dataset.why, { method: 'POST' });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'failed');
      const ev = data.evidence || [];
      const evText = Object.fromEntries(ev.map((x) => [x.id, x.text]));
      const out = data.output;
      const g = data.glance || {};
      const signed = (v) => (v == null ? '-' : (v > 0 ? '+' : '') + Number(v).toLocaleString());
      let html = head;
      if (g.games) {
        html += `<div class="glance">
          <div><span>Record</span><b class="${g.win_rate >= 50 ? 'up' : 'down'}">${g.wins}-${g.games - g.wins}</b><small>${g.win_rate}% &middot; usually ${g.usual ?? '-'}%</small></div>
          <div><span>Gold at 10</span><b class="${(g.gold10 || 0) >= 0 ? 'up' : 'down'}">${signed(g.gold10)}</b><small>average lead</small></div>
          <div><span>Gold at 15</span><b class="${(g.gold15 || 0) >= 0 ? 'up' : 'down'}">${signed(g.gold15)}</b><small>average lead</small></div>
          <div><span>Died by 10</span><b>${g.died10 ?? '-'}%</b><small>them ${g.opp_died10 ?? '-'}%</small></div>
        </div>`;
      }
      if (out) {
        if (out.verdict) html += `<p class="verdict">${esc(out.verdict)}</p>`;
        html += (out.points || []).map((p) => `<div class="reason"><b>${esc(p.title)}</b> <span>${esc(p.explanation)}</span>${(p.evidence_ids || []).map((id) => `<i data-tip="${esc(id)}&#10;${esc(evText[id] || '')}">${esc(id)}</i>`).join('')}</div>`).join('');
        if ((out.tips || []).length) html += `<ul class="tips">${out.tips.map((t) => `<li>${esc(t)}</li>`).join('')}</ul>`;
      } else {
        html += `<p class="muted small">${esc(data.note || 'No explanation available.')}</p>`;
      }
      html += `<details><summary>Evidence (${ev.length} items)</summary><ol class="ev">${ev.map((x) => `<li><b>${esc(x.id)}</b>${esc(x.text)}</li>`).join('')}</ol></details>`;
      const page = btn.dataset.why.replace(/^\/api\/champions\/([^/]+)\/matchups\//, '/matchups/$1/');
      html += `<div class="foot">${out ? 'Written by AI from this evidence; every number is checked against it. ' : ''}${location.pathname.startsWith('/matchups/') ? '' : `<a href="${esc(page)}">Full matchup page, with Master+ games to study &rarr;</a>`}</div>`;
      body.innerHTML = html;
    } catch (err) {
      body.innerHTML = head + `<div class="empty">${esc(friendly(String(err.message || err)))}</div>`;
    }
  });

  // -- recap heatmap: games by weekday and time of day, in the visitor's own time zone --------
  for (const box of $$('.heatmap')) {
    const played = JSON.parse(box.dataset.played || '[]');
    const days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
    const blocks = ['0-4', '4-8', '8-12', '12-16', '16-20', '20-24'];
    const grid = days.map(() => blocks.map(() => [0, 0]));
    for (const [t, win] of played) {
      const d = new Date(t);
      const cell = grid[(d.getDay() + 6) % 7][Math.floor(d.getHours() / 4)];
      cell[0] += 1; cell[1] += win;
    }
    const most = Math.max(1, ...grid.flat().map((c) => c[0]));
    let html = '<span></span>' + blocks.map((b) => `<span class="lab">${b}h</span>`).join('');
    days.forEach((day, i) => {
      html += `<span class="lab">${day}</span>`;
      grid[i].forEach(([n, w], j) => {
        if (!n) { html += '<span class="cell"></span>'; return; }
        const rate = w / n, alpha = (0.25 + 0.75 * n / most).toFixed(2);
        const colour = rate >= 0.5 ? `rgba(78,161,255,${alpha})` : `rgba(255,100,100,${alpha})`;
        html += `<span class="cell" style="background:${colour}" data-tip="${day} ${blocks[j]}h&#10;${n} games, ${Math.round(100 * rate)}% won">${n}</span>`;
      });
    });
    box.innerHTML = html + '<span class="note">Blue: won at least half; red: lost more. Stronger colour means more games.</span>';
  }

  // -- keyboard: j/k move through the match history, Enter opens a game, g its page, ? help --
  let cursor = -1;
  const historyTools = $('.history-tools');
  const matchList = $('#match-list');
  if (historyTools && matchList) {
    const [result, award, role] = $$('select', historyTools);
    const reset = $('button', historyTools);
    const preferences = store.get('rw-history-v1', {}) || {};
    const restore = (field, value) => {
      if ([...field.options].some(o => o.value === value)) field.value = value;
    };
    restore(role, preferences.role);
    restore(result, preferences.result);
    function saveFilters() {
      store.set('rw-history-v1', {role: role.value, result: result.value, award: award.value});
    }
    const output = $('output', historyTools);
    function applyHistory() {
      cursor = -1;
      const filtering = !!(result.value || award.value || role.value);
      let shown = 0, total = 0;
      const days = new Map();
      for (const group of $$('.day-group', matchList)) {
        if (!days.has(group.dataset.day)) days.set(group.dataset.day, []);
        days.get(group.dataset.day).push(group);
        for (const game of $$('article.match', group)) {
          game.classList.remove('kb');
          game.hidden = !!((result.value && result.value !== game.dataset.outcome) ||
            (role.value && role.value !== game.dataset.role) ||
            (award.value && !game.dataset.awards.split('|').includes(award.value)));
          if (!game.hidden) shown++;
          total++;
        }
      }
      for (const groups of days.values()) {
        const matches = groups.flatMap(group => $$('article.match:not([hidden])', group));
        const visible = matches.length > 0;
        const wins = matches.filter(game => game.dataset.outcome === 'win').length;
        const losses = matches.filter(game => game.dataset.outcome === 'loss').length;
        groups.forEach((group, i) => {
          group.hidden = !visible || (i > 0 && !$('article.match:not([hidden])', group));
          const summary = $('.day-sum', group);
          if (summary) {
            const count = document.createTextNode(`${matches.length} ${matches.length === 1 ? 'game' : 'games'} \u00b7 `);
            const w = document.createElement('span'), l = document.createElement('span');
            w.className = 'win-text';
            l.className = 'loss-text';
            w.textContent = wins + 'W';
            l.textContent = losses + 'L';
            summary.replaceChildren(count, w, ' ', l);
          }
        });
      }
      reset.disabled = !filtering;
      output.textContent = shown ? `${shown} of ${total} loaded games` : 'No matches in loaded games. Reset filters or load older games.';
    }
    function refreshHistory() {
      const awards = new Map();
      for (const g of $$('article.match', matchList)) {
        for (const label of g.dataset.awards.split('|')) {
          if (label && !label.startsWith('Team #')) awards.set(label, (awards.get(label) || 0) + 1);
        }
      }
      const value = award.value;
      award.replaceChildren(new Option('All awards', ''));
      for (const [label, count] of [...awards].sort((a,b) => b[1]-a[1] || a[0].localeCompare(b[0]))) {
        award.add(new Option(`${label} (${count})`, label));
      }
      award.value = value;
      applyHistory();
    }
    historyTools.hidden = false;
    historyTools.addEventListener('change', () => { saveFilters(); applyHistory(); });
    reset.addEventListener('click', () => { role.value = result.value = award.value = ''; saveFilters(); applyHistory(); });
    new MutationObserver(refreshHistory).observe(matchList, { childList: true });
    refreshHistory();
    restore(award, preferences.award);
    applyHistory();
  }
  const typing = (el) => el && (el.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName));
  const helpBox = () => {
    let box = $('#keys-help');
    if (!box) {
      box = document.createElement('div');
      box.id = 'keys-help';
      box.className = 'keys-help';
      box.innerHTML = '<div class="box"><b>Keyboard shortcuts</b>'
        + '<div><kbd>j</kbd> <kbd>k</kbd><span>next / previous game</span></div>'
        + '<div><kbd>Enter</kbd><span>open or close the game</span></div>'
        + '<div><kbd>g</kbd><span>the game\'s own page</span></div>'
        + '<div><kbd>/</kbd><span>find a player</span></div>'
        + '<div><kbd>?</kbd><span>this help</span></div></div>';
      box.addEventListener('click', () => box.classList.remove('open'));
      document.body.append(box);
    }
    return box;
  };
  document.addEventListener('keydown', (e) => {
    if (e.target.closest('.match-honours, .rs, .history-tools') || (e.key === 'Enter' && e.target.closest('button, a')) || typing(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === '?') { helpBox().classList.toggle('open'); return; }
    if (e.key === 'Escape') { $('#keys-help')?.classList.remove('open'); return; }
    const games = $$('#match-list .match:not([hidden])');
    if (!games.length) return;
    if (e.key === 'j' || e.key === 'k') {
      cursor = Math.max(0, Math.min(games.length - 1, cursor + (e.key === 'j' ? 1 : -1)));
      games.forEach((g, i) => g.classList.toggle('kb', i === cursor));
      games[cursor].scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
      e.preventDefault();
    } else if (e.key === 'Enter' && cursor >= 0 && games[cursor]) {
      $('.m-expand', games[cursor])?.click();
      e.preventDefault();
    } else if (e.key === 'g' && cursor >= 0 && games[cursor]) {
      const src = $('.m-expand', games[cursor])?.dataset.detail || '';
      const m = src.match(/^\/fragments\/players\/([^/]+)\/([^/]+)\/matches\/([^/?]+)/);
      if (m) location.href = `/games/${m[3]}?as=${m[1]}/${m[2]}`;
    }
  });

  // -- where the player dies: loaded when the panel scrolls into view -----------------------
  for (const panel of $$('[data-deathmap]')) {
    const state = { filter: 'death', phase: 'all' };
    let data = null;
    const body = $('.dm-body', panel);
    const tools = document.createElement('div');
    tools.className = 'dm-tools';
    tools.innerHTML = `<label>Area <select aria-label="Map area"></select></label>
      <button class="btn" type="button" aria-pressed="false">Density</button>
      <span role="status"></span>`;
    tools.hidden = true;
    body.before(tools);
    const area = $('select', tools), density = $('button', tools), status = $('span', tools);
    const games = points => new Set(points.map(p => p.game)).size;
    const draw = () => {
      if (!data) return;
      tools.hidden = false;
      const filtered = data.points.filter(p => {
        const phase = p.minute < 15 ? 'early' : p.minute < 25 ? 'mid' : 'late';
        return (state.filter === 'all' || p.kind === state.filter) &&
          (state.phase === 'all' || phase === state.phase);
      });
      const groups = new Map();
      for (const p of filtered) {
        if (!p.zone) continue;
        if (!groups.has(p.zone)) groups.set(p.zone, []);
        groups.get(p.zone).push(p);
      }
      const zones = [...groups].sort((a,b) => b[1].length - a[1].length || a[0].localeCompare(b[0]));
      const selected = groups.has(area.value) ? area.value : '';
      area.replaceChildren(new Option('All areas',''), ...zones.map(([zone]) => new Option(zone,zone)));
      area.value = selected;
      area.disabled = !zones.length;
      const pts = groups.get(selected) || filtered;
      const heat = density.getAttribute('aria-pressed') === 'true';
      const deaths = pts.filter(p => p.kind === 'death').length;
      const kills = pts.length - deaths;
      const counts = [];
      if (state.filter !== 'kill') counts.push(deaths + (deaths === 1 ? ' death' : ' deaths'));
      if (state.filter !== 'death') counts.push(kills + (kills === 1 ? ' kill' : ' kills'));
      status.textContent = counts.join(' and ') + (pts.length && pts.every(p=>p.game != null)
        ? ' across ' + games(pts) + ' of ' + data.games + ' games' : '');
      const rows = zones.map(([zone, points]) => {
        const share = Math.round(100 * points.length / filtered.length);
        const n = games(points);
        return `<div class="dz${zone === selected ? ' selected' : ''}">
          <span>${esc(zone)}<small>${points.length} in ${n} ${n === 1 ? 'game' : 'games'}</small></span>
          <div class="bar"><i style="width:${share}%"></i></div><b>${share}%</b></div>`;
      }).join('');
      const dots = pts.map(p => `<i class="${p.kind === 'death' ? 'death' : 'kill'}"
        style="left:${Number(p.x)}%;top:${Number(p.y)}%"
        data-tip="${p.kind === 'death' ? 'Death' : 'Kill'} at ${Number(p.minute)} min${p.zone ? ' in '+esc(p.zone) : ''}"></i>`).join('');
      body.innerHTML = `<div class="dm-stage${heat ? ' dm-heat' : ''}"><img src="${esc(data.map)}" alt="Summoner's Rift">${dots}</div>
        <div class="dm-side" data-kind="${state.filter}">
          ${!pts.length ? '<p>No recorded events match these filters. Try another phase or event type.</p>' : ''}
          <p>Your base is bottom left. Red marks deaths and blue marks kills at the victim's position.
          ${heat ? 'Brighter areas show overlapping events.' : ''}</p>
          ${rows ? '<h5>Share of '+filtered.length+' selected events across all areas</h5>'+rows : ''}
        </div>`;
      const background = $('.dm-stage img', body);
      background.addEventListener('error', () => {
        background.hidden = true;
        background.parentElement.classList.add('dm-grid');
        const notice = document.createElement('p');
        notice.textContent = 'Map image unavailable. The grid shows relative positions.';
        $('.dm-side', body).prepend(notice);
      }, {once:true});
    };
    area.addEventListener('change', draw);
    density.addEventListener('click', () => {
      density.setAttribute('aria-pressed', String(density.getAttribute('aria-pressed') !== 'true'));
      draw();
    });
    const load = async () => {
      try {
        const r = await fetch(panel.dataset.deathmap);
        if (!r.ok) throw new Error();
        data = await r.json();
        if (!data.points.length) {
          body.innerHTML = '<p class="empty">' + (data.games
            ? 'No kills or deaths with recorded locations in these games.'
            : 'No games with timelines stored yet.') + '</p>';
          return;
        }
        draw();
      } catch { body.innerHTML = '<p class="muted small" style="padding:12px 16px">Could not load the map.</p>'; }
    };
    if ('IntersectionObserver' in window) {
      const seen = new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting)) { seen.disconnect(); load(); } });
      seen.observe(panel);
    } else { load(); }
    for (const nav of $$('[data-dm]', panel)) {
      nav.setAttribute('aria-label', nav.dataset.dm === 'phase' ? 'Game phase' : 'Map events');
      for (const x of $$('button', nav)) x.setAttribute('aria-pressed', String(x.classList.contains('on')));
      nav.addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (!b) return;
        $$('button', nav).forEach((x) => x.classList.toggle('on', x === b));
        for (const x of $$('button', nav)) x.setAttribute('aria-pressed', String(x === b));
        state[nav.dataset.dm] = b.dataset.v;
        draw();
      });
    }
  }

  // -- a game's event log: only the events that involved the player --------------------------
  document.addEventListener('change', (e) => {
    const box = e.target.closest('[data-log-mine]');
    if (!box) return;
    const log = box.closest('.d-pane').querySelector('.event-log');
    log.classList.toggle('only-mine', box.checked);
  });

  // -- copy link ---------------------------------------------------------------------------
  for (const b of $$('[data-copy]')) {
    b.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(location.href); const t = b.innerHTML; b.textContent = 'Copied!'; setTimeout(() => (b.innerHTML = t), 1400); } catch {}
    });
  }

  // -- home: role tabs on the meta preview ----------------------------------------------------
  for (const tabs of document.querySelectorAll('.meta-tabs')) {
    tabs.addEventListener('click', (e) => {
      const b = e.target.closest('[data-meta-role]');
      if (!b) return;
      for (const x of tabs.querySelectorAll('button')) { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', String(x === b)); }
      const role = b.dataset.metaRole;
      for (const t of document.querySelectorAll('.meta-tile')) {
        t.hidden = role ? !(t.dataset.role === role && t.dataset.rtop === '1') : t.dataset.all !== '1';
      }
    });
  }
})();

document.querySelectorAll('.rs-series').forEach(panel => {
  const plot = panel.querySelector('.rs-plot');
  const buttons = Array.from(plot.querySelectorAll('button'));
  const output = panel.querySelector('output');
  const pin = panel.querySelector('.rs-pin');
  const review = panel.querySelector('.rs-review');
  const compare = panel.querySelector('.rs-compare');
  let selected, pinned;
  function renderComparison() {
    pin.disabled = !selected;
    pin.setAttribute('aria-pressed', String(!!pinned));
    pin.textContent = pinned ? 'End comparison' : 'Compare games';
    compare.hidden = !pinned;
    compare.replaceChildren();
    if (!pinned) return;
    if (selected === pinned) {
      compare.textContent = 'Select another bar to compare with this game.';
      return;
    }
    const a = JSON.parse(pinned.dataset.stats), b = JSON.parse(selected.dataset.stats);
    const table = document.createElement('table');
    table.createCaption().textContent = pinned.getAttribute('aria-label') + ' vs. ' + selected.getAttribute('aria-label');
    const add = (row, type, value) => {
      const cell = document.createElement(type);
      cell.textContent = value;
      row.append(cell);
    };
    const head = table.createTHead().insertRow();
    for (const name of ['Per game', 'Pinned', 'Selected']) add(head, 'th', name);
    const body = table.createTBody();
    for (const name of Object.keys(a)) {
      if (a[name] == null && b[name] == null) continue;
      const row = body.insertRow();
      add(row, 'th', name);
      for (const stats of [a,b]) add(row, 'td', stats[name] == null ? '-' :
        stats[name] + (name === 'Kill participation' ? '%' : ''));
    }
    compare.append(table);
    if (pinned.dataset.role !== selected.dataset.role)
      compare.append('Different roles. Compare these numbers with care.');
  }
  pin.addEventListener('click', () => {
    if (pinned) pinned.classList.remove('rs-pinned');
    pinned = pinned ? null : selected;
    pinned?.classList.add('rs-pinned');
    renderComparison();
  });
  function choose(current) {
    selected = current;
    if (pinned?.hidden || !current) {
      pinned?.classList.remove('rs-pinned');
      pinned = null;
    }
    review.hidden = !current?.dataset.game;
    if (review.hidden) review.removeAttribute('href');
    else review.href = current.dataset.game;
    renderComparison();
    for (const button of buttons) button.setAttribute('aria-pressed', String(button === current));
    panel.querySelector('.rs-breakdown').textContent = current?.dataset.breakdown || '';
    output.textContent = current?.getAttribute('aria-label') || 'No rated games in this period.';
  }
  for (const button of buttons) button.addEventListener('click', () => choose(button));
  function filter() {
    const range = panel.querySelector('select').value;
    for (const b of buttons) b.hidden = range !== 'all' && Number(b.dataset.age) >= Number(range);
    choose(buttons.filter(b => !b.hidden).at(-1));
    plot.scrollLeft = plot.scrollWidth;
  }
  panel.querySelector('select').addEventListener('change', filter);
  filter();
});

document.querySelectorAll('.perf-expand').forEach(button => {
  button.addEventListener('click', () => {
    const row = document.getElementById(button.getAttribute('aria-controls'));
    if (!row) return;
    row.hidden = !row.hidden;
    button.setAttribute('aria-expanded', String(!row.hidden));
  });
});
