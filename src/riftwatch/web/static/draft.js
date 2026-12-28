// Draft assistant (/draft): champion inputs with a datalist, the role, an optional Riot ID;
// every change asks /api/draft/suggest and redraws the suggestions. Loaded only on that page.
(() => {
  'use strict';
  const root = document.getElementById('draft');
  if (!root) return;
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const store = {
    get(k, d) { try { const v = sessionStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
    set(k, v) { try { sessionStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
  };
  const norm = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const champs = JSON.parse(root.dataset.champs || '[]');
  const byName = new Map(champs.map((c) => [norm(c.name), c]));
  const list = document.getElementById('draft-champs');
  list.innerHTML = champs.map((c) => `<option value="${esc(c.name)}"></option>`).join('');

  const form = document.getElementById('draft-form');
  const out = document.getElementById('draft-out');
  const meInput = document.getElementById('draft-me');
  let role = root.dataset.role || store.get('rw-draft-role', '');
  const roleButtons = [...document.querySelectorAll('#draft-role button')];
  const showRole = () => roleButtons.forEach(b => {
    b.classList.toggle('on', b.dataset.role === role);
    b.setAttribute('aria-pressed',String(b.dataset.role === role));
  });
  showRole();

  // The Riot ID: from the page, else the last profile this browser opened.
  if (!meInput.value) {
    try {
      const recent = JSON.parse(localStorage.getItem('rw-recent') || '[]');
      if (recent[0] && recent[0].name && recent[0].tag) meInput.value = `${recent[0].name}#${recent[0].tag}`;
    } catch { /* storage blocked */ }
  }

  const slots = [...form.querySelectorAll('.draft-slot')];
  const champOf = (input) => byName.get(norm(input.value)) || null;
  function paint(slot) {
    const input = slot.querySelector('input'), img = slot.querySelector('img'), c = champOf(input);
    img.hidden = !c;
    if (c) { img.src = c.icon; img.alt = c.name; }
    slot.classList.toggle('bad', !!input.value.trim() && !c);
  }

  function state() {
    const picks = { ally: [], enemy: [], ban: [] };
    for (const slot of slots) {
      const input = slot.querySelector('input'), c = champOf(input);
      if (!c) continue;
      const sel = slot.querySelector('select');
      picks[input.dataset.side].push(sel && sel.value ? `${c.id}:${sel.value}` : String(c.id));
    }
    return picks;
  }

  function save() {
    store.set('rw-draft-role', role);
    store.set('rw-draft-slots', slots.map((s) => [s.querySelector('input').value, s.querySelector('select')?.value || '']));
  }
  // Restore an in-progress draft after a reload.
  store.get('rw-draft-slots', []).forEach(([v, r], i) => {
    if (!slots[i]) return;
    slots[i].querySelector('input').value = v || '';
    const sel = slots[i].querySelector('select');
    if (sel) sel.value = r || '';
    paint(slots[i]);
  });

  const sign = (x) => (x > 0 ? '+' : '') + x.toFixed(1);
  const cls = (x) => (x > 0.05 ? 'up' : x < -0.05 ? 'down' : '');

  function record(p) {
    if (!p.lane_games) return 'No games';
    if (p.lane_wins == null) return p.lane_games + ' games';
    return p.lane_wins + 'W ' + (p.lane_games-p.lane_wins) + 'L';
  }
  function card(p, i, opponent) {
    const parts = p.parts.map((x) => `<span class="dp ${cls(x.pts)}" data-tip="${esc(x.label)}&#10;${esc(x.detail)}">${esc(x.label)} <b>${sign(x.pts)}</b></span>`).join('');
    const reasons = p.reasons.map((x) => `<li class="${cls(x.pts)}">${esc(x.detail)} <span class="muted">(${esc(x.label.toLowerCase())}, ${sign(x.pts)})</span></li>`).join('');
    return `<div class="draft-pick">
      <span class="n">${i + 1}</span>
      <a class="who" href="/champions/${esc(p.slug)}?role=${esc(role.toLowerCase())}"><img src="${esc(p.icon)}" alt="" loading="lazy"><b>${esc(p.name)}</b>${p.role_games ? `<small>${p.role_games} in this role</small>` : ''}</a>
      <div class="win"><b>${p.win.toFixed(1)}%</b><span class="bar"><i style="width:${Math.max(0, Math.min(100, (p.win - 35) * (100 / 30)))}%"></i></span></div>
      <div class="parts">${parts}<span class="muted small">${Number(p.games).toLocaleString()} role games${p.lane_games == null ? '' : ' &middot; ' + esc(record(p)) + ' vs ' + esc(opponent) + (p.limited_lane ? ' (limited sample)' : '')}</span></div>
      ${reasons ? `<ul class="reasons">${reasons}</ul>` : ''}
    </div>`;
  }

  function mini(p) {
    return `<a class="draft-mini" href="/champions/${esc(p.slug)}?role=${esc(role.toLowerCase())}" data-tip="${esc(p.name)}&#10;${p.win.toFixed(1)}% expected${p.parts.filter((x) => x.key === 'lane').map((x) => `&#10;${esc(x.detail)}`).join('')}"><img src="${esc(p.icon)}" alt="" loading="lazy"><span>${esc(p.name)}</span><b>${p.win.toFixed(1)}%</b></a>`;
  }

  function draftGuide(data) {
    const a = data.analysis;
    if (!a) return '';
    const link = p => `<a href="/champions/${encodeURIComponent(p.slug)}?role=${encodeURIComponent(data.role.toLowerCase())}">${esc(p.name)}</a>`;
    let html = '';
    if (data.personal) {
      html += `<section class="panel dl"><div class="panel-head"><span>Your climbing pool</span><span class="small muted">${esc(data.role_name)} &middot; available picks</span></div>
        <div class="dl-pool">${a.pool.map(p => `<div><small>${esc(p.label)}</small><b>${link(p)}</b>
          <span>${p.wins}W ${p.games-p.wins}L &middot; ${p.adjusted}% adjusted
          <small>${p.fit?.length ? p.fit.map(esc).join(' &middot; ') : 'No new team strength identified'}</small></span>
          <button class="dl-try" type="button" data-try="${p.id}">Preview ${esc(p.name)}</button></div>`).join('') || '<p>Play at least three games on one available champion in this role to build a pool.</p>'}</div>
        ${a.practices.length ? '<div class="dl-notes"><h3>Champions to try</h3>'+a.practices.map(p=>`<p>${link(p)} matches your experience in ${p.familiar} ${esc(p.style)} games in this role. The draft sample covers ${p.games.toLocaleString()} games.</p>`).join('')+'</div>' : ''}
        <details><summary>How your pool is chosen</summary><p>Your stored ranked solo and flex games count. Champions with ten role games come first. We order each group by your win rate with ten extra wins and ten extra losses to reduce the effect of small samples. Picks with three to nine games are for practice. Bans and locked picks are excluded.</p></details></section>`;
    }
    if (a.options.length) {
      html += `<section class="panel dl"><div class="panel-head"><span>Team preview</span>
        <label>Try a pick <select class="dl-select">${a.options.map(p=>`<option value="${p.id}">${esc(p.name)}</option>`).join('')}</select></label></div>
        <div class="dl-preview"></div>
        <details><summary>What the numbers mean</summary>
        <p>Team previews summarize recent performance. Up to 6,000 recent solo games of ten minutes or more. Each champion needs 50 games. Damage mix combines average damage per minute. Control adds seconds of crowd control per minute. Mitigation averages damage mitigated per champion per minute.</p>
        <p>Short games ended before 25 minutes. Long games lasted at least 35. Both buckets need 30 games per champion. We average champion win rates after adding 20 wins and 20 losses per bucket. Game length reflects how games ended and cannot predict when a team will win.</p>
        <p>Frontline lists champions tagged Tank. Spell descriptions suggest possible tools. Engage looks for movement and control on one spell, disengage for knockbacks and interrupts. Missing matches can mean incomplete descriptions.</p>
        <p>Pair and lane records include stored ranked solo and flex games across ranks. The baseline may use a narrower rank group. We compare them with the selected role baseline using 150 extra baseline games for pairs and 80 for matchups. A difference does not imply causation.</p></details>
      </section>`;
    }
    if (data.lane_opponent) html += `<details class="panel dl"><summary>Counter-pick records against ${esc(data.lane_opponent)}</summary>
      <p>Shown separately from the main ranking. Requires 30 meetings, 30 role games and at least one adjusted point above the role baseline.</p>
      ${a.counters.map(c=>`<p>${link(c)} &middot; ${c.wins}W ${c.games-c.wins}L &middot; +${c.change} pp</p>`).join('') || '<p>No available pick clears these thresholds.</p>'}</details>`;
    return html;
  }

  function teamPanel(label, t) {
    if (!t.size) return `<section><h3>${esc(label)}</h3><p>Add opposing picks to compare both teams.</p></section>`;
    const names = entries => entries.map(esc).join(', ') || 'None identified';
    const d = t.damage;
    const damage = d ? `<div class="dl-meter" aria-hidden="true">${d.map(v=>`<i style="width:${Number(v)}%"></i>`).join('')}</div>
      <p>${d[0]}% physical &middot; ${d[1]}% magic &middot; ${d[2]}% true</p>` : '';
    const notes = [];
    if (t.front.length) notes.push('Tank coverage from '+names(t.front)+'.');
    else if (t.size >= 2) notes.push('No tank tag among these picks. Check who can safely enter first.');
    if (d && t.covered === t.size && t.size >= 2) {
      if (Math.max(d[0],d[1]) >= 70) notes.push('Damage leans heavily '+(d[0]>=70?'physical':'magic')+'.');
      else if (Math.min(d[0],d[1]) >= 30) notes.push('Both physical and magic damage are represented.');
    }
    if (t.engage.length && t.peel.length) notes.push('Potential tools to start and break off fights.');
    if (t.known === t.size && !t.peel.length && t.size >= 2) notes.push('No clear knockback or interrupt found. Check your exit options.');
    return `<section><h3>${esc(label)} <small>${t.size} of 5</small></h3>
      ${notes.map(n=>'<p>'+n+'</p>').join('')}
      <small>Performance data for ${t.covered}/${t.size} picks</small>${damage}
      ${t.covered ? `<p>${t.cc} control seconds/min &middot; ${t.soak} mitigated/min per champion</p>` : ''}
      ${t.timed ? `<div class="dl-length"><small>Average win rates &middot; ${t.timed} qualifying picks</small>
          <div><span>Under 25 min</span><b>${t.short}%</b></div>
          <div><span>35 min or more</span><b>${t.long}%</b></div></div>` : '<p>Insufficient short and long game samples.</p>'}
      <details><summary>Ability coverage (${t.known}/${t.size})</summary>
        <p><b>Engage</b> &middot; ${names(t.engage)}</p>
        <p><b>Disengage</b> &middot; ${names(t.peel)}</p>
        <p><b>Crowd control</b> &middot; ${names(t.control)}</p>
      </details></section>`;
  }

  let previewId;
  function bindPreview(data) {
    const a = data.analysis, select = out.querySelector('.dl-select');
    if (!select) return;
    if (a.options.some(o=>o.id===previewId)) select.value = String(previewId);
    function show() {
      const p = a.options.find(o=>String(o.id)===select.value);
      previewId = p.id;
      const estimate = Number.isFinite(p.chance)
        ? `<strong>${p.chance}%</strong> estimated win chance &middot; ${Math.abs(p.chance-50)<2 ? 'Near even' : p.chance>50 ? 'Your draft favored' : 'Opponents favored'}
           <meter min="0" max="100" value="${p.chance}" aria-label="Your team win chance"></meter>
           <small>Pregame model averaged across both sides. It cannot account for player skill or lane assignments. Small differences are uncertain.</small>`
        : a.complete ? 'Draft estimate unavailable for this lineup.' : 'Add four allies and five opponents to estimate your win chance with this pick.';
      const plan = `<div class="dl-edge" aria-live="polite">${estimate}</div>
        <div class="dl-notes"><h3>How to win with ${esc(p.name)}</h3>
          ${p.fit?.length ? '<b>'+p.fit.map(esc).join(' &middot; ')+'</b>' : ''}
          <ol>${(p.plan||[]).map(line=>'<li>'+esc(line)+'</li>').join('')}</ol></div>`;

      const shift = a.current.damage && p.team.damage && a.current.covered===a.current.size && p.team.covered===p.team.size
        ? `<p>Magic damage share ${a.current.damage[1]}% &rarr; ${p.team.damage[1]}% with ${esc(p.name)}.</p>` : '';
      const pairs = p.partners.map(x=>`<p>With ${esc(x.name)} &middot; ${x.wins}W ${x.games-x.wins}L &middot; ${sign(x.shift)} pp versus baseline</p>`).join('');
      out.querySelector('.dl-preview').innerHTML =
        `${plan}<div class="dl-sides">${teamPanel('With '+p.name,p.team)}${teamPanel('Opponents',a.enemy)}</div>
         <div class="dl-notes">${shift}
         ${data.personal ? `<p>Your ${esc(p.name)} record in this role &middot; ${p.wins}W ${p.games-p.wins}L</p>` : ''}
         ${a.current.size ? '<h3>Ally synergy</h3>'+(pairs || '<p>No selected ally has 30 shared games with this pick.</p>') : ''}</div>`;
    }
    for (const button of out.querySelectorAll('[data-try]')) {
      button.addEventListener('click', () => {
        select.value = button.dataset.try;
        show();
        select.focus({preventScroll:true});
        select.scrollIntoView({block:'center'});
      });
    }
    select.addEventListener('change',show);
    show();
  }

  function render(data) {
    let html = '';
    if (data.me_missing) html += `<p class="muted small">RiftWatch hasn't stored that Riot ID yet: search it first to include your pool and playstyle.</p>`;
    html += draftGuide(data);
    const tips = data.analysis ? data.needs.filter(n=>n.text.startsWith('Plan for ') || n.text.startsWith('An enemy assassin')) : data.needs;
    if (tips.length) html += `<div class="panel draft-needs"><div class="panel-head"><span>Locked picks</span></div><ul>${tips.map((n) => `<li class="${n.kind}">${esc(n.text)}</li>`).join('')}</ul></div>`;
    html += `<div class="panel"><div class="panel-head"><span>Best picks for ${esc(data.role_name.toLowerCase())}</span><span class="muted small">${esc(data.rank)}${data.lane_opponent ? ` &middot; against ${esc(data.lane_opponent)}` : ''}${data.me ? ` &middot; for ${esc(data.me)}` : ''} &middot; ${data.candidates} champions considered</span></div>`;
    html += data.picks.length ? `<div class="draft-picks">${data.picks.map((p,i) => card(p,i,data.lane_opponent)).join('')}</div>` : '<div class="empty"><p>No champion has enough games in this role yet.</p></div>';
    html += '</div>';
    if (data.yours.length) html += `<div class="panel"><div class="panel-head"><span>From your pool</span><span class="muted small">champions you've played 3+ times in this role</span></div><div class="panel-body draft-row-list">${data.yours.map(mini).join('')}</div></div>`;
    const choices = [...new Map([...data.picks, ...data.yours].map(p => [p.id, p])).values()];
    if (choices.length > 1) {
      const options = choices.map((p,i) => `<option value="${i}">${esc(p.name)}</option>`).join('');
      html = `<details class="panel draft-compare"><summary>Compare two picks</summary>
        <div class="panel-body"><div class="draft-selects">
        <select aria-label="First champion">${options}</select><select aria-label="Second champion">${options}</select>
        </div><div class="draft-diff" aria-live="polite"></div>
        <p class="muted small">Estimated effects are percentage points near an even game. Head-to-head records are shown for context only. Under 30 games is a limited sample.</p></div></details>` + html;
    }
    out.innerHTML = html;
    bindPreview(data);
    const panel = out.querySelector('.draft-compare');
    if (!panel) return;
    const [first,second] = panel.querySelectorAll('select');
    second.value = '1';
    function compare(changed) {
      if (first.value === second.value) {
        const other = changed === first ? second : first;
        other.value = first.value === '0' ? '1' : '0';
      }
      const picks = [choices[first.value],choices[second.value]];
      const keys = new Map(picks.flatMap(p => p.parts.map(x => [x.key,x.label])));
      const row = (label,values) => `<tr><th scope="row">${esc(label)}</th>${values.map(v => `<td>${esc(v)}</td>`).join('')}</tr>`;
      let content = row('Pick score',picks.map(p => p.win.toFixed(1)+'%'));
      if (data.analysis?.complete) content += row('Full draft estimate', picks.map(p => {
        const value = data.analysis.options.find(o=>o.id===p.id)?.chance;
        return Number.isFinite(value) ? value+'%' : 'Unavailable';
      }));
      content += row('Role games',picks.map(p => p.games.toLocaleString()));
      if (data.lane_opponent) content += row('vs '+data.lane_opponent,picks.map(record));
      if (data.me) content += row('Your role games',picks.map(p => p.role_games));
      for (const [key,label] of keys) content += row(label,picks.map(p => {
        const part = p.parts.find(x => x.key === key);
        return part ? sign(part.pts) : '-';
      }));
      panel.querySelector('.draft-diff').innerHTML = `<table><thead><tr><th>Evidence</th>${picks.map(p => `<th>${esc(p.name)}</th>`).join('')}</tr></thead><tbody>${content}</tbody></table>`;
    }
    for (const select of [first,second]) select.addEventListener('change', () => compare(select));
    compare();
  }

  let timer = null, seq = 0;
  function refresh() {
    save();
    clearTimeout(timer);
    const mine = ++seq;
    if (!role) return;
    timer = setTimeout(async () => {
      const s = state();
      const q = new URLSearchParams({ role, bans: s.ban.join(','), allies: s.ally.join(','), enemies: s.enemy.join(','),
                                      me: meInput.value.trim() });
      out.classList.add('loading');
      try {
        const r = await fetch(`/api/draft/suggest?${q}`);
        const data = await r.json();
        if (mine !== seq) return;              // a newer request is on its way
        if (!r.ok) throw new Error(data.detail || data.error || 'failed');
        render(data);
      } catch (err) {
        if (mine === seq) out.innerHTML = `<div class="panel empty"><p>Couldn't get suggestions: ${esc(err.message)}</p></div>`;
      } finally {
        if (mine === seq) out.classList.remove('loading');
      }
    }, 250);
  }

  roleButtons.forEach((b) => b.addEventListener('click', () => { role = b.dataset.role; showRole(); refresh(); }));
  form.addEventListener('submit', (e) => { e.preventDefault(); refresh(); });
  form.addEventListener('input', (e) => {
    const slot = e.target.closest('.draft-slot');
    if (slot) paint(slot);
    refresh();
  });
  form.addEventListener('change', refresh);
  document.getElementById('draft-clear').addEventListener('click', () => {
    slots.forEach((s) => { s.querySelector('input').value = ''; const sel = s.querySelector('select'); if (sel) sel.value = ''; paint(s); });
    refresh();
  });
  if (role) refresh();
  root.dataset.ready = '1';
})();
