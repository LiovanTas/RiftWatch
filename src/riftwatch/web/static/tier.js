(() => {
  'use strict';
  const root = document.getElementById('champion-list');
  if (!root) return;
  const $ = s => root.querySelector(s);
  const rows = [...root.querySelectorAll('[data-key][data-games]')];
  if (!rows.length) return;
  const search = $('#tier-search'), minimum = $('#tier-min'), count = $('#tier-count');
  const panel = $('#tier-compare'), toggle = $('#tier-toggle'), clear = $('#tier-clear');
  const first = $('#tier-first'), second = $('#tier-second'), result = $('#tier-result');
  const copy = $('#tier-copy'), message = $('#tier-message'), fallback = $('#tier-link');
  const url = new URL(location.href);
  const params = url.searchParams;
  const normalize = s => s.normalize('NFKD').toLowerCase().replace(/[^a-z0-9]/g,'');
  const savedMin = 'riftwatch.championMinimum';
  let stored = '0';
  try { stored = localStorage.getItem(savedMin) || '0'; } catch {}
  minimum.value = params.get('minGames') ?? stored;
  if (!minimum.value) minimum.value = '0';
  const sorted = rows.slice().sort((a,b) => a.dataset.label.localeCompare(b.dataset.label));
  const data = new Map(rows.map(r => [r.dataset.key,r]));
  const option = r => new Option(r.dataset.label + ' · ' + r.dataset.position,r.dataset.key);
  const allowed = r => Number(r.dataset.games) >= Number(minimum.value);
  const put = (k,v) => v ? params.set(k,v) : params.delete(k);
  const stateKeys = ['minGames','compare','against'];
  function sync() {
    put('minGames', minimum.value !== '0' || !panel.hidden ? minimum.value : '');
    put('compare', panel.hidden ? '' : first.value);
    put('against', panel.hidden ? '' : second.value);
    history.replaceState(history.state,'',url);
    for (const link of root.querySelectorAll('.tier-filters nav a')) {
      const target = new URL(link.href);
      for (const key of stateKeys) {
        if (key !== 'minGames' && target.searchParams.get('role') !== params.get('role')) target.searchParams.delete(key);
        else if (params.has(key)) target.searchParams.set(key,params.get(key));
        else target.searchParams.delete(key);
      }
      link.href = target.href;
    }
    message.textContent = '';
    fallback.hidden = true;
  }
  function filter() {
    const term = normalize(search.value);
    let shown = 0;
    for (const r of rows) {
      r.hidden = !allowed(r) || !normalize(r.dataset.label).includes(term);
      if (!r.hidden) shown++;
    }
    for (const group of root.querySelectorAll('.tier-row')) group.hidden = !group.querySelector('.tile:not([hidden])');
    count.textContent = shown + ' of ' + rows.length + ' entries';
    $('[data-no-champions]').hidden = shown !== 0;
    clear.hidden = !search.value && minimum.value === '0';
  }
  function percent(n) { return Number(n).toFixed(1)+'%'; }
  function interval(r) {
    const n = Number(r.games), w = Number(r.wins);
    if (!n || !r.wins || !(w >= 0 && w <= n)) return '—';
    const p = w/n, z = 1.96, denom = 1+z*z/n;
    const center = (p+z*z/(2*n))/denom;
    const radius = z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom;
    return (100*(center-radius)).toFixed(1)+'–'+percent(100*(center+radius));
  }
  function render() {
    result.replaceChildren();
    const pair = [data.get(first.value),data.get(second.value)];
    copy.hidden = !pair.every(Boolean);
    if (copy.hidden) {
      result.textContent = 'No second champion qualifies in this role. Lower the sample size or change roles.';
      sync();
      return;
    }
    const table = document.createElement('table');
    table.setAttribute('aria-label','Champion statistics for '+pair[0].dataset.position);
    const header = table.createTHead().insertRow();
    const heading = (row,text,scope) => {
      const th = document.createElement('th');
      th.scope = scope;
      th.textContent = text;
      row.append(th);
      return th;
    };
    heading(header,pair[0].dataset.position,'col');
    for (const r of pair) {
      const anchor = document.createElement('a');
      anchor.href = (r.matches('a') ? r : r.querySelector('.champ-cell')).href;
      const portrait = r.querySelector('img').cloneNode();
      portrait.alt = '';
      anchor.append(portrait,r.dataset.label);
      heading(header,'','col').append(anchor);
    }
    const body = table.createTBody();
    for (const [name,format] of [
      ['Tier',d=>d.tier],['Win rate',d=>percent(d.win)],['95% range',interval],
      ['Games',d=>Number(d.games).toLocaleString()],['Pick rate',d=>percent(d.pick)],
      ['Ban rate',d=>percent(d.ban)],['KDA',d=>Number(d.kda).toFixed(2)]
    ]) {
      const tr = body.insertRow();
      heading(tr,name,'row');
      for (const r of pair) tr.insertCell().textContent = format(r.dataset);
    }
    const note = document.createElement('p');
    note.textContent = 'The 95% Wilson range estimates uncertainty in each observed win rate. Games can include repeat players. Both columns describe performance across all opponents.';
    result.append(table,note);
    sync();
  }
  function opponents(preferred) {
    const selected = data.get(first.value);
    const pool = selected ? sorted.filter(r=>allowed(r) && r !== selected && r.dataset.role===selected.dataset.role) : [];
    second.replaceChildren(...pool.map(option));
    if (pool.includes(data.get(preferred))) second.value = preferred;
    second.disabled = !pool.length;
    render();
  }
  function populate(left,right) {
    const pool = sorted.filter(allowed);
    first.replaceChildren(...pool.map(option));
    first.disabled = !pool.length;
    const selected = pool.includes(data.get(left)) ? data.get(left) : rows.find(allowed);
    if (selected) first.value = selected.dataset.key;
    const other = rows.find(r=>allowed(r) && r!==selected && r.dataset.role===selected.dataset.role);
    opponents(right || other?.dataset.key);
    if (!panel.hidden && ((left && first.value !== left) || (right && second.value !== right))) {
      message.textContent = 'Your previous picks are unavailable with these filters. Check the new selection.';
    }
  }
  function expand(open) {
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded',String(open));
    toggle.textContent = open ? 'Close comparison' : 'Compare champions';
  }
  function changeMin() {
    try { localStorage.setItem(savedMin,minimum.value); } catch {}
    filter();
    populate(first.value,second.value);
  }
  search.addEventListener('input',filter);
  minimum.addEventListener('change',changeMin);
  clear.addEventListener('click',()=>{ search.value=''; minimum.value='0'; changeMin(); search.focus(); });
  first.addEventListener('change',()=>opponents(second.value));
  second.addEventListener('change',render);
  toggle.addEventListener('click',()=>{
    expand(panel.hidden);
    const match = rows.find(r=>!r.hidden);
    if (!panel.hidden && match && search.value) populate(match.dataset.key,second.value);
    else sync();
    if (!panel.hidden && !first.disabled) first.focus();
  });
  copy.addEventListener('click',async()=>{
    const share = new URL(url.pathname,url.origin);
    for (const key of ['role','rank','patch','server','notes','view',...stateKeys]) {
      if (params.has(key)) share.searchParams.set(key,params.get(key));
    }
    try {
      if (root.dataset.patch) share.searchParams.set('patch',root.dataset.patch);
      await navigator.clipboard.writeText(share.href);
      message.textContent='Comparison link copied';
    } catch {
      fallback.value=share.href;
      fallback.hidden=false;
      fallback.select();
      message.textContent='Copy the selected link';
    }
  });
  $('.tier-tools').hidden=false;
  filter();
  expand(params.has('compare'));
  populate(params.get('compare'),params.get('against'));
})();
