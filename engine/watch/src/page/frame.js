// ---- the frame. A further page is one more line here.
const PAGES = [{ key: 'chat', name: 'Chat', show: showChat }, { key: 'status', name: 'Status', show: showStatus }, { key: 'stats', name: 'Statistics', show: showStats }, { key: 'settings', name: 'Settings', show: showSettings }, { key: 'connect', name: 'Connect', show: showConnect }];
const show = () => { shut(); leaveStats(); PAGES.find(own => own.key === S.view).show(); };
function go(view) { S.view = view; if (view !== 'chat') S.open = false; rail(); show(); address(); }
/** The page and the chat stand in the address, so that a reload comes back to them. */
function address() { const chat = nowChat(), own = '#' + S.view + (S.view === 'chat' && chat && !chat.temp && chat.msgs.length ? '/' + chat.id : ''); if (location.hash !== own) history.replaceState(null, '', own); document.title = (S.view === 'chat' && chat?.msgs.length ? chat.title : PAGES.find(one => one.key === S.view).name) + ' · Rattlesnake'; }
function rail() {
  $('rail').replaceChildren(h('div', { class: 'scales', 'aria-hidden': 'true' }), ...PAGES.map(({ key, name }) => h('button', { type: 'button', class: S.view === key && 'on', 'aria-current': S.view === key ? 'page' : null, onclick: () => go(key) }, icon(key), name)), h('button', { type: 'button', class: 'end', title: 'Ctrl+K', onclick: palette }, icon('find'), 'Find'));
}
let beside = [];
/** The line on top: the model, and what the page puts beside it. */
function top(...more) {
  if (more.length) beside = more;
  const busy = S.loading, name = busy ? 'Loading ' + busy : model() ?? (S.gone || S.locked ? 'No server' : 'Choose a model');
  const chip = h('button', { type: 'button', id: 'chip', class: 'btn model', 'aria-haspopup': 'true', title: name, onclick: event => { event.stopPropagation(); if (document.querySelector('.pop.models')) shut(); else showModels(); } }, h('span', { class: 'dot' + (busy ? ' busy' : isReady() && !S.gone ? '' : ' off') }), h('span', { class: 'name' }, name), h('span', { class: 'soft', 'aria-hidden': 'true' }, '▾'));
  const had = document.activeElement?.id === 'chip';
  $('top').replaceChildren(...(S.view === 'chat' ? [btn('Chats', event => { event.stopPropagation(); S.open = !S.open; $('chat').classList.toggle('open', S.open); }, 'btn phone', { 'aria-expanded': String(S.open) })] : []), chip, ...beside);
  if (had) chip.focus();
}

// ---- the models of the server
async function order(what, name) {
  try { await ask('/models/' + what, { method: 'POST', body: { model: name } }); toast(what === 'load' ? `Loading ${name}` : `${name} goes once its answers are written`); } catch (error) { toast(plainly(error)); }
  await pause(150); look();
}
function showModels() {
  const line = own => {
    const most = own.max_model_len ?? own.meta?.n_ctx, value = own.status?.value, base = own.root && own.root !== own.id ? own.root : null, isAlias = base && S.models.find(one => one.id === base)?.aliases?.includes(own.id); if (isAlias) return null;
    const note = [most && `chats up to ${n(most)} tokens`, base && `${base} with its own settings`, value === 'loaded' && !base ? 'loaded' : value === 'loading' ? 'is being loaded' : null, own.status?.failed && `could not be loaded (status ${own.status.exit_code})`].filter(Boolean).join(', ');
    const choose = () => { S.want = own.id; shut(); if (value === 'unloaded') order('load', base ?? own.id); else { top(); look(); } if (S.view === 'chat') { drawAll(); drawEffort(); } };
    return h('div', { class: 'one' }, h('div', {}, h('b', {}, own.id), h('div', { class: 'soft small' }, note || (S.several ? 'not loaded' : ''))), S.several && value === 'loaded' && !base && btn('Unload', () => { shut(); if (S.want === own.id) S.want = null; order('unload', own.id); }), S.several && value !== 'loading' && (own.id !== model() || value === 'unloaded') && btn(value === 'loaded' ? 'Use' : 'Load', choose, 'btn go'));
  };
  const lines = S.models.map(line).filter(Boolean);
  pop('models', lines.length ? lines : h('p', { class: 'one soft' }, 'The server has told of no model yet.'), h('p', { class: 'soft small', style: 'padding:6px 10px' }, S.several ? 'One model at a time. Loading another ends the one that runs, after its answers.' : 'The server was started with this model.'));
}

let lookTimer, isLooking = false;
/** Looks whether the server is there and which models it has. On its own page, the numbers are looked at more often. */
async function look() {
  if (isLooking) return; isLooking = true; clearTimeout(lookTimer);
  let isNew = false; const before = [S.gone, S.locked].join();
  try { isNew = await lookModels(); S.gone = false; S.locked = false; } catch (error) { S.gone = !error.status; }
  if (before !== [S.gone, S.locked].join()) { isNew = true; banner(); }
  if (isNew) { top(); if (S.view === 'connect') showConnect(); if (S.view === 'chat' && $('msgs')) { drawEffort(); drawRing(); drawSend(); if (!nowChat().msgs.length) drawAll(); if (S.opts && !$('opts').contains(document.activeElement)) showChat(); } if (S.view === 'status' && !S.gone) lookNumbers(); if (S.view === 'stats' && !S.gone && !S.locked) showStats(); }
  isLooking = false; lookTimer = setTimeout(look, S.loading ? 1000 : document.hidden ? 60000 : S.gone ? 3000 : 10000);
}
document.addEventListener('visibilitychange', () => { if (!document.hidden) { look(); if (S.view === 'status') lookNumbers(); } });

// ---- find anything
let picks = [], pick = 0;
function palette() { if (document.querySelector('dialog[open]')) return; shut(); $('pal').showModal(); $('palq').value = ''; search(); }
function search() {
  const words = $('palq').value.toLowerCase().split(/\s+/).filter(Boolean);
  const every = [['New chat', 'Ctrl+Shift+O', () => newChat()], ['Temporary chat', 'Is never stored', () => newChat(true)], ...PAGES.map(({ key, name }) => ['Go to ' + name, 'Page', () => go(key)]), ['Chat options', 'Creativity, longest answer', () => { S.opts = true; go('chat'); }], ['Choose a model', model() ?? '', () => showModels()],
    ...S.models.filter(own => own.status?.value === 'unloaded' && own.id === own.root).map(own => ['Load ' + own.id, 'Model', () => { S.want = own.id; order('load', own.id); top(); }]), ...(S.several && S.loaded ? [['Unload ' + S.loaded, 'Frees the cards', () => { if (S.want === S.loaded) S.want = null; order('unload', S.loaded); }]] : []),
    ...CHATS.filter(own => own.msgs.length).map(own => [own.title, 'Chat', () => openChat(own.id)]), ...Object.entries(APPS).map(([app, own]) => ['Connect ' + own[0], 'App', () => { S.app = app; go('connect'); }]), ...findSettings(), ['Delete all chats', 'Asks first', removeAll]];
  picks = every.filter(own => words.every(word => (own[0] + ' ' + own[1]).toLowerCase().includes(word))).slice(0, 40); pick = 0; paintPicks();
}
function paintPicks() {
  $('palo').replaceChildren(...picks.map((own, at) => h('button', { type: 'button', tabindex: '-1', class: 'o' + (at === pick ? ' on' : ''), onclick: () => choose(at) }, h('span', {}, own[0]), h('span', { class: 'soft small' }, own[1]))), ...(picks.length ? [] : [h('p', { class: 'soft' }, 'Nothing is like that')]));
  $('palo').children[pick]?.scrollIntoView({ block: 'nearest' }); say(picks[pick]?.[0] ?? 'Nothing is like that');
}
function choose(at) { const own = picks[at]; if (!own) return; $('pal').close(); own[2](); }
$('palq').addEventListener('input', search);
$('palq').addEventListener('keydown', event => { if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); pick = (pick + (event.key === 'ArrowDown' ? 1 : -1) + picks.length) % (picks.length || 1); paintPicks(); } if (event.key === 'Enter') { event.preventDefault(); choose(pick); } });
$('pal').addEventListener('click', event => { if (event.target === $('pal')) $('pal').close(); });

document.addEventListener('click', event => { shut(); if (S.open && !event.target.closest('#list')) { S.open = false; $('chat')?.classList.remove('open'); } });
document.addEventListener('keydown', event => {
  const word = event.key.toLowerCase(), isInWindow = !!document.querySelector('dialog[open]');
  if ((event.ctrlKey || event.metaKey) && !event.shiftKey && word === 'k') { event.preventDefault(); palette(); }
  else if (isInWindow) return;
  else if ((event.ctrlKey || event.metaKey) && event.shiftKey && word === 'o') { event.preventDefault(); newChat(); }
  else if (event.key === 'Escape') { if (document.querySelector('.pop')) shut(); else if (S.open) { S.open = false; $('chat')?.classList.remove('open'); } else if (S.view === 'chat' && runOf(nowChat())) stop(nowChat()); }
  else if (event.key === '/' && !event.ctrlKey && !event.altKey && !event.metaKey && S.view === 'chat' && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) { event.preventDefault(); $('ask')?.focus(); }
  else if (event.key === '/' && S.view === 'settings' && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) { event.preventDefault(); $('setq')?.focus(); }
});
// Another tab stored, deleted or read a chat.
others?.addEventListener('message', async ({ data }) => {
  if (data?.changed) { const own = CHATS.find(one => one.id === data.changed); if (own && runOf(own)) return; const other = await stored(data.changed); if (other && !(own && runOf(own))) replace(other); }
  else if (data?.gone || data?.cleared) { const old = S.chat; CHATS = CHATS.filter(own => own.temp || !own.msgs.length || (data.gone && own.id !== data.gone)); if (!CHATS.some(own => own.id === old)) { const { view } = S; newChat(); if (view !== 'chat') go(view); } else drawList(); }
});

async function start() {
  const [view, id] = location.hash.slice(1).split('/'); if (PAGES.some(own => own.key === view)) S.view = view;
  await readChats();
  if (CHATS.some(own => own.id === id)) S.chat = id; else { const chat = fresh(false); CHATS.unshift(chat); S.chat = chat.id; }
  for (const chat of CHATS) if (chat.pending || chat.msgs.at(-1)?.me === undefined) resume(chat);
  rail(); show(); address(); if (S.view === 'chat' && matchMedia('(min-width:761px)').matches) $('ask').focus();
  await look(); if (S.locked) askKey();
}
start();
