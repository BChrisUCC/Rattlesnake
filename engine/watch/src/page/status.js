// ---- the status page: what the server does now, from its own numbers. Nothing is counted here.
const size = own => own == null ? '–' : own >= 2 ** 30 ? n(own / 2 ** 30, 1) + ' GiB' : n(own / 2 ** 20) + ' MiB';
const share = own => own == null ? '–' : n(own * 100, 1) + '%';
const speed = own => own == null ? '–' : n(own, own < 100 ? 1 : 0);
const span = own => { const s = Math.floor(own); return s < 60 ? s + ' s' : s < 3600 ? Math.floor(s / 60) + ' min' : s < 86400 ? Math.floor(s / 3600) + ' h ' + Math.floor(s % 3600 / 60) + ' min' : Math.floor(s / 86400) + ' d ' + Math.floor(s % 86400 / 3600) + ' h'; };

/** A speed with the last five minutes as a curve. The pointer tells the value of a second. */
function curve(title) {
  const big = h('span'), most = h('small'), left = h('span'), right = h('span'), own = { list: [], place: null };
  const svg = draw('svg', { class: 'spark', viewBox: '0 0 300 100', preserveAspectRatio: 'none', role: 'img' }), area = draw('path', { class: 'area' }), hair = draw('line', { class: 'hair', y1: 0, y2: 100, visibility: 'hidden' });
  svg.append(area, hair);
  const words = () => {
    const { list, place } = own;
    left.textContent = place == null ? '5 min ago' : `${list.length - 1 - place} s ago: ${speed(list[place])}`; right.textContent = place == null ? 'highest ' + speed(Math.max(...list, 0)) : '';
    hair.setAttribute('visibility', place == null ? 'hidden' : 'visible'); if (place != null) { const x = 300 - (list.length - 1 - place) * 300 / 299; hair.setAttribute('x1', x); hair.setAttribute('x2', x); }
  };
  svg.addEventListener('pointermove', event => { const edge = svg.getBoundingClientRect(), place = own.list.length - 1 - Math.round((1 - (event.clientX - edge.left) / edge.width) * 299); own.place = place >= 0 && place < own.list.length ? place : null; words(); });
  svg.addEventListener('pointerleave', () => { own.place = null; words(); });
  own.node = h('section', { class: 'box' }, h('h2', {}, title), h('div', { class: 'big' }, big, most), svg, h('div', { class: 'ends' }, left, right));
  own.show = (now, list, last) => {
    own.list = list; if (own.place >= list.length) own.place = null;
    const top = Math.max(...list, 1), x = at => (300 - (list.length - 1 - at) * 300 / 299).toFixed(2); big.textContent = speed(now); most.textContent = 'tokens/s now, last answer ' + speed(last || null);
    svg.setAttribute('aria-label', `${title}, the last ${list.length} seconds. Now ${speed(now)}, highest ${speed(Math.max(...list, 0))} tokens a second`);
    area.setAttribute('d', list.length ? `M${x(0)} 101` + list.map((value, at) => `L${x(at)} ${(99 - value / top * 95).toFixed(2)}`).join('') + 'L300 101Z' : ''); words();
  };
  return own;
}

const STATES = { empty: 'No model is loaded', loading: 'Loading', idle: 'Ready for a question', reading: 'Reading a question', writing: 'Writing an answer' };
let status = null;
function showStatus() {
  const head = h('span', { class: 'soft num hidephone title' });
  top(head, btn(S.paused ? 'Go on' : 'Pause', () => { S.paused = !S.paused; showStatus(); }));
  if (status) { status.head = head; status.tell(); $('body').replaceChildren(status.node); if (!S.paused) lookNumbers(); return; }
  const state = h('h1', {}, 'Asking the server'), doing = h('span', { class: 'soft num' }), part = h('i'), bar = h('div', { class: 'bar', hidden: true }, part), reads = curve('Reading'), writes = curve('Writing');
  const first = h('span'), known = h('span'), knownNote = h('small'), cards = h('div'), counts = h('div', { class: 'counts' }), heat = h('div', { class: 'heat' }), average = h('p', { class: 'soft small' }), experts = h('section', { class: 'box', hidden: true }, h('h2', { style: 'margin-bottom:9px' }, 'Experts found on a card, for each block of the model'), heat, h('div', { style: 'margin-top:9px' }, average));
  const rest = h('div', { hidden: true, style: 'display:grid;gap:14px;grid-template-columns:minmax(0,1fr)' }, h('div', { class: 'tiles' }, writes.node, reads.node, h('section', { class: 'box' }, h('h2', {}, 'First word'), h('div', { class: 'big' }, first, h('small', {}, 's to read the last question'))), h('section', { class: 'box' }, h('h2', {}, 'Known text'), h('div', { class: 'big' }, known, knownNote))),
    h('section', { class: 'box' }, h('h2', { style: 'margin-bottom:6px' }, 'Cards and RAM'), cards), h('section', { class: 'box' }, h('h2', { style: 'margin-bottom:10px' }, 'Since the start'), counts), experts);
  status = { head, state, node: h('div', { class: 'page' }, h('div', { class: 'in' }, h('div', { class: 'state' }, state, doing, bar), rest)), last: null, tell() { const own = status.last; status.head.textContent = own?.uptime == null ? '' : `${own.model}, running for ${span(own.uptime)}, chats up to ${n(own.context)} tokens`; } };

  const row = (name, note, parts, of) => h('div', { class: 'mem' }, h('div', {}, h('b', {}, name), h('div', { class: 'soft small num' }, note)), h('div', { class: 'bar', role: 'img', 'aria-label': `${name}: ${of}` }, parts.map(([value, kind, title]) => h('i', { class: kind, style: `width:${Math.min(100, value * 100)}%`, title }))), h('span', { class: 'num small of' }, of));
  const figure = (name, value, note) => h('div', {}, h('span', { class: 'soft small' }, name), h('b', {}, value), note && h('span', { class: 'soft small' }, note));
  status.show = own => {
    const { progress } = own, isEmpty = own.state === 'empty' || own.state === 'loading'; status.last = own; status.tell();
    state.textContent = STATES[own.state] ?? own.state; if (own.state === 'loading') state.textContent += ' ' + (own.model ?? '');
    rest.hidden = isEmpty; bar.hidden = own.state !== 'reading';
    if (progress) part.style.width = progress.done / Math.max(1, progress.prompt) * 100 + '%';
    const waits = own.requests?.waiting ?? 0, line = waits ? `${waits === 1 ? 'One request is' : n(waits) + ' requests are'} waiting.` : 'Nobody is waiting.';
    doing.textContent = own.state === 'empty' ? 'The cards are free. The next question loads a model.' : own.state === 'loading' ? 'Questions wait until it is ready.'
      : (own.state === 'reading' && progress ? `${n(progress.done)} of ${n(progress.prompt)} tokens, ${n(progress.known)} of them known. ` : own.state === 'writing' && progress ? `${n(progress.written)} tokens so far, after a prompt of ${n(progress.prompt)}. ` : '') + line;
    if (isEmpty) return;
    const { tokens, requests, chats, memory, drafts, last } = own, sent = tokens.read + tokens.known;
    reads.show(own.now.read, own.history.read, last.read); writes.show(own.now.written, own.history.written, last.written);
    first.textContent = requests.answered ? n(last.first_token, last.first_token < 10 ? 1 : 0) : '–'; known.textContent = sent ? n(tokens.known / sent * 100) : '–'; knownNote.textContent = '% of what was sent since the start';
    const top = Math.max(memory.ram_highest, 1), earlier = Math.min(chats.ram_bytes, memory.ram);
    cards.replaceChildren(...own.cards.map(card => row(`Card ${card.card}, ${card.name}`, `${card.load == null ? '–' : card.load + '%'} load, ${card.heat == null ? '–' : card.heat + ' °C'}, ${card.power == null ? '–' : n(card.power)} of ${card.power_limit == null ? '–' : n(card.power_limit)} W`, card.total ? [[(card.used ?? 0) / card.total, 'w1', 'In use']] : [], `${size(card.used)} of ${size(card.total)}`)),
      row('RAM', memory.swap ? size(memory.swap) + ' of it in swap' : 'no swap in use', [[(memory.ram - earlier) / top, 'w1', 'Model: ' + size(memory.ram - earlier)], [earlier / top, 'w2', 'Earlier chats: ' + size(earlier)]], `${size(memory.ram)}, highest ${size(memory.ram_highest)}`),
      h('div', { class: 'key', style: 'margin-top:6px' }, h('span', { style: '--k:var(--own)' }, 'In use'), h('span', { style: '--k:var(--sand)' }, 'Earlier chats, so that their next question starts at once')));
    counts.replaceChildren(...[figure('Tokens read', n(tokens.read), n(tokens.known) + ' more were known'), figure('Tokens written', n(tokens.written)), figure('Answers', n(requests.answered), n(requests.failed) + ' failed'),
      figure('Waiting now', n(requests.waiting)), figure('Waited over 1 s', share(requests.waited_long), `of ${n(requests.waited)} requests, the longest ${n(requests.wait_highest, 1)} s`), figure('Chats in RAM', n(chats.ram), size(chats.ram_bytes)), figure('Chats on disk', n(chats.disk), size(chats.disk_bytes)),
      own.experts.hits != null && figure('Experts on a card', share(own.experts.hits), n(own.experts.copies) + ' copied'), drafts.tried > 0 && figure('Guesses that were right', share(drafts.share), `${n(drafts.accepted)} of ${n(drafts.tried)} tokens`)].filter(Boolean));
  };
  status.experts = list => {
    experts.hidden = !list.length; const known = list.filter(own => own.hits != null);
    average.textContent = (known.length ? n(known.reduce((sum, own) => sum + own.hits, 0) / known.length * 100) + '% on average over the blocks. ' : '') + 'Below each share: the block, and how many of its experts are on the card. Paler blocks have to ask the processor more often. Changes after each answer.';
    // The colour begins at 50%, since lower shares are rare, and ends where the text can still be read on it.
    heat.replaceChildren(...list.map(own => h('div', { style: own.hits == null ? null : `--h:${Math.max(0, (own.hits - .5) * 90)}%`, title: `Block ${own.block} on card ${own.card}: ${own.slots} of ${own.experts} experts have a slot, ${own.uses == null ? 'uses are not counted' : n(own.uses) + ' uses'}` }, h('b', {}, own.hits == null ? '–' : n(own.hits * 100) + '%'), `b${own.block} ${own.slots}`)));
  };
  $('body').replaceChildren(status.node); if (!S.paused) lookNumbers();
}

let statusTimer, round = 0;
async function lookNumbers() {
  clearTimeout(statusTimer); if (S.view !== 'status' || S.paused) return;
  try {
    const own = await get('/numbers', { quiet: true }); if (S.view !== 'status') return;
    status.show(own); if (S.gone) look();
    if (round++ % 7 === 0) status.experts((await get('/experts', { quiet: true })).blocks ?? []);
  } catch { round = 0; look(); }
  clearTimeout(statusTimer); if (S.view === 'status' && !S.paused) statusTimer = setTimeout(lookNumbers, document.hidden ? 15000 : 1500);
}
