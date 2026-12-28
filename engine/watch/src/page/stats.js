// ---- the statistics: what the lines that the server keeps add up to. The server gives the sums, and nothing is counted here.
const { showStats, leaveStats } = (() => {
  const SPANS = { 1: 'Today', 7: '7 days', 30: '30 days', all: 'All' }, VIEW = { span: '7', model: '', app: '', what: 'tokens', by: 'apps', price: '', table: {} };
  const TOLD = { 'ctx-size': 'Longest chat', draft: 'Guess ahead', 'draft-k': 'Tokens guessed at once', threads: 'Processor threads', cores: 'Processor cores', 'batch-size': 'Tokens read at once', 'cache-gib': 'RAM for earlier chats, GiB', 'ram-gib': 'RAM for the model, GiB', gpu: 'Card', backend: 'Cards or processor',
    'cache-type-k': 'Form of the keys', 'cache-type-v': 'Form of the values', 'prefer-loaded': 'Prefer experts on the cards', slots: 'Experts on the cards', 'spare-mib': 'Room left on the cards, MiB', 'first-blocks': 'Blocks on the first card', 'image-max-tokens': 'Tokens for a picture', 'mmproj-device': 'Where pictures are read' };
  const CAUSES = { new: 'A new file or a long text', changed: 'The app changed the start of the chat, or it was not known any more', mixed: 'Much of the chat was new or not known any more', turn: 'Another answer came first', load: 'The model had to load' };
  const RECORDS = { fastest: ['Fastest answer', own => speed(own) + ' tokens/s, of those with 100 tokens or more'], longest: ['Longest answer', own => n(own) + ' tokens'], thinking: ['Longest thinking', own => n(own) + ' tokens'], chat: ['Longest chat', own => n(own) + ' tokens'], saved: ['Most waiting saved', own => 'about ' + long(own)], day: ['Busiest day', own => n(own) + (own === 1 ? ' answer' : ' answers')] };
  const many = count => count === 1 ? '1 answer' : n(count) + ' answers';
  const DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], two = value => String(value).padStart(2, '0'), at = seconds => new Date(seconds * 1000);
  const date = seconds => at(seconds).toLocaleDateString('en', { day: 'numeric', month: 'short', ...(Date.now() / 1000 - seconds > 300 * 86400 ? { year: 'numeric' } : {}) }), weekday = seconds => at(seconds).toLocaleDateString('en', { weekday: 'short' });
  const long = s => s < 90 ? n(s, s < 10 ? 1 : 0) + ' s' : s < 5400 ? n(s / 60, s < 600 ? 1 : 0) + ' min' : n(s / 3600, 1) + ' h', short = value => value >= 1e6 ? n(value / 1e6, 1) + 'M' : value >= 1e4 ? n(value / 1e3) + 'K' : n(value, value < 10 && value % 1 ? 1 : 0);
  const watts = joules => { const hours = joules / 3600; return hours >= 1000 ? [n(hours / 1000, 1), 'kWh'] : [n(hours, hours < 10 ? 1 : 0), 'Wh']; }, sum = (list, of) => list.reduce((all, own) => all + of(own), 0);
  // What the columns count. The numbers are the places in the server's parts of a column.
  const WHAT = { tokens: ['Tokens written', own => own[0], n], answers: ['Answers', own => own[1], n], time: ['Working time', own => own[2], long], energy: ['Energy of the cards', own => own[3], own => watts(own).join(' ')] };
  let told = null, colours = {}, asked = 0, timer, waits = false;

  /** Each model keeps its colour, whatever is chosen. Those that are known have their own, and others get the next one that is left. */
  function paint(models) {
    const free = ['x1', 'x2', 'x3', 'muse', 'nemochonk', 'qwen4']; colours = {};
    const take = (name, key) => { const place = free.indexOf(key); if (place < 0) return false; free.splice(place, 1); colours[name] = `var(--m-${key})`; return true; };
    const rest = models.filter(name => { const key = /qwen/i.test(name) ? 'qwen4' : /nemo/i.test(name) ? 'nemochonk' : /muse/i.test(name) ? 'muse' : null; return !(key && take(name, key)); });
    for (const name of rest) if (!free.length || !take(name, free[0])) colours[name] = 'var(--soft)';
  }

  // The box beside the pointer. The same comes with the keyboard, and each part says it to a screen reader too.
  function hint(event, title, rows) {
    const tip = $('tip') ?? document.body.appendChild(h('div', { id: 'tip', 'aria-hidden': 'true' })), place = event.target.getBoundingClientRect(), x = event.clientX || place.left + place.width / 2, y = event.clientY || place.top;
    tip.hidden = false; tip.replaceChildren(h('div', {}, title), ...rows.map(([value, name, colour]) => h('div', {}, colour && h('i', { style: 'background:' + colour }), h('b', {}, value), name)));
    tip.style.left = Math.max(8, Math.min(innerWidth - tip.offsetWidth - 8, x + 14)) + 'px'; tip.style.top = Math.max(8, Math.min(innerHeight - tip.offsetHeight - 8, y - tip.offsetHeight - 10)) + 'px';
  }
  const unhint = () => { if ($('tip')) $('tip').hidden = true; };
  const tells = (title, rows) => ({ onpointermove: event => hint(event, title, rows), onfocus: event => hint(event, title, rows), onpointerleave: unhint, onblur: unhint });
  /** One stop of Tab for many parts. The arrows go from one to the next. */
  function roam(parts, across = 0) {
    parts.forEach((own, place) => { own.tabIndex = place === parts.length - 1 ? 0 : -1; own.addEventListener('keydown', event => {
      const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -across, ArrowDown: across }[event.key], next = step && parts[place + step]; if (step) event.preventDefault();
      if (next) { for (const one of parts) one.tabIndex = -1; next.tabIndex = 0; next.focus(); }
    }); });
    return parts;
  }

  const legend = (list, kind) => list.length > 1 && h('div', { class: 'legend' }, list.map(([name, own]) => h('span', {}, h('i', { class: kind, style: 'background:' + own }), name)));
  const grid = (head, rows) => h('div', { class: 'scroll' }, h('table', {}, h('thead', {}, h('tr', {}, head.map((own, place) => h('th', { class: place > 0 && 'r' }, own)))), h('tbody', {}, rows.map(own => h('tr', {}, own.map((one, place) => h('td', { class: place > 0 && 'r' }, one)))))));
  function card(key, title, note, chart, table, ...more) {
    const open = VIEW.table[key], turn = () => { VIEW.table[key] = !open; paintStats(); };
    return h('section', { class: 'box card', id: 'card-' + key }, h('header', {}, h('h2', {}, title), more, btn(open ? 'Chart' : 'Table', turn, 'btn plain', { id: 'turn-' + key, 'aria-label': (open ? 'Chart: ' : 'Table: ') + title })), note && h('p', { class: 'say' }, note), open ? grid(...table) : chart());
  }
  const nothing = text => h('p', { class: 'soft none' }, text);
  function scale(most) { const raw = Math.max(most, 1e-6) / 3, ten = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(own => own * ten).find(own => own >= raw * .9999), top = Math.ceil(Math.max(most, 1e-6) / step - 1e-9) * step; return { top, lines: Array.from({ length: Math.round(top / step) + 1 }, (_, place) => place * step) }; }
  const lines = (own, tell) => own.lines.map(value => h('div', { class: 'g', style: `bottom:${value / own.top * 100}%` }, h('span', {}, tell(value))));
  const ticks = list => { const each = Math.ceil(list.length / (innerWidth < 760 ? 5 : 10)); return h('div', { class: 'ticks', 'aria-hidden': 'true' }, list.map((own, place) => h('span', {}, place % each === 0 ? own : ''))); };
  /** Columns of parts that stand on each other: { name, full, parts: [[name, value, colour], ...], label }. */
  function columns(title, list, tell, high = 210, edge = short) {
    const own = scale(Math.max(...list.map(one => sum(one.parts, part => part[1])))); if (!list.some(one => one.parts.some(part => part[1]))) return nothing('Nothing to show here for this time');
    return h('div', { class: 'above' }, h('div', { class: 'plot', style: `height:${high}px` }, lines(own, edge), h('div', { class: 'cols', role: 'group', 'aria-label': title }, roam(list.map(one => { const parts = one.parts.filter(part => part[1]); return h('div', { class: 'col', role: 'img', 'aria-label': one.full + ': ' + (parts.map(part => part[0] + ' ' + tell(part[1])).join(', ') || 'none'), ...tells(one.full, parts.length ? parts.map(part => [tell(part[1]), part[0], part[2]]) : [['none', '']]) },
      h('div', {}, parts.map(part => h('i', { style: `height:${Math.max(1, part[1] / own.top * high - 2)}px;background:${part[2]}` })), one.label && h('em', {}, one.label))); })))), ticks(list.map(one => one.name)));
  }
  /** The usual speed of each model over time, with the changed settings as numbered lines. */
  function curves(buckets, series, marks) {
    const known = series.flatMap(own => own.values).filter(own => own != null); if (!known.length) return nothing('No answer here was long enough to tell a speed');
    const own = scale(Math.max(...known)), x = place => (place + .5) / buckets.length * 100, y = value => 100 - value / own.top * 100, plot = h('div', { class: 'plot line', tabindex: 0, role: 'img', 'aria-label': 'Writing speed over time. The arrow keys move through it, and the button Table shows all values.' }), svg = draw('svg', { viewBox: '0 0 100 100', preserveAspectRatio: 'none' });
    plot.append(...lines(own, short), svg);
    for (const one of series) {
      const dots = one.values.map((value, place) => [value, place]).filter(([value]) => value != null); if (!dots.length) continue;
      const path = draw('path', { d: dots.map(([value, place], first) => (first ? 'L' : 'M') + x(place).toFixed(2) + ' ' + y(value).toFixed(2)).join('') }), [value, place] = dots.at(-1); path.style.stroke = one.colour; svg.append(path); plot.append(h('div', { class: 'd', style: `left:${x(place)}%;top:${y(value)}%;background:${one.colour}` }));
    }
    const from = buckets[0].at, all = buckets.at(-1).end - from; for (const mark of marks) plot.append(h('div', { class: 'mark', style: `left:${(mark.at - from) / all * 100}%` }, h('b', {}, mark.number)));
    let cross = null, here = buckets.length - 1;
    const tell = event => { cross ??= plot.appendChild(h('div', { class: 'x' })); cross.style.left = x(here) + '%'; const rows = series.map(one => [one.values[here] == null ? 'none' : speed(one.values[here]) + ' tokens/s', one.name, one.colour]); hint(event, buckets[here].full, rows); if (event.type === 'keydown') say(buckets[here].full + ': ' + rows.map(row => row[1] + ' ' + row[0]).join(', ')); }, hide = () => { cross?.remove(); cross = null; unhint(); };
    plot.addEventListener('pointermove', event => { const place = plot.getBoundingClientRect(); here = Math.max(0, Math.min(buckets.length - 1, Math.floor((event.clientX - place.left) / place.width * buckets.length))); tell(event); });
    plot.addEventListener('keydown', event => { const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key]; if (!step) return; event.preventDefault(); here = Math.max(0, Math.min(buckets.length - 1, here + step)); tell(event); });
    plot.addEventListener('pointerleave', hide); plot.addEventListener('blur', hide);
    return h('div', { class: 'above' }, plot, ticks(buckets.map(one => one.name)));
  }
  const bars = (title, list, tell) => { const most = Math.max(...list.map(own => own[1]), 1e-9); return h('div', { role: 'group', 'aria-label': title }, roam(list.map(([name, value, more]) => h('div', { class: 'hbar', role: 'img', 'aria-label': `${name}: ${tell(value)} ${more}`, ...tells(name, [[tell(value), more]]) }, h('span', {}, name), h('div', {}, h('i', { style: `width:${value / most * 70}%` }), h('span', { class: 'num' }, tell(value))))), 1)); };

  /** Compared with the time before. `good` is 1 if more is better, -1 if less is, and 0 if neither. */
  function delta(now, before, good) {
    if (!told.before) return h('div', { class: 'delta' }, 'counted since ' + date(told.since)); if (now == null || !before) return h('div', { class: 'delta' }, 'nothing to compare with');
    const part = now / before - 1, small = Math.abs(part) < .03, sign = part > 0 ? 1 : -1, than = VIEW.span === '1' ? 'yesterday until now' : `the ${VIEW.span} days before`;
    return h('div', { class: 'delta' + (small || !good ? '' : sign === good ? ' up' : ' down') }, small ? `about as ${VIEW.span === '1' ? 'yesterday' : 'before'}` : `${part > 0 ? '▲' : '▼'} ${n(Math.abs(part) * 100)}% ${good ? (sign === good ? 'better' : 'worse') : (part > 0 ? 'more' : 'less')} than ${than}`);
  }
  function changed(marks) {
    const shown = (own, value) => value === '' ? 'not set' : /^\d{4,}$/.test(value) ? n(value) : value;
    const row = own => {
      const { before, after } = own, part = (after.speed / before.speed - 1) * 100, few = Math.min(before.timed, after.timed) < 10;
      const result = !own.whole ? 'The time before wasn’t all counted' : few ? 'Too few answers to say' : Math.abs(part) < 5 ? 'No clear difference' : h('b', { class: part > 0 ? 'up' : 'down' }, part > 0 ? `▲ ${n(part)}% faster` : `▼ ${n(-part)}% slower`);
      return h('tr', {}, h('td', { class: 'num' }, own.number), h('td', {}, own.settings.map(one => h('div', {}, h('b', {}, TOLD[one.name] ?? one.name), h('span', { class: 'soft small' }, ` ${shown(one, one.from)} → ${shown(one, one.to)}`))), h('div', { class: 'soft small' }, date(own.at))), h('td', {}, own.model), h('td', { class: 'r' }, speed(before.speed), h('div', { class: 'soft small' }, many(before.timed))), h('td', { class: 'r' }, speed(after.speed), h('div', { class: 'soft small' }, many(after.timed) + (own.over ? '' : ' so far'))), h('td', {}, result));
    };
    return h('section', { class: 'box card', id: 'card-changes' }, h('header', {}, h('h2', {}, 'Did your changes help?')), h('p', { class: 'say' }, 'The usual tokens per second in the 7 days before and after each start with other settings, up to the next one, for the same model and chats up to 50,000 tokens. The time chosen above doesn’t count here. Something else may have changed too, so this is no proof.'),
      h('div', { class: 'scroll' }, h('table', { style: 'min-width:700px' }, h('thead', {}, h('tr', {}, ['', 'Change', 'Model', 'Before', 'After', 'Result'].map((name, place) => h('th', { class: (place === 3 || place === 4) && 'r' }, name)))), h('tbody', {}, [...marks].reverse().map(row)))));
  }

  /** The names and the edges of the columns in time. */
  function named() {
    return told.buckets.map(own => {
      const name = told.step === 3600 ? two(at(own.at).getHours()) + ':00' : told.buckets.length <= 7 ? weekday(own.at) : date(own.at), weeks = told.step / 604800;
      return { ...own, name, full: told.step === 3600 ? `${weekday(own.at)}, ${two(at(own.at).getHours())}:00 to ${two(at(own.end).getHours())}:00` : told.step === 86400 ? `${weekday(own.at)}, ${date(own.at)}` : `${weeks === 1 ? 'Week' : weeks + ' weeks'} from ${date(own.at)}` };
    });
  }

  function parts() {
    const { now, before, main } = told, buckets = named(), models = now.models.map(own => own.name), what = WHAT[VIEW.what], price = Number(VIEW.price.replace(',', '.')), said = VIEW.span === '1' ? 'today' : VIEW.span === 'all' ? 'since ' + date(told.since) : 'in the last ' + VIEW.span + ' days';
    const words = now.written * .75, pages = Math.round(words / 300), quick = own => own?.models.find(one => one.name === main)?.speed ?? null, energy = now.joules == null ? ['–', 'not known'] : watts(now.joules), saved = long(now.saved).split(' ');
    const tile = (name, value, unit, change, note) => h('section', { class: 'box' }, h('h2', {}, name), h('div', { class: 'big' }, value, ' ', h('small', {}, unit)), change, note && h('div', { class: 'delta' }, note));
    const paid = now.joules != null && price > 0 ? `, costs ${n(now.joules / 3.6e6 * price, 2)}` : '', some = now.measured < now.answers && now.joules != null ? `Known for ${n(now.measured)} of ${n(now.answers)} answers. ` : '', full = !some && (!before || before.measured === before.answers);
    const marks = told.changes.filter(own => !VIEW.model || own.model === VIEW.model), seen = marks.filter(own => own.at > buckets[0].at && own.at < buckets.at(-1).end), usual = buckets.map(own => own.models.map(one => one[4]));
    const phases = [['Waiting', now.waited, 1], ['Reading', now.reading, 2], ['Thinking', Math.min(now.thinking, now.writing), 3], ['Writing', Math.max(0, now.writing - now.thinking), 4]], total = sum(phases, own => own[1]) || 1, part = own => n(own[1] / total * 100) + '%';
    const slow = told.slow.filter(own => own.answers).sort((a, b) => b.seconds - a.seconds).map(own => [CAUSES[own.cause] ?? own.cause, own.seconds, own.answers === 1 ? 'in 1 answer' : `in ${n(own.answers)} answers`]);
    const lengths = told.lengths.map((own, place) => [['to 4K', 'to 16K', 'to 64K', 'to 128K', 'more'][place], own.speed, own.timed]), firsts = told.firsts.map((own, place) => [['under 1 s', '1 to 3 s', '3 to 10 s', '10 to 30 s', 'over 30 s'][place], own]);
    const most = Math.max(...told.hours.flat(), 1), list = now[VIEW.by], cells = roam(told.hours.flatMap((own, day) => own.map((many, hour) => h('i', { role: 'img', 'aria-label': `${DAYS[day]}, ${two(hour)}:00 to ${two(hour + 1)}:00: ${n(many)} answers`, style: `background:color-mix(in srgb,var(--s4) ${many ? 12 + many / most * 88 : 0}%,var(--track))`, ...tells(`${DAYS[day]}, ${two(hour)}:00 to ${two(hour + 1)}:00`, [[n(many), many === 1 ? 'answer' : 'answers']]) }))), 24);
    return [
      h('section', { class: 'hero', 'aria-label': 'In short' }, h('b', {}, n(now.written)), h('div', {}, h('p', {}, h('strong', {}, 'tokens written ' + said), `, in ${now.answers === 1 ? '1 answer' : n(now.answers) + ' answers'}. ${words >= 100 ? `That is about ${n(Math.round(words / 100) * 100)} words${pages > 3 ? `, or a book of ${n(pages)} pages` : ''}.` : ''}`), delta(now.written, before?.written, 0))),
      h('div', { class: 'tiles' }, tile('Usual speed' + (main ? ' of ' + main : ''), speed(quick(now)), 'tokens/s', delta(quick(now), quick(before), 1)), tile('Usual wait for the first word', now.first == null ? '–' : n(now.first, now.first < 10 ? 1 : 0), 's', delta(now.first, before?.first, -1)),
        tile('Waiting saved by known text', saved[0], saved[1] + ', estimated', delta(now.saved, before?.saved, 0)), tile('Energy of the cards', energy[0], energy[1] + paid, now.joules != null && full && delta(now.joules, before?.joules, 0), some + 'Without the processor and the RAM')),
      card('use', what[0], told.step === 3600 ? 'For each hour.' : told.step === 86400 ? 'For each day.' : told.step === 604800 ? 'For each week.' : `For each ${told.step / 604800} weeks.`, () => h('div', {}, columns(what[0], buckets.map(own => ({ name: own.name, full: own.full, parts: models.map((name, place) => [name, what[1](own.models[place]), colours[name]]) })), what[2], 210, VIEW.what === 'time' ? long : VIEW.what === 'energy' ? own => watts(own).join(' ') : short), legend(models.map(name => [name, colours[name]]))),
        [['When', ...models], buckets.map(own => [own.full, ...models.map((_, place) => what[2](what[1](own.models[place])))])], h('select', { class: 'btn', id: 'pick-what', 'aria-label': 'What the columns count', onchange: event => { VIEW.what = event.target.value; paintStats(); } }, Object.entries(WHAT).map(([key, own]) => h('option', { value: key, selected: key === VIEW.what }, own[0])))),
      card('speed', 'Writing speed', `The usual tokens per second: half of the answers were faster, half slower. ${seen.length ? 'The numbered lines are starts with other settings.' : ''}`, () => h('div', {}, curves(buckets, models.map((name, place) => ({ name, colour: colours[name], values: usual.map(own => own[place]) })), seen), legend(models.map(name => [name, colours[name]]), 'l')), [['When', ...models], buckets.map((own, row) => [own.full, ...models.map((_, place) => speed(usual[row][place]))])]),
      marks.length > 0 && changed(marks),
      h('div', { class: 'two' }, card('time', 'Where the time went', `${long(total)} in all.`, () => h('div', {}, h('div', { class: 'split', role: 'group', 'aria-label': 'Parts of the time' }, roam(phases.filter(own => own[1] > 0).map(own => h('i', { role: 'img', 'aria-label': `${own[0]}: ${long(own[1])}, ${part(own)}`, class: 's' + own[2], style: `flex:${own[1]} 0 0`, ...tells(own[0], [[long(own[1]), part(own), `var(--s${own[2]})`]]) }, own[1] / total > .14 ? part(own) : '')))), legend(phases.map(own => [own[0], `var(--s${own[2]})`])), now.saved > 1 && h('p', { class: 'say', style: 'margin:16px 0 0' }, `Without the text that was already known, reading would have taken about ${long(now.saved)} more. Estimated from how fast each model usually reads.`)), [['Part', 'Time', 'Share'], phases.map(own => [own[0], long(own[1]), part(own)])]),
        card('slow', 'Why some answers started late', 'The time until their first word, by the cause.', () => slow.length ? bars('Causes', slow, long) : nothing('No answer started late'), [['Cause', 'Waited', 'Answers'], slow.map(own => [own[0], long(own[1]), own[2].replace(/\D/g, '')])])),
      h('div', { class: 'two' }, card('length', 'Speed and length of the chat', `${main ?? ''}, the usual tokens per second, by the tokens in the chat.`, () => columns('Speed by length of the chat', lengths.map(([name, value, many]) => ({ name, full: name === 'more' ? 'More than 128K tokens in the chat' : `Chats ${name} tokens`, parts: [[`tokens/s, ${n(many)} answers`, value ?? 0, 'var(--s3)']], label: value ? speed(value) : 'none' })), speed, 170), [['Tokens in the chat', 'Tokens/s', 'Answers'], lengths.map(own => [own[0], speed(own[1]), n(own[2])])]),
        card('first', 'Wait for the first word', `${n(told.firsts[0] / now.answers * 100)}% of the answers began within a second.`, () => columns('Answers by their wait', firsts.map(([name, many]) => ({ name, full: name, parts: [[`answers, ${n(many / now.answers * 100)}%`, many, 'var(--s3)']], label: n(many) })), n, 170), [['Wait', 'Answers'], firsts.map(own => [own[0], n(own[1])])])),
      card('hours', 'When you use it', null, () => h('div', {}, h('div', { class: 'week', role: 'group', 'aria-label': 'Answers for each hour of the week' }, told.hours.flatMap((_, day) => [h('span', { 'aria-hidden': 'true' }, DAYS[day]), ...cells.slice(day * 24, day * 24 + 24)]), h('span'), Array.from({ length: 24 }, (_, hour) => h('span', { 'aria-hidden': 'true', class: 'hour' }, hour % 6 ? '' : two(hour)))), h('div', { class: 'legend' }, h('span', {}, 'none ', [0, 34, 67, 100].map(own => h('i', { style: `margin:0 2px;background:color-mix(in srgb,var(--s4) ${own}%,var(--track))` })), ` ${n(most)} ${most === 1 ? 'answer' : 'answers'} in an hour`))),
        [['Day', '0 to 6', '6 to 12', '12 to 18', '18 to 24'], told.hours.map((own, day) => [DAYS[day], ...[0, 6, 12, 18].map(hour => n(sum(own.slice(hour, hour + 6), one => one)))])]),
      h('section', { class: 'box card', id: 'card-compared' }, h('header', {}, h('h2', {}, 'Compared'), h('div', { class: 'seg', role: 'group', 'aria-label': 'Compare by' }, [['apps', 'Apps'], ['models', 'Models']].map(([key, name]) => h('button', { type: 'button', id: 'by-' + key, class: VIEW.by === key && 'on', 'aria-pressed': String(VIEW.by === key), onclick: () => { VIEW.by = key; paintStats(); } }, name)))),
        list.some(own => own.mixed) && h('p', { class: 'say' }, 'An app that used several models has no speed here, since those of different models are never mixed. Choose a model above to see it.'),
        h('div', { class: 'scroll' }, h('table', { style: 'min-width:660px' }, h('thead', {}, h('tr', {}, [VIEW.by === 'apps' ? 'App' : 'Model', 'Answers', 'Written', 'Tokens/s', 'First word', 'Known text', 'Energy'].map((name, place) => h('th', { class: place > 0 && 'r' }, name)))), h('tbody', {}, list.map(own => h('tr', {}, h('td', {}, own.name), [n(own.answers), n(own.written), own.mixed ? 'several models' : speed(own.speed), own.first == null ? '–' : n(own.first, 1) + ' s', own.known + own.read ? n(own.known / (own.known + own.read) * 100) + '%' : '–', own.joules == null ? '–' : watts(own.joules).join(' ')].map(one => h('td', { class: 'r' }, one)))))))),
      h('section', { class: 'box card', id: 'card-records' }, h('header', {}, h('h2', {}, 'Records')), h('div', { class: 'recs' }, told.records.filter(own => RECORDS[own.name]).map(own => h('div', {}, h('span', { class: 'soft small' }, RECORDS[own.name][0]), h('b', {}, RECORDS[own.name][1](own.value)), h('span', { class: 'soft small' }, [own.model, date(own.at)].filter(Boolean).join(', '))))))];
  }

  /** What is chosen, as the server wants it. The days begin where the user lives. */
  function query() {
    const own = new URLSearchParams(), day = new Date(); day.setHours(0, 0, 0, 0); if (VIEW.span !== 'all') { day.setDate(day.getDate() - Number(VIEW.span) + 1); own.set('from', Math.floor(day.getTime() / 1000)); }
    if (VIEW.model) own.set('model', VIEW.model); if (VIEW.app) own.set('app', VIEW.app); return own.toString() ? '?' + own : '';
  }
  async function save() {
    try { const place = URL.createObjectURL(await (await ask('/stats/table' + query())).blob()); h('a', { href: place, download: 'rattlesnake-statistics.csv' }).click(); setTimeout(() => URL.revokeObjectURL(place), 60000); toast('The lines of what is chosen are saved as a table'); } catch (error) { toast(plainly(error)); }
  }
  function remove() {
    const line = 'rattlenode config set count-answers ' + (told.counting ? 'no' : 'yes'), page = PAGES.find(own => own.key === 'settings');
    const box = h('dialog', { 'aria-label': 'Delete or turn off' }, h('form', { method: 'dialog' }, h('h2', {}, 'Delete or turn off'), h('p', {}, told.all ? `${n(told.all)} ${told.all === 1 ? 'answer' : 'answers'} since ${date(told.since)} ${told.all === 1 ? 'is' : 'are'} counted. Deleting them can’t be undone.` : 'Nothing is counted yet.'),
      h('p', {}, told.counting ? 'To stop counting, type this in a terminal. It counts from the next start of the server on, and the old numbers stay.' : 'This server doesn’t count its answers. To count them from the next start on, type this in a terminal.'), h('code', {}, line),
      h('div', { class: 'ends-row' }, told.all > 0 && btn('Delete all', async () => { box.close(); try { await ask('/stats', { method: 'DELETE' }); toast('All statistics are deleted'); } catch (error) { toast(plainly(error)); } lookStats(); }, 'btn bad'), btn('Copy the line', () => copy(line)), page && btn('Settings', () => { box.close(); go('settings'); }), h('button', { class: 'btn go' }, 'Close'))));
    box.addEventListener('close', () => box.remove()); document.body.append(box); box.showModal();
  }

  /** Draws what was told last. Place and focus stay where they were. */
  function paintStats() {
    if (S.view !== 'stats' || !told) return;
    const old = $('stats'), place = old?.scrollTop ?? 0, had = old?.contains(document.activeElement) ? document.activeElement.id : ''; paint(told.names.models); unhint();
    const pick = (key, name, list) => h('select', { class: 'btn', id: 'pick-' + key, 'aria-label': name, onchange: event => { VIEW[key] = event.target.value; lookStats(); } }, h('option', { value: '' }, name), (VIEW[key] && !list.includes(VIEW[key]) ? [...list, VIEW[key]] : list).map(own => h('option', { value: own, selected: VIEW[key] === own }, own)));
    const page = h('div', { class: 'page', id: 'stats' }, h('div', { class: 'in' }, h('h1', {}, 'Statistics'),
      h('div', { class: 'filters' }, h('div', { class: 'seg', role: 'group', 'aria-label': 'Time' }, Object.entries(SPANS).map(([key, name]) => h('button', { type: 'button', id: 'span-' + key, class: VIEW.span === key && 'on', 'aria-pressed': String(VIEW.span === key), onclick: () => { VIEW.span = key; lookStats(); } }, name))), pick('model', 'All models', told.names.models), pick('app', 'All apps', told.names.apps)),
      !told.counting && told.all > 0 && h('p', { class: 'why' }, 'This server doesn’t count its answers. These are the numbers from before.'), told.cut && h('p', { class: 'why' }, 'There are more answers than can be counted at once, so the oldest ones are left out.'),
      told.now.answers ? parts() : h('div', { class: 'box' }, nothing(told.all ? 'No answers here for this time, model and app' : told.counting ? 'Nothing is counted yet. The next answer is the first one.' : 'This server doesn’t count its answers. “Delete or turn off” says how to turn it on.')),
      h('section', { class: 'box last' }, h('p', { class: 'soft' }, 'Only numbers are kept, for example times and counts, with the names of the model and the app. Your questions and answers are never part of it.', told.skipped > 0 && ` ${n(told.skipped)} broken ${told.skipped === 1 ? 'line is' : 'lines are'} left out.`), h('label', {}, 'Price of 1 kWh ', h('input', { id: 'price', class: 'field', inputmode: 'decimal', placeholder: 'not set', autocomplete: 'off', value: VIEW.price, onchange: event => { VIEW.price = event.target.value; paintStats(); } })), btn('Save as a table', save, 'btn', { id: 'save-table' }), btn('Delete or turn off', remove, 'btn', { id: 'turn-off' }))));
    $('body').replaceChildren(page); page.scrollTop = place; if (had) $(had)?.focus({ preventScroll: true });
  }

  /** Asks for the sums. Only the last question counts, if several are on their way. */
  async function lookStats(quiet = false) {
    clearTimeout(timer); const own = ++asked; waits = true;
    try {
      const answer = await get('/stats' + query(), { quiet }); if (own !== asked) return;
      told = answer; paintStats();
    } catch (error) {
      if (own !== asked) return;
      if (S.view === 'stats' && !(quiet && told)) $('body').replaceChildren(h('div', { class: 'page', id: 'stats' }, h('div', { class: 'in' }, h('h1', {}, 'Statistics'), h('div', { class: 'box' }, nothing(plainly(error)), h('div', { class: 'none' }, btn('Try again', () => lookStats()))))));
    } finally { if (own === asked) { waits = false; if (S.view === 'stats') timer = setTimeout(again, 60000); } }
  }
  /** New answers come in by themselves, but not under the hands of somebody who reads a chart. */
  function again() { if (S.view !== 'stats') return; const isRead = document.hidden || $('tip')?.hidden === false || $('stats')?.contains(document.activeElement) || document.querySelector('dialog[open]'); if (isRead || waits) timer = setTimeout(again, 60000); else lookStats(true); }
  return {
    showStats() {
      top(h('span', { class: 'soft hidephone title' }, 'Counted on this computer, and never sent anywhere'));
      if (told) paintStats(); else $('body').replaceChildren(h('div', { class: 'page', id: 'stats' }, h('div', { class: 'in' }, h('h1', {}, 'Statistics'), h('p', { class: 'soft' }, 'Adding up …')))); lookStats();
    },
    leaveStats: unhint,
  };
})();
