// ---- the settings. What there is, with names and descriptions, comes from the server, and so does what counts and why.
const CODE = /^[0-9a-f]{32}$/;
const SET = { data: null, edits: {}, group: 'Common', q: '', changed: false, folds: {}, review: false, open: false, of: 0,
  // What the server said to the last changes, whether it is being asked, and the restart that is waited for.
  problem: '', plan: null, busy: false, wait: null, fault: null };
/** The code that lets this tab change settings. It comes in the link that `serve` prints, and stays with this tab. */
let pass = '';
const keepCode = own => { pass = own; try { if (own) sessionStorage.setItem('settings-code', own); else sessionStorage.removeItem('settings-code'); } catch { /* Then a reload asks for it again. */ } };
/** Takes the code out of the address at once, so that it is in no list of visited pages. */
function takeCode() {
  const own = /^#settings=([^/]*)/.exec(location.hash)?.[1]; if (own == null) return false;
  history.replaceState(null, '', '#settings'); if (CODE.test(own)) keepCode(own);
  return true;
}
if (!takeCode()) try { const own = sessionStorage.getItem('settings-code') ?? ''; if (CODE.test(own)) pass = own; } catch { /* It isn't there. */ }
addEventListener('hashchange', () => { if (takeCode()) { SET.data = null; SET.fault = null; go('settings'); } });

const asked = (path, body, more) => ask(path, { ...(body === undefined ? {} : { method: 'POST', body }), heads: { 'X-Settings-Code': pass }, ...more }).then(own => own.json());
const allRows = () => SET.data ? SET.data.table.groups.flatMap(group => group.settings.map(own => ({ ...own, group: group.name }))) : [];
const rowOf = key => allRows().find(own => own.key === key);
const valuesNow = () => SET.data.models.length ? SET.data.models[SET.of].values : SET.data.values;
const has = key => Object.hasOwn(SET.edits, key);
/** What will count: a change that isn't saved yet, or else what the server says. A change to `null` is the way back to automatic. */
const nowOf = key => has(key) ? SET.edits[key] ?? valuesNow()[key].automatic : valuesNow()[key].value;
const isKey = key => key === 'api-key-file';
const editsNow = () => Object.keys(SET.edits);
const choicesOf = own => [...own.choices, ...(own.cards ? SET.data.cards : [])];
const isPlain = value => value !== '' && Number.isFinite(Number(value));

/** A value as people read it. */
function told(own, value) {
  if (isKey(own.key)) return value ? 'a key is needed' : 'no key';
  if (value === '' || value == null) return own.kind === 'path' || own.kind === 'text' ? 'none' : 'off';
  if (own.kind === 'switch') return /^(yes|true)$/.test(value) ? 'on' : 'off';
  if (own.kind === 'choice') return choicesOf(own).find(one => one[0] === value)?.[1] ?? value;
  if (value.startsWith('most:')) return `${n(value.slice(5))}, or what fits`;
  return (own.kind === 'whole' || own.kind === 'number') && isPlain(value) && own.key !== 'port' ? Number(value).toLocaleString('en', { maximumFractionDigits: 4 }) : value;
}
/** Why a value can't be, as far as the page knows. The server checks everything again. */
function wrongIn(own) {
  if (!has(own.key) || SET.edits[own.key] == null || (own.kind !== 'whole' && own.kind !== 'number')) return null;
  const value = SET.edits[own.key], number = Number(value);
  if (!isPlain(value)) return 'This has to be a number';
  if (own.kind === 'whole' && !/^-?\d+$/.test(value)) return 'This has to be a whole number';
  if (number < own.low || (own.high != null && number > own.high)) return own.high == null ? `At least ${n(own.low)}` : `From ${n(own.low, own.low % 1 ? 2 : 0)} to ${n(own.high, own.high % 1 ? 2 : 0)}`;
  return own.step && number % own.step ? `This has to be a multiple of ${own.step}` : null;
}
function change(key, value) {
  const own = valuesNow()[key];
  if (value === null || value === '' || (value === own.automatic && value !== own.value)) { if (own.source === 'file') SET.edits[key] = null; else delete SET.edits[key]; }
  else if (value === own.value) delete SET.edits[key]; else SET.edits[key] = value;
  SET.problem = ''; SET.plan = null; refresh(key);
}
/** Draws one row again. A field that is being typed in stays as it is. */
function refresh(key) {
  const old = $('row-' + key);
  if (old) {
    const active = document.activeElement?.id, fresh = drawRow(rowOf(key));
    if (active === 'set-' + key && document.activeElement.matches('input:not([type=checkbox])')) { const bad = !!wrongIn(rowOf(key)); old.className = fresh.className; old.querySelector('.meta').replaceWith(fresh.querySelector('.meta')); document.activeElement.classList.toggle('bad', bad); document.activeElement.setAttribute('aria-invalid', String(bad)); }
    else { old.replaceWith(fresh); if (active) $(active)?.focus(); }
  }
  document.querySelector('.pre')?.replaceChildren(...presets()); $('groups')?.replaceChildren(...drawGroups()); drawSave();
}
/** Why a setting can't be changed here: it only goes in the command, or a flag or a variable holds it. */
const lockOf = own => own.locked ?? valuesNow()[own.key].locked;
const isOwn = own => has(own.key) || valuesNow()[own.key].source === 'file';

function controlOf(own) {
  const { key, kind } = own, value = nowOf(key), id = 'set-' + key, isAutomatic = value === valuesNow()[key].automatic && !(kind === 'whole' || kind === 'number' ? isPlain(value) : value);
  const more = { id, disabled: !!lockOf(own) || !SET.data.can_save || SET.busy, 'aria-describedby': `${id}-note ${id}-meta` };
  if (isKey(key)) return h('div', { class: 'keys' }, h('span', { class: 'small' }, has('api-key') ? (SET.edits['api-key'] === null ? 'No key' : 'A new key') : SET.data.has_key ? 'A key is set' : 'No key'), btn(SET.data.has_key ? 'Replace' : 'Set a key', askNewKey, 'btn', more), SET.data.has_key && !more.disabled && !has('api-key') && btn('Remove', () => { SET.edits['api-key'] = null; refresh(key); }, 'btn'));
  if (kind === 'switch') { const box = h('input', { ...more, type: 'checkbox', role: 'switch', class: 'sw', onchange: event => change(key, event.target.checked ? 'yes' : 'no') }); box.checked = /^(yes|true)$/.test(value); return box; }
  if (kind === 'choice') {
    const all = choicesOf(own), list = h('select', { ...more, onchange: event => change(key, event.target.value) }, [...all, ...(all.some(one => one[0] === value) ? [] : [[value, value || 'Automatic']])].map(([one, name]) => h('option', { value: one }, name)));
    list.value = value; return list;
  }
  const text = isAutomatic || value.startsWith('most:') ? '' : value, bad = !!wrongIn(own);
  return h('input', { ...more, type: 'text', inputmode: kind === 'number' ? 'decimal' : kind === 'whole' && own.low >= 0 ? 'numeric' : null, class: bad && 'bad', 'aria-invalid': String(bad), maxlength: 4000, value: text, placeholder: value.startsWith('most:') ? told(own, value) : kind === 'path' ? `Path of a ${own.unit ?? 'file'}` : value || 'None', spellcheck: 'false', autocomplete: 'off', oninput: event => change(key, event.target.value.trim() || null) });
}
function drawRow(own) {
  const { key } = own, had = valuesNow()[key], lock = lockOf(own), bad = wrongIn(own), isNew = has(key) || (isKey(key) && has('api-key')), id = 'set-' + key;
  const source = own.locked ? ['only in the start command', 'tag lock'] : had.locked ? [had.source === 'environment' ? 'set by a variable' : 'set in the start command', 'tag lock'] : isNew ? ['not saved yet', 'tag now'] : had.source === 'file' ? ['saved' + (had.for === 'all' ? ' for all models' : ''), 'tag'] : had.source === 'flag' ? ['set in the start command', 'tag'] : had.source === 'other' ? [`from "${rowOf(had.by)?.name ?? had.by}"`, 'tag'] : ['automatic', 'tag'];
  const reset = () => { if (isKey(key)) delete SET.edits['api-key']; else if (has(key)) delete SET.edits[key]; else SET.edits[key] = null; SET.problem = ''; SET.plan = null; const field = $(id); if (field) field.blur(); refresh(key); $(id)?.focus(); };
  return h('div', { class: 'row' + (isNew || had.source === 'file' ? ' changed' : ''), id: 'row-' + key }, h('div', {}, h('label', { for: id }, h('b', {}, (SET.q || SET.changed) && own.part ? own.part + ': ' + own.name : own.name)), h('div', { class: 'soft note', id: id + '-note' }, own.note, lock && h('div', { class: 'small' }, lock)),
    h('div', { class: 'meta', id: id + '-meta' }, bad && h('b', { class: 'no' }, bad), h('span', { class: source[1] }, source[0]), !isKey(key) && !lock && nowOf(key) !== had.automatic && had.automatic !== '' && h('span', {}, 'automatic: ' + told(own, had.automatic)),
      SET.data.can_save && !lock && (isNew || (had.source === 'file' && !isKey(key))) && btn(isNew ? 'Undo' : 'Back to automatic', reset, 'btn plain tiny', { 'aria-label': (isNew ? 'Undo ' : 'Back to automatic: ') + own.name }), h('code', { class: 'hidephone' }, '--' + key))),
    h('div', { class: 'ctl' }, controlOf(own), own.unit && (own.kind === 'whole' || own.kind === 'number') && h('span', { class: 'soft small' }, own.unit)));
}

/** A new key goes to the server, which keeps it in a file. It never comes back. */
async function askNewKey() {
  const field = h('input', { type: 'text', class: 'field', id: 'newkey', 'aria-label': 'New API key', autocomplete: 'off', spellcheck: 'false', maxlength: 512 }), wrong = h('p', { class: 'soft small', role: 'status' }, 'Copy it now: once it is saved, no page shows it again. All apps need it from then on.');
  const make = () => { field.value = 'rs-' + [...crypto.getRandomValues(new Uint8Array(24))].map(own => own.toString(16).padStart(2, '0')).join(''); };
  const given = await sheet('A new key for apps', [field, h('div', { class: 'line' }, btn('Make one up', make), btn('Copy', () => copy(field.value))), wrong], 'Use this key', () => { if (/^[\x21-\x7e]{8,512}$/.test(field.value)) return field.value; wrong.textContent = 'A key has 8 to 512 letters, digits and signs, without a space.'; wrong.classList.add('no'); field.focus(); return null; });
  if (given) { SET.edits['api-key'] = given; SET.problem = ''; refresh('api-key-file'); }
}

const presets = () => rowOf('use').choices.map(([value, name, note]) => h('button', { type: 'button', class: nowOf('use') === value && 'on', 'aria-pressed': String(nowOf('use') === value), disabled: !!lockOf(rowOf('use')) || !SET.data.can_save || SET.busy, onclick: () => change('use', value) }, h('b', {}, name), h('div', { class: 'soft small' }, note)));
/** The parts of a named choice that were set on their own, and so don't follow it. */
const apart = () => ['ctx-size', 'draft', 'cache-gib'].filter(key => nowOf(key) !== valuesNow()[key].automatic || (has(key) && SET.edits[key] !== null)).map(key => rowOf(key).name);
const countOf = list => list.filter(isOwn).length + (has('api-key') && list.some(own => isKey(own.key)) ? 1 : 0);
const commonRows = () => SET.data.table.common.filter(key => key !== 'use').map(rowOf);
function drawGroups() {
  const pick = name => { SET.group = name; SET.q = ''; SET.changed = false; SET.open = false; showSettings(); $('rows').scrollTop = 0; };
  return [...['Common', ...SET.data.table.groups.map(own => own.name)].map(name => { const marks = countOf(name === 'Common' ? commonRows() : allRows().filter(own => own.group === name)), isOn = SET.group === name && !SET.q && !SET.changed; return h('button', { type: 'button', class: 'g' + (isOn ? ' on' : ''), 'aria-current': isOn ? 'true' : null, onclick: () => pick(name) }, name, marks > 0 && h('span', { title: marks + ' set by you' }, marks)); }),
    SET.data.text != null && h('div', { class: 'rule' }), SET.data.text != null && btn('Show as a file', showFile, 'g')].filter(Boolean);
}
/** The settings file, with the changes that aren't saved yet. Keys are in files of their own, so none is in it. */
async function showFile() {
  let { text } = SET.data, note = SET.data.file;
  const { 'api-key': _, ...changes } = SET.edits;
  if (Object.keys(changes).length) { try { ({ text } = await asked('/settings', { changes, dry: true })); note += ', with your changes'; } catch (error) { return toast(plainly(error)); } }
  sheet('The settings file', [h('p', { class: 'soft small' }, note), h('pre', { class: 'filed', tabindex: 0 }, text || 'It is empty: everything is automatic.')], 'Copy', () => { copy(text); return true; });
}
const inParts = list => { let last = ''; return list.flatMap(own => { const head = own.part !== last && own.part; last = own.part; return [head && h('h2', { class: 'part' }, head), drawRow(own)].filter(Boolean); }); };
function drawRows() {
  const all = allRows(), words = SET.q.toLowerCase().split(/\s+/).filter(Boolean), found = all.filter(own => (!SET.changed || isOwn(own) || (isKey(own.key) && has('api-key'))) && words.every(word => `${own.name} ${own.note} --${own.key} ${own.group} ${own.part ?? ''}`.toLowerCase().includes(word)));
  if (words.length || SET.changed) return [h('p', { class: 'soft', role: 'status' }, found.length ? `${found.length} of ${all.length} settings` : words.length ? 'No setting is like that. Try another word, or the name of its option.' : 'Nothing was changed. Everything is automatic.'), ...found.map(drawRow)];
  if (SET.group === 'Common') { const own = apart(); return [h('h1', {}, 'Common settings'), h('p', { class: 'soft' }, 'These are already set up for this computer. Change them only if you want to.'), h('div', { class: 'pre', role: 'group', 'aria-label': rowOf('use').name }, presets()), own.length > 0 && h('p', { class: 'soft small' }, `Set on their own, so this choice doesn't change them: ${own.join(', ')}`), ...commonRows().map(drawRow)].filter(Boolean); }
  const { name, note } = SET.data.table.groups.find(own => own.name === SET.group), list = all.filter(own => own.group === name), first = list.filter(own => own.common), rest = list.filter(own => !own.common), open = SET.folds[name], marks = countOf(rest);
  return [h('h1', {}, name), h('p', { class: 'soft' }, note), ...first.map(drawRow), rest.length > 0 && btn(`${open ? 'Hide' : 'Show'} ${rest.length} more${marks ? `, ${marks} set by you` : ''}`, () => { SET.folds[name] = !open; showSettings(true); }, 'btn more', { id: 'more', 'aria-expanded': String(!!open) }), ...(open ? inParts(rest) : [])].filter(Boolean);
}

/** What is said above the settings: that they can't be saved, that new ones wait, or that they didn't work. */
function drawNotes() {
  const { data, wait } = SET, seconds = wait && Math.round((Date.now() - wait.since) / 1000);
  if (wait) return [h('div', { class: 'box wait', role: 'status' }, h('b', {}, wait.isLate ? 'The server has not come back yet' : wait.isDown ? `Loading ${data.model} with the new settings` : 'Running answers are finished first'), h('div', { class: 'bar walk' }, h('i')), h('div', { class: 'soft small num' }, `${seconds} s. If the new settings don't work, those from before come back by themselves.`),
    wait.isLate && h('p', { class: 'small' }, 'The terminal in which it was started says what happened.'), wait.address && h('p', { class: 'small' }, 'The server has a new address. Open it there: ', h('a', { href: `${wait.address}/#settings=${pass}` }, wait.address)))];
  return [!data.can_save && h('p', { class: 'why' }, data.reason),
    data.failed && h('div', { class: 'why wrong' }, h('b', {}, 'The new settings did not work, so those from before are used again.'), h('div', {}, data.failed.message), h('div', { class: 'small' }, `What did not work is still in ${data.failed.file}`)),
    data.can_save && data.waiting && h('div', { class: 'why line' }, h('span', {}, 'Saved settings wait for the next start of the server.'), btn('Restart now', () => restart({}), 'btn', { disabled: SET.busy })),
    data.models.length > 1 && h('label', { class: 'line' }, 'Settings of ', (() => { const list = h('select', { class: 'field', id: 'setof', onchange: event => { SET.of = Number(event.target.value); showSettings(true); } }, data.models.map((own, at) => h('option', { value: at }, own.name))); list.value = SET.of; return list; })())].filter(Boolean);
}
/** One bar for all changes that aren't saved yet. */
function drawSave() {
  const old = document.querySelector('#save'), had = old?.contains(document.activeElement) ? document.activeElement.textContent : null; old?.remove(); $('rows')?.style.removeProperty('--bar');
  const list = editsNow(); if (!list.length || S.view !== 'settings' || SET.wait || !SET.data) return;
  const bad = list.some(key => key !== 'api-key' && wrongIn(rowOf(key))), stops = bad || SET.busy, line = (name, before, after) => h('div', { class: 'was' }, h('span', {}, name), h('span', { class: 'num' }, before, ' → ', h('b', {}, after)));
  $('body').append(h('div', { id: 'save', role: 'region', 'aria-label': 'Changes that are not saved' }, SET.review && h('div', { class: 'list' }, list.map(key => key === 'api-key' ? line('Key for apps', SET.data.has_key ? 'a key is needed' : 'no key', SET.edits[key] === null ? 'no key' : 'a new key') : line(rowOf(key).name, told(rowOf(key), valuesNow()[key].value), told(rowOf(key), nowOf(key)) + (SET.edits[key] === null ? ' (automatic)' : ''))), SET.plan && h('pre', {}, SET.plan)),
    SET.problem && h('p', { class: 'problem', role: 'alert' }, SET.problem),
    h('div', { class: 'l' }, h('span', { role: 'status' }, SET.busy ? 'The server is checking them ...' : h('b', {}, `${list.length} change${list.length > 1 ? 's' : ''}`), !SET.busy && (bad ? ', one isn\'t possible' : list.length > 1 ? ', which count after a restart' : ', which counts after a restart')), btn(SET.review ? 'Hide' : 'Review', review, 'btn', { 'aria-expanded': String(SET.review) }), btn('Discard', () => { SET.edits = {}; SET.problem = ''; SET.plan = null; SET.review = false; showSettings(true); }, 'btn', { disabled: SET.busy }), btn('Only save', () => save(false), 'btn', { disabled: stops, title: 'It counts from the next start on' }), btn('Save and restart', () => save(true), 'btn go', { disabled: stops }))));
  // What is focused under the bar moves above it.
  $('rows').style.setProperty('--bar', $('save').offsetHeight + 'px');
  if (had) [...$('save').querySelectorAll('button')].find(own => own.textContent === had || (/^(Hide|Review)$/.test(had) && /^(Hide|Review)$/.test(own.textContent)))?.focus();
}
/** Shows all changes, and asks the server whether a start with them would work and what goes where. */
async function review() {
  SET.review = !SET.review; if (!SET.review || editsNow().some(key => key !== 'api-key' && wrongIn(rowOf(key)))) return drawSave();
  const changes = { ...SET.edits }; SET.plan = 'Checking whether it fits ...'; drawSave(); let plan = null, problem = '';
  try { const own = await asked('/settings', { changes, dry: true }); plan = [...own.notes, own.plan.trim()].filter(Boolean).join('\n'); } catch (error) { problem = plainly(error); }
  if (JSON.stringify(changes) === JSON.stringify(SET.edits)) { SET.plan = plan; SET.problem = problem; drawSave(); }
}
async function save(starts) {
  const changes = { ...SET.edits }; SET.busy = true; SET.problem = ''; showSettings(true);
  try {
    const own = await asked('/settings', { changes }); SET.busy = false; SET.review = false; SET.plan = null; SET.edits = {};
    if (starts) return restart(changes);
    toast(own.notes[0] ?? 'Saved. It counts from the next start on'); await lookSettings();
  } catch (error) { SET.busy = false; if (error.code === 'settings_code') return locked(error); SET.problem = plainly(error); showSettings(true); }
}
/** Lets the server start again, and waits until it is back. `changes` come back as unsaved ones if they didn't work. */
async function restart(changes) {
  let own; try { own = await asked('/restart', {}); } catch (error) { toast(plainly(error)); return lookSettings(); }
  const wait = SET.wait = { since: Date.now(), isDown: false, isLate: false, address: /^http:\/\/[a-z0-9.:[\]]+$/.test(own.address) && own.address !== location.origin && !isSame(own.address) ? own.address : null }; showSettings(true);
  const fresh = typeof changes['api-key'] === 'string' ? changes['api-key'] : null;
  for (;;) {
    await pause(500); const late = new AbortController(), timer = setTimeout(() => late.abort(), 4000); let answer = null;
    try { answer = await reach('/settings', { heads: { 'X-Settings-Code': pass }, signal: late.signal }); if (answer.status === 401 && fresh && key !== fresh) { key = fresh; S.hasKey = true; clearTimeout(timer); continue; } } catch { /* It is on its way. */ }
    const data = answer?.ok ? await answer.json().catch(() => null) : null; clearTimeout(timer);
    if (data && data.started !== own.started) {
      SET.wait = null; SET.data = data; if (data.failed) { SET.edits = changes; toast('The new settings did not work'); } else toast('The server runs with the new settings');
      if (changes['api-key'] === null && !data.failed) { key = ''; S.hasKey = false; }
      S.locked = false; S.propsOf = null; look(); if (S.view === 'settings') showSettings(true); return;
    }
    // Another code or another key: it was started anew by hand.
    if (answer && (answer.status === 403 || answer.status === 401)) { SET.wait = null; if (answer.status === 403) return locked(await fault(answer)); return lookSettings(); }
    wait.isDown ||= !answer; wait.isLate = Date.now() - wait.since > 300000; if (S.view === 'settings') $('notes')?.replaceChildren(...drawNotes());
  }
}
/** `localhost` and 127.0.0.1 are the same place, and the page stays where it was opened. */
const isSame = address => new URL(address).port === location.port && ['127.0.0.1', 'localhost'].includes(location.hostname) && ['127.0.0.1', 'localhost'].includes(new URL(address).hostname);

/** Without the code, or with an old one: how to get in. */
function locked(error) { if (error?.code === 'settings_code') keepCode(''); SET.data = null; SET.wait = null; SET.busy = false; SET.fault = error; if (S.view === 'settings') showSettings(); }
let isAsking = false;
async function lookSettings() {
  if (isAsking || SET.wait) return; isAsking = true;
  try { SET.data = await asked('/settings'); SET.fault = null; if (SET.of >= SET.data.models.length) SET.of = 0; } catch (error) { isAsking = false; return locked(error); }
  isAsking = false; if (S.view === 'settings') showSettings(true);
}
function drawLocked() {
  const field = h('input', { type: 'password', class: 'field', id: 'setcode', 'aria-label': 'The link or the code', placeholder: 'Paste the link or the code here', autocomplete: 'off', spellcheck: 'false' }), { fault: own } = SET;
  const isOther = own && own.code !== 'settings_code';
  return h('div', { class: 'page' }, h('div', { class: 'in' }, h('section', { class: 'box lockbox' }, h('h1', {}, 'Settings'), isOther ? [h('p', {}, plainly(own)), h('div', {}, btn('Try again', () => { SET.fault = null; showSettings(); }))] : [
    h('p', {}, 'Any program on this computer can open this page, so changing settings needs a proof that it is you.'),
    h('ol', {}, h('li', {}, 'Go to the terminal in which the server runs.'), h('li', {}, 'Open the link behind "Its settings". It lets this tab in, until the server is started anew.')),
    h('form', { class: 'line', onsubmit: event => { event.preventDefault(); const found = /(?:^|#settings=)([0-9a-f]{32})$/.exec(field.value.trim())?.[1]; if (!found) { toast('That is neither the link nor the code'); return field.focus(); } keepCode(found); SET.fault = null; showSettings(); } }, field, h('button', { class: 'btn go' }, 'Let me in')),
    h('p', { class: 'soft small' }, `No terminal? The link is also in the file settings-link-${location.port || 80} in ~/.local/state/rattlenode, which only you can read.`)])));
}
function showSettings(keep) {
  if (!SET.data) {
    top(h('span', { class: 'title soft' }, ''));
    if (!pass || SET.fault) return $('body').replaceChildren(drawLocked());
    $('body').replaceChildren(h('div', { class: 'page' }, h('div', { class: 'in' }, h('p', { class: 'soft' }, 'Asking the server for its settings ...')))); return lookSettings();
  }
  if (keep !== true && !SET.wait && !SET.busy) lookLater();
  const place = $('rows')?.scrollTop, active = document.activeElement?.id, count = allRows().length;
  top(btn('Groups', event => { event.stopPropagation(); SET.open = !SET.open; $('set').classList.toggle('open', SET.open); }, 'btn phone', { 'aria-expanded': String(SET.open) }),
    h('input', { type: 'search', id: 'setq', class: 'field find', placeholder: `Search ${count} settings`, 'aria-label': 'Search settings', value: SET.q, autocomplete: 'off', oninput: event => { SET.q = event.target.value; $('list-of').replaceChildren(...drawRows()); $('groups').replaceChildren(...drawGroups()); } }),
    btn('Changed', () => { SET.changed = !SET.changed; showSettings(true); }, 'btn', { id: 'setchanged', 'aria-pressed': String(SET.changed) }));
  $('body').replaceChildren(h('div', { id: 'set', class: SET.open && 'open' }, h('nav', { id: 'groups', 'aria-label': 'Groups of settings' }, drawGroups()), h('div', { id: 'rows', onclick: () => { if (SET.open) { SET.open = false; $('set').classList.remove('open'); } } }, h('div', { id: 'notes' }, drawNotes()), h('div', { id: 'list-of' }, drawRows()))));
  if (keep === true && place) $('rows').scrollTop = place; if (active) $(active)?.focus({ preventScroll: true }); drawSave();
}
/** What the server says may have changed since this page was looked at last, for example through `config set`. */
async function lookLater() {
  try { const data = await asked('/settings', undefined, { quiet: true }); if (SET.wait || SET.busy || JSON.stringify(data) === JSON.stringify(SET.data)) return; SET.data = data; if (S.view === 'settings') showSettings(true); } catch (error) { if (error.code === 'settings_code') locked(error); }
}
/** For the search over everything. */
const findSettings = () => allRows().map(own => [own.part ? own.part + ': ' + own.name : own.name, 'Setting, --' + own.key, () => { SET.q = own.key; SET.changed = false; go('settings'); }]);
