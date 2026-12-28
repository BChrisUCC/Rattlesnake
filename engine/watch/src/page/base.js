// ---- helpers. Text always goes in as text, never as HTML.
const $ = id => document.getElementById(id);
// Control characters, and those that turn the direction of a text around, are shown as signs. Else code could look different from what it is.
const HIDDEN = /[\0-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/g;
const clean = text => text.replace(HIDDEN, own => own < ' ' ? String.fromCharCode(0x2400 + own.charCodeAt(0)) : own === '\x7f' ? '\u2421' : own < '\xa0' ? '\ufffd' : '\u27e8U+' + own.charCodeAt(0).toString(16).toUpperCase() + '\u27e9');
const bare = text => text.replace(/\r\n/g, '\n').replace(HIDDEN, '');
const h = (kind, more = {}, ...kids) => {
  const own = document.createElement(kind);
  for (const [name, value] of Object.entries(more)) {
    if (value == null || value === false) continue;
    if (name.startsWith('on')) own.addEventListener(name.slice(2), value); else if (name === 'style') own.style.cssText = value; else if (name === 'value') own.value = value; else own.setAttribute(name, value === true ? '' : value);
  }
  own.append(...kids.flat(9).filter(kid => kid != null && kid !== false).map(kid => kid instanceof Node ? kid : clean(String(kid))));
  return own;
};
const btn = (text, act, kind = 'btn', more = {}) => h('button', { type: 'button', class: kind || null, onclick: act, ...more }, text);
const n = (value, digits = 0) => Number(value).toLocaleString('en', { minimumFractionDigits: digits, maximumFractionDigits: digits });
const pause = ms => new Promise(done => setTimeout(done, ms));
const ICON = { chat: 'M4 5h16v11H9l-5 4z', status: 'M3 13h4l3-8 4 14 3-6h4', stats: 'M5 20v-7M12 20V4M19 20v-11', settings: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 4.5v5M9 14.5v5', connect: 'M9 3v5M15 3v5M6 8h12v3a6 6 0 0 1-12 0zM12 17v4', find: 'M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM15.5 15.5L20 20' };
const draw = (kind, more = {}) => { const own = document.createElementNS('http://www.w3.org/2000/svg', kind); for (const [name, value] of Object.entries(more)) own.setAttribute(name, value); return own; };
const icon = name => { const own = draw('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' }); own.append(draw('path', { d: ICON[name] })); return own; };
const say = text => { $('live').textContent = text; };

let toastTimer;
/** A line that goes by itself. `undo` gives it a button. */
function toast(text, undo, word = 'Undo') {
  $('toast').replaceChildren(clean(text), ...(undo ? [btn(word, () => { $('toast').hidden = true; undo(); }, '')] : []));
  $('toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { $('toast').hidden = true; }, undo ? 8000 : 3500);
}
const copy = async (text, what = 'Copied') => { try { await navigator.clipboard.writeText(text); toast(what); } catch { toast('The browser refused to copy'); } };

/** A window with a form. Gives what `value` says once it is sent, and null if it is closed. */
function sheet(title, inside, word, value, kind = 'btn go') {
  return new Promise(done => {
    let result = null;
    const box = h('dialog', { 'aria-label': title }, h('form', { onsubmit: async event => { event.preventDefault(); const own = await value(); if (own != null) { result = own; box.close(); } } }, h('h2', {}, title), inside,
      h('div', { class: 'ends-row' }, btn('Cancel', () => box.close()), h('button', { class: kind }, word))));
    box.addEventListener('close', () => { box.remove(); done(result); });
    document.body.append(box); box.showModal(); box.querySelector('input')?.select?.();
  });
}
const sure = (title, text, word) => sheet(title, h('p', {}, text), word, () => true, 'btn bad');
const askText = (title, old) => { const field = h('input', { class: 'field', 'aria-label': title, value: old, maxlength: 200, autocomplete: 'off' }); return sheet(title, field, 'Save', () => field.value.trim() || null); };

/** A small window over the page, which any click elsewhere closes. */
function pop(kind, ...inside) { shut(); const own = h('div', { class: 'pop ' + kind, onclick: event => event.stopPropagation() }, inside); $('body').append(own); return own; }
const shut = () => document.querySelector('.pop')?.remove();

// ---- the state of the page
const S = { view: 'chat', chat: null, open: false, opts: false, find: '', app: 'unsloth', paused: false,
  // What the server says: its models, the one that is loaded and what is known of it. `several` if it can load others.
  models: [], several: false, loaded: null, loading: null, want: null, props: null, propsOf: null, hasKey: false, locked: false, gone: false,
  // Whether answers can be kept there, so that they outlive a reload, and whether it tells the times of such an answer itself.
  keeps: true, times: false };

// ---- the server
// The key is only here, so that nothing else in the browser gets it. A reload asks for it again.
let key = '';

/** A refusal of the server, or none at all (`status` 0). */
class Fault extends Error { constructor(status, message, code = null) { super(message); this.status = status; this.code = code; } }

async function fault(answer) {
  let own = null; try { own = (await answer.json()).error; } catch { /* It isn't JSON. */ }
  const told = typeof own === 'string' ? own : own?.message;
  return new Fault(answer.status, typeof told === 'string' && told ? told : 'The server answered with status ' + answer.status, own?.code ?? null);
}

const reach = (path, { method = 'GET', body, signal, heads } = {}) => fetch(path, { method, signal, body: body === undefined ? undefined : JSON.stringify(body), cache: 'no-store', credentials: 'omit', redirect: 'error',
  headers: { ...(key ? { Authorization: 'Bearer ' + key } : {}), ...(body === undefined ? {} : { 'Content-Type': 'application/json' }), ...heads } });

let keyAsked = null;
/** Asks for the key. All that wait for it share one window. */
function askKey() {
  return keyAsked ??= (async () => {
    const field = h('input', { type: 'password', class: 'field', id: 'key', 'aria-label': 'API key', autocomplete: 'off', spellcheck: 'false' }), wrong = h('p', { class: 'soft small', role: 'status' }, 'It is one of the keys that the server was started with. It stays in the memory of this page only, and is gone once you close or reload it.');
    const given = await sheet('This server needs its API key', [field, wrong], 'Use this key', async () => {
      const before = key; key = field.value.trim(); field.value = '';
      try { if (/^[\x21-\x7e]+$/.test(key) && (await reach('/v1/models')).status !== 401) return true; wrong.textContent = 'That is not the key.'; } catch { wrong.textContent = 'The server does not answer.'; }
      wrong.style.color = 'var(--bad)'; key = before; field.focus(); return null;
    });
    keyAsked = null; if (given) { S.locked = false; banner(); look(); }
    return !!given;
  })();
}

/** Asks the server. Throws a `Fault` if it refuses, and asks for the key where one is missing, unless `quiet`. */
async function ask(path, more = {}) {
  for (;;) {
    let answer;
    try { answer = await reach(path, more); } catch (error) { if (more.signal?.aborted) throw error; throw new Fault(0, 'The server does not answer'); }
    if (answer.status === 401) {
      S.hasKey = true; S.locked = true; banner();
      if (!more.quiet && await askKey()) continue;
      throw new Fault(401, 'This server needs its API key');
    }
    if (!answer.ok) throw await fault(answer);
    return answer;
  }
}
const get = async (path, more) => (await ask(path, more)).json();

/** The data of the events of a stream. */
async function* events(answer) {
  const reader = answer.body.getReader(), words = new TextDecoder(); let rest = '', from = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read(); if (done) return;
      rest += words.decode(value, { stream: true });
      for (let at; (at = rest.indexOf('\n\n', from)) >= 0;) {
        const own = rest.slice(0, at).split('\n').filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n');
        rest = rest.slice(at + 2); from = 0; if (own) yield own;
      }
      from = Math.max(0, rest.length - 1);
    }
  } finally { reader.cancel().catch(() => {}); }
}

/** The line under the top: the server is gone, or wants its key. */
function banner() {
  const own = $('note'), text = S.gone ? 'The server does not answer. This page looks again by itself.' : S.locked ? 'This server needs its API key.' : '';
  own.hidden = !text; own.replaceChildren(text, ...(!S.gone && S.locked ? [btn('Enter the key', askKey)] : []));
}

// ---- the models
const mine = () => S.models.find(own => own.id === (S.want ?? S.loaded)) ?? null;
/** Whether the model that would answer is loaded, so that what is known of the loaded one is true of it. */
const isReady = () => !!S.loaded && (!S.several || S.want == null || (mine()?.root ?? S.want) === S.loaded);
const model = () => S.several ? S.want ?? S.loaded : S.loaded;
const context = () => (isReady() && S.props?.default_generation_settings?.n_ctx) || mine()?.max_model_len || mine()?.meta?.n_ctx || null;
const defaults = () => (isReady() && S.props?.default_generation_settings?.params) || {};
// The levels of thinking that each kind of model tells apart. The others would silently mean one of these.
const LEVELS = { qwen4exp: ['low', 'high', 'max'], nemochonk: ['low', 'high', 'max'], 'muse-glimmer': ['low', 'medium', 'high', 'max'] };
/** None if it isn't known yet. */
const levels = () => isReady() && S.props ? [...(S.props.thinking_can_be_off ? ['off'] : []), ...(LEVELS[S.props.architecture] ?? [])] : null;

/** Asks for the models, and what the loaded one can do. */
async function lookModels() {
  const list = (await get('/v1/models', { quiet: true })).data ?? [], before = JSON.stringify([S.models, S.loaded, S.loading, S.props]);
  S.several = list.some(own => own.status);
  S.models = S.several ? list : list.slice(0, 1);
  const is = value => list.find(own => own.status?.value === value && own.id === own.root)?.id ?? null;
  S.loaded = S.several ? is('loaded') : list[0]?.id ?? null; S.loading = S.several ? is('loading') : null;
  if (S.want && !list.some(own => own.id === S.want)) S.want = null;
  if (S.loaded !== S.propsOf) { S.props = null; S.propsOf = null; }
  if (S.loaded && !S.props) { try { S.props = await get('/props', { quiet: true }); S.propsOf = S.loaded; } catch { /* The model may just have gone. */ } }
  return before !== JSON.stringify([S.models, S.loaded, S.loading, S.props]);
}
