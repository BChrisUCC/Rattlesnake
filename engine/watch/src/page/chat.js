// ---- what is sent. Only what the user changed for this chat goes along, so that the server's own values hold for all else.
const ENDING = name => /\.([\w+-]{1,12})$/.exec(name)?.[1] ?? '';
/** The text of a message with its files before it, each between marks that it doesn't have itself. */
function whole(own) {
  const files = (own.files ?? []).filter(file => file.text != null).map(file => {
    const mark = '`'.repeat(Math.max(3, ...(file.text.match(/`+/g) ?? []).map(run => run.length + 1).slice(0, 10000)));
    return `${file.name}:\n${mark}${ENDING(file.name)}\n${file.text}${file.text.endsWith('\n') ? '' : '\n'}${mark}\n\n`;
  });
  return files.join('') + own.text;
}
const asAddress = blob => new Promise((done, failed) => { const own = new FileReader(); own.onload = () => done(own.result); own.onerror = () => failed(own.error); own.readAsDataURL(blob); });

/** The conversation in the Responses form, or in the chat form. Answers without a text are left out. */
async function conversation(chat, msgs, isChat) {
  const out = [];
  if (isChat && chat.set.system) out.push({ role: 'system', content: chat.set.system });
  for (const own of msgs) {
    if (own.me) {
      const parts = [], text = whole(own);
      for (const file of own.files ?? []) if (file.blob) { const url = await asAddress(file.blob); parts.push(isChat ? { type: 'image_url', image_url: { url } } : { type: 'input_image', image_url: url }); }
      if (text) parts.push({ type: isChat ? 'text' : 'input_text', text });
      out.push({ role: 'user', content: parts });
    } else if (own.text) {
      // The server knows whether this model reads its earlier thoughts again.
      if (isChat) out.push({ role: 'assistant', content: own.text, ...(own.thought ? { reasoning_content: own.thought } : {}) });
      else { if (own.thought) out.push({ type: 'reasoning', summary: [], content: [{ type: 'reasoning_text', text: own.thought }] }); out.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: own.text }] }); }
    }
  }
  return out;
}
const SAMPLING = ['temperature', 'top_p', 'top_k', 'min_p', 'repeat_penalty'];
const effort = chat => { const own = chat.set.effort, can = levels(); return own && (!can || can.includes(own)) ? (own === 'off' ? 'none' : own) : null; };
async function request(chat, msgs, isChat) {
  const { set } = chat, own = {}, level = effort(chat), name = model();
  if (name) own.model = name;
  for (const field of SAMPLING) if (set[field] != null) own[field] = set[field];
  if (isChat) return { ...own, messages: await conversation(chat, msgs, true), ...(level ? { reasoning_effort: level } : {}), ...(set.most ? { max_completion_tokens: set.most } : {}), stream: true, stream_options: { include_usage: true }, timings_per_token: true, return_progress: true };
  return { ...own, input: await conversation(chat, msgs, false), ...(set.system ? { instructions: set.system } : {}), ...(level ? { reasoning: { effort: level } } : {}), ...(set.most ? { max_output_tokens: set.most } : {}), stream: true, background: true };
}

// ---- answers that are being written. Each chat can have one. They go on while another chat or page is shown.
const RUNS = new Map();
const runOf = chat => RUNS.get(chat?.id);

/** Has the model answer the last message, or go on with the last answer. */
function answer(chat, old) {
  const own = old ?? { text: '', thought: '' };
  for (const name of ['stat', 'why', 'when', 'error']) delete own[name];
  if (!old) chat.msgs.push(own);
  chat.changed = Date.now(); chat.pending = { id: null, text: own.text.length, thought: own.thought.length };
  // An answer that is continued is read by the model, and a new one isn't there yet.
  const run = begin(chat, own); drawAll(); keep(chat);
  write(run, async () => {
    const msgs = old ? chat.msgs : chat.msgs.slice(0, -1);
    if (!chat.temp && S.keeps) {
      try { return await writeKept(run, await request(chat, msgs, false)); }
      // The server was started so that it keeps no answers. Then they come as they do for a temporary chat.
      catch (error) { if (!(error.status === 400 && error.message.includes('--keep-answers'))) throw error; S.keeps = false; chat.pending = null; }
    } else chat.pending = null;
    await writeOnce(run, await request(chat, msgs, true));
  });
}
function begin(chat, own) {
  const run = { chat, own, state: 'waiting', since: performance.now(), abort: new AbortController(), seen: -1, bases: [], waited: 0, saved: Date.now(), isOver: false };
  RUNS.set(chat.id, run); return run;
}
async function write(run, work) {
  try { await work(); if (!run.isOver) end(run, run.end ?? {}); }
  catch (error) { if (!run.isOver) end(run, { error: plainly(error), isLost: error instanceof Fault && !error.status && !!run.id && !run.once }); }
}

/** What the server says about itself before and after an answer. If only ours ended in between, its last answer is ours. */
const numbers = async () => { try { return await get('/numbers', { quiet: true }); } catch { return null; } };
const based = (own, isSure) => own?.requests && { answered: own.requests.answered, tried: own.drafts.tried, accepted: own.drafts.accepted, tokens: own.tokens, isSure: isSure || own.state === 'idle' && !own.requests.waiting };

/** An answer that the server keeps until it is stored here. It is written on if the page is reloaded or the connection breaks. */
async function writeKept(run, body) {
  const { chat, abort: { signal } } = run;
  if (!S.times) { const own = based(await numbers()); if (own) run.bases.push(own); }
  if (run.isOver) return;
  watch(run);
  const stream = await ask('/v1/responses', { method: 'POST', body, signal });
  run.id = stream.headers.get('X-Request-Id');
  if (run.isOver) { stream.body.cancel().catch(() => {}); return cancel(run); }
  if (chat.pending) { chat.pending.id = run.id; chat.pending.bases = run.bases; keep(chat); }
  await follow(run, stream);
}
/** Reads the events up to the last one, on a new connection if one breaks. */
async function follow(run, stream) {
  const { abort: { signal } } = run;
  for (let tries = 0; ;) {
    if (stream) {
      try { for await (const data of events(stream)) { tries = 0; if (run.isOver || take(run, JSON.parse(data))) return; } } catch (error) { if (signal.aborted) throw error; }
    }
    if (run.isOver) return;
    if (!run.id || ++tries > 10) throw new Fault(0, 'The connection to the server broke before the answer was complete');
    run.isBroken = true; paint(run); await pause(Math.min(8000, 250 * 2 ** tries)); if (run.isOver) return;
    try { stream = await ask(`/v1/responses/${encodeURIComponent(run.id)}?stream=true` + (run.seen >= 0 ? '&starting_after=' + run.seen : ''), { signal }); run.isBroken = false; }
    catch (error) { stream = null; if (signal.aborted || error.status) throw error; }
  }
}
/** One event of the Responses form. True for the last one. */
function take(run, event) {
  const { own } = run;
  if (Number.isInteger(event.sequence_number)) run.seen = event.sequence_number;
  switch (event.type) {
    case 'response.created': starts(run); if (!run.id) run.id = event.response?.id; break;
    case 'response.reasoning_text.delta': add(run, 'thought', event.delta); break;
    case 'response.output_text.delta': add(run, 'text', event.delta); break;
    case 'response.completed': case 'response.incomplete': case 'response.failed': {
      const { status, usage, timings, error } = event.response, count = usage && { read: usage.input_tokens, known: usage.input_tokens_details?.cached_tokens, written: usage.output_tokens, thoughts: usage.output_tokens_details?.reasoning_tokens };
      if (timings) S.times = true;
      run.end = status === 'failed' ? { error: error?.message || 'The model failed' } : { stat: { ...count, ...timed(timings), end: { completed: 'finished by itself', cancelled: 'stopped' }[status] ?? 'cut, as it was as long as it may be' }, usage: count };
      return true;
    }
    case 'error': throw new Fault(500, event.error?.message ?? event.message ?? 'The model failed');
  }
  return false;
}
/** The server's own times, in the names of this page. */
const timed = own => own ? { speed: own.predicted_per_second, rspeed: own.prompt_n > 0 ? own.prompt_per_second : null, first: own.prompt_ms / 1e3, tried: own.draft_n, accepted: own.draft_n_accepted, ...(own.waited_ms >= 1e3 ? { waited: own.waited_ms / 1e3 } : {}), hits: own.experts_on_cards, slow: own.why_slow } : {};

/** An answer that nobody keeps: it ends with this page. It brings its times along. */
async function writeOnce(run, body) {
  run.once = true; watch(run);
  const stream = await ask('/v1/chat/completions', { method: 'POST', body, signal: run.abort.signal });
  run.id = stream.headers.get('X-Request-Id'); let reason = null, isWhole = false;
  const stat = run.stat = {};
  try {
    for await (const data of events(stream)) {
      if (run.isOver) return;
      if (data === '[DONE]') { isWhole = true; break; }
      const event = JSON.parse(data), choice = event.choices?.[0];
      if (event.error) throw new Fault(500, event.error.message ?? 'The model failed');
      const { prompt_progress: read, timings: times, usage } = event;
      if (read) { run.state = 'reading'; Object.assign(run, { done: read.processed, total: read.total, left: read.processed > read.cache ? (read.total - read.processed) * read.time_ms / 1e3 / (read.processed - read.cache) : null }); paint(run); }
      if (times) Object.assign(stat, timed(times), { read: times.cache_n + times.prompt_n, known: times.cache_n, written: times.predicted_n });
      if (usage) Object.assign(stat, { read: usage.prompt_tokens, known: usage.prompt_tokens_details?.cached_tokens, written: usage.completion_tokens, thoughts: usage.completion_tokens_details?.reasoning_tokens });
      if (choice?.delta?.reasoning_content) add(run, 'thought', choice.delta.reasoning_content);
      if (choice?.delta?.content) add(run, 'text', choice.delta.content);
      if (choice?.finish_reason) reason = choice.finish_reason;
    }
  } catch (error) { if (error instanceof Fault || run.isOver) throw error; }
  if (!isWhole && !reason) throw new Fault(0, 'The connection to the server broke before the answer was complete');
  run.end = { stat: { ...stat, end: reason === 'length' ? 'cut, as it was as long as it may be' : 'finished by itself' }, usage: stat };
}

function starts(run) {
  if (run.state === 'writing') return;
  run.state = 'writing'; paint(run);
  // Other answers came before this one. While it is being written, all of them are counted.
  if (!run.once && !S.times) numbers().then(own => { if (own && !run.isOver && !run.end) { const base = based(own, true); if (base) { run.bases.push(base); if (run.chat.pending) run.chat.pending.bases = run.bases; } } });
}
function add(run, part, text) {
  if (typeof text !== 'string') return;
  starts(run);
  if (part === 'thought') run.thinks ??= performance.now(); else if (run.thinks && !run.own.secs && !run.isOld) run.own.secs = Math.max(1, Math.round((performance.now() - run.thinks) / 1e3));
  run.own[part] += text; paint(run);
  // If the server ends, what was written until then is still here.
  if (Date.now() - run.saved > 4000) { run.saved = Date.now(); keep(run.chat); }
}

/** Looks at how the server gets on with a request until it writes: whether others are before it, and how much of the prompt is read. */
async function watch(run) {
  if (run.isWatched) return; run.isWatched = true;
  let before = null;
  while (!run.isOver && run.state !== 'writing') {
    await pause(350); if (run.isOver || run.state === 'writing') return;
    try {
      if (S.several && !run.id && await lookModels()) { top(); }
      if (!run.id) { paint(run); continue; }
      const own = (await get('/slots', { quiet: true }))[0]?.requests?.find(one => one.id === run.id);
      if (!own || run.state === 'writing') continue;
      if (own.state === 'waiting') run.waited = own.seconds;
      if (own.state === 'reading' && !run.once) {
        if (before && own.read > before.read) run.left = (own.prompt_tokens - own.read) * (own.seconds - before.seconds) / (own.read - before.read);
        before ??= own; Object.assign(run, { state: 'reading', done: own.read, total: own.prompt_tokens });
      }
      paint(run);
    } catch { /* The answer itself tells what is wrong. */ }
  }
}

/** The answer is over, for whatever reason. */
function end(run, { stat, usage, error, isLost }) {
  const { chat, own } = run;
  run.isOver = true; RUNS.delete(chat.id); chat.changed = Date.now();
  // A server that can't be reached may still write. Then the answer can be looked for later.
  if (!isLost) chat.pending = null;
  if (stat) { own.stat = { ...own.stat, ...(run.waited >= 1 ? { waited: run.waited } : {}), ...stat }; settle(own, chat); if (usage?.read != null) chat.used = usage.read + usage.written; }
  if (error) own.error = error;
  own.when = Date.now(); keep(chat); drawAll(own);
  say(error ? 'The answer failed' : stat.end === 'stopped' ? 'Stopped' : 'The answer is finished');
  if (run.once || !run.id || isLost) return;
  if (stat?.end !== 'stopped' || run.end) count(run).then(() => drop(run.id));
}
/** The server need not keep what is stored here now. */
const drop = async id => { try { await ask('/v1/responses/' + encodeURIComponent(id), { method: 'DELETE', quiet: true }); } catch { /* It may be gone already. */ } };
/** The times of an answer that didn't bring them. The server counts an answer a moment after its last event, so an earlier one may be counted
 *  first. Ours is the one with as long a prompt, or where that isn't known, the only one that was there. */
async function count(run) {
  const { own, chat } = run, { stat } = own;
  if (!stat || stat.speed != null || !run.bases.length) return;
  for (let tries = 0; tries < 12; tries++) {
    const now = await numbers(); if (!now?.requests) return;
    for (const base of run.bases) {
      const { last, tokens, drafts } = now, known = tokens.known - base.tokens.known, read = tokens.read - base.tokens.read + known;
      if (now.requests.answered - base.answered !== 1 || (stat.read == null ? !base.isSure : stat.read !== read)) continue;
      if (stat.read == null) { Object.assign(stat, { read, known, written: tokens.written - base.tokens.written }); chat.used = read + stat.written; }
      Object.assign(stat, { first: last.first_token, speed: last.written || null, rspeed: read > known ? last.read || null : null, tried: drafts.tried - base.tried, accepted: drafts.accepted - base.accepted });
      settle(own, chat); keep(chat); drawAll(own); return;
    }
    if (run.bases.every(one => now.requests.answered - one.answered > 1)) return;
    await pause(120);
  }
}
/** Says in words why an answer started late or was slow: the server's own words, or else what its numbers tell. */
function settle(own, chat) {
  const { stat } = own, fresh = stat.read - stat.known, asked = chat.msgs[chat.msgs.indexOf(own) - 1]; delete own.why;
  if (stat.slow) own.why = stat.slow;
  else if (stat.waited >= 2 && stat.waited > (stat.first ?? 0)) own.why = `Slow start: it waited about ${n(stat.waited)} s for another answer.`;
  else if (stat.first >= 3 && fresh >= 1000) own.why = asked?.files?.length ? `Slow start: the file was new, so ${n(fresh)} tokens had to be read. The next question usually starts at once.` : `Slow start: ${n(fresh)} tokens were new to the server and had to be read.`;
}

function stop(chat) {
  const run = runOf(chat); if (!run) return;
  end(run, { stat: { ...run.stat, end: 'stopped' }, usage: run.stat?.read != null ? run.stat : null });
  // Before the server has given the answer a number, closing the connection is the only way. A moment later it has one.
  if (run.once) run.abort.abort(); else if (run.id) cancel(run); else pause(500).then(() => { if (!run.id) run.abort.abort(); });
}
async function cancel(run) {
  run.abort.abort();
  try { await ask(`/v1/responses/${encodeURIComponent(run.id)}/cancel`, { method: 'POST', quiet: true }); await count(run); } catch (error) { if (error.status !== 404) toast('The server did not hear that it should stop'); }
  drop(run.id);
}

/** Goes on with an answer that was being written when the page was closed. */
function resume(chat) {
  const own = chat.msgs.at(-1), { id, text, thought, bases } = chat.pending ?? {};
  if (!own || own.me || runOf(chat) || !chat.pending && own.when) return;
  if (!id) { chat.pending = null; own.when = Date.now(); own.error = own.text ? 'The page was closed before the answer was complete.' : 'The page was closed before the server had taken the question.'; keep(chat); return; }
  delete own.error; const before = { text: own.text, thought: own.thought }, run = begin(chat, own);
  Object.assign(run, { id, bases: bases ?? [], isOld: true });
  write(run, async () => {
    watch(run);
    let stream;
    try { stream = await ask(`/v1/responses/${encodeURIComponent(id)}?stream=true`, { signal: run.abort.signal }); }
    catch (error) {
      if (error.status === 404) {
        // Another tab may have read it to the end.
        const other = await stored(chat.id); if (other && !other.pending) { run.isOver = true; RUNS.delete(chat.id); replace(other); return; }
      }
      if (error.status) throw error; stream = null;
    }
    // All events come again from the first on, so the text begins where the answer began.
    if (stream) { own.text = before.text.slice(0, text); own.thought = before.thought.slice(0, thought); const live = LIVE.get(run); if (live) { drawAll(own); } }
    await follow(run, stream);
  });
}

/** An error in words that help. */
function plainly(error) {
  const long = /prompt is too long: (\d+) tokens > (\d+) maximum/.exec(error.message);
  if (long) return `This chat is too long for the model: it has ${n(long[1])} tokens, and at most ${n(long[2])} are possible. Nothing was left out silently. Delete messages, or begin a new chat.`;
  if (error.status === 404 && /is kept here/.test(error.message)) return 'The server no longer has this answer, probably since it was started again. This is what was written until then.';
  if (error.status === 413) return 'This is more than the server takes at once (64 MiB). Use fewer or smaller pictures.';
  if (error.status === 0 || error instanceof TypeError) return (error instanceof Fault ? error.message : 'The connection to the server broke') + '.';
  if (error instanceof Fault) return (error.status === 400 ? 'The server refused this: ' : '') + error.message.replace(/\.?$/, '.');
  return 'Something went wrong on this page: ' + error.message;
}

// ---- files
const PICTURE = /^image\//, MOST_TEXT = 8 << 20;
async function addFiles(list) {
  const chat = nowChat(), box = draft(chat);
  for (const file of list) {
    try {
      if (PICTURE.test(file.type) && file.type !== 'image/svg+xml') {
        if (isReady() && S.props?.modalities?.vision === false) { toast('This model can\'t see pictures here. For that, run: rattlenode config set pictures yes, and start the server again.'); continue; }
        box.files.push({ name: file.name || 'picture', blob: await picture(file) });
      } else {
        if (file.size > MOST_TEXT) { toast(`${file.name} is too long. A text file can have 8 MiB.`); continue; }
        const text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
        if (text.includes('\0')) throw new TypeError('no text');
        box.files.push({ name: file.name, text: text.replace(/\r\n/g, '\n') });
      }
    } catch { toast(`${file.name} is neither a text nor a picture that this browser can read`); }
  }
  if (nowChat() === chat) drawAdds();
}
/** The server reads PNG and JPEG. Other kinds and very large ones are drawn again here. */
async function picture(file) {
  const isKnown = /^image\/(png|jpeg)$/.test(file.type), own = await createImageBitmap(file);
  if (isKnown && file.size <= 8 << 20 && own.width * own.height <= 4e7) { own.close(); return new Blob([file], { type: file.type }); }
  const part = Math.min(1, 3000 / Math.max(own.width, own.height)), canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(own.width * part)); canvas.height = Math.max(1, Math.round(own.height * part));
  canvas.getContext('2d').drawImage(own, 0, 0, canvas.width, canvas.height); own.close();
  const isPhoto = file.type === 'image/jpeg' || file.size > 8 << 20;
  return new Promise((done, failed) => canvas.toBlob(blob => blob ? done(blob) : failed(new TypeError('no picture')), isPhoto ? 'image/jpeg' : 'image/png', .92));
}
// Addresses of pictures in the browser's own memory. They are given back when another chat is shown.
const SHOWN = new Map();
const shown = blob => { if (!SHOWN.has(blob)) SHOWN.set(blob, URL.createObjectURL(blob)); return SHOWN.get(blob); };
const hide = () => { for (const own of SHOWN.values()) URL.revokeObjectURL(own); SHOWN.clear(); };

// ---- what is on the page
// Which thoughts and numbers are open, what is being written in each chat, and the parts of an answer that is being written.
const FOLDS = new WeakMap(), DRAFTS = new Map(), LIVE = new WeakMap(), NODES = new WeakMap();
const folds = own => { if (!FOLDS.has(own)) FOLDS.set(own, {}); return FOLDS.get(own); };
const draft = chat => { if (!DRAFTS.has(chat.id)) DRAFTS.set(chat.id, { text: '', files: [], from: null }); return DRAFTS.get(chat.id); };

const statLine = own => [own.written != null && `${n(own.written)} tokens`, own.speed && `${n(own.speed)} tokens/s`, own.first != null && `first word ${n(own.first + (own.waited ?? 0), 1)} s`, own.end !== 'finished by itself' && own.end].filter(Boolean).join(' · ') || 'Numbers';
function facts(own) {
  const has = (name, value, text) => value != null && [name, text(value)];
  return h('div', { class: 'facts' }, [has('Writing', own.speed || null, one => n(one, 1) + ' tokens/s'), has('Reading', own.rspeed || null, one => n(one) + ' tokens/s'), has('First word after', own.first, one => n(one + (own.waited ?? 0), 1) + ' s'),
    has('Waited for others', own.waited, one => 'about ' + n(one, 1) + ' s'), has('Newly read', own.read == null ? null : own.read - own.known, one => n(one) + ' tokens'), has('Already known', own.read ? own.known / own.read : null, one => n(one * 100) + '%'),
    has('Written', own.written, one => n(one) + ' tokens'), has('Of them thoughts', own.thoughts || null, one => n(one) + ' tokens'), has('Guesses that were right', own.tried > 0 ? own.accepted / own.tried : null, one => n(one * 100) + '%'), has('Experts found on the cards', own.hits, one => n(one * 100) + '%'), has('Ended', own.end, one => one)]
    .filter(Boolean).map(([name, value]) => h('div', {}, h('span', { class: 'soft' }, name), h('b', { class: 'num' }, value))));
}

const chip = file => file.blob ? h('img', { src: shown(file.blob), alt: file.name, title: file.name }) : h('span', { class: 'file' }, `${file.name}, ${n(file.text.split('\n').length - (file.text.endsWith('\n') ? 1 : 0))} lines`);
function thoughts(own, isLive) {
  if (!own.thought) return [];
  const open = folds(own).thought ?? isLive, text = document.createTextNode(clean(own.thought));
  return [h('button', { type: 'button', class: 'think', 'aria-expanded': String(open), onclick: () => { folds(own).thought = !open; drawAll(own); } }, (open ? '▾ ' : '▸ ') + (isLive && !own.text ? 'Thinking' : own.secs ? `Thought for ${n(own.secs)} s` : 'Thoughts')), open && h('div', { class: 'thought' }, text)];
}
function message(chat, own) {
  const run = runOf(chat), at = chat.msgs.indexOf(own), isLast = at === chat.msgs.length - 1;
  if (own.me) return h('div', { class: 'me' }, own.files?.length > 0 && h('div', { class: 'files' }, own.files.map(chip)), own.text && h('div', { class: 't' }, own.text), h('div', { class: 'acts' }, btn('Edit and ask again', () => edit(chat, chat.msgs.indexOf(own)), 'idle'), btn('Copy', () => copy(own.text), '')));
  if (run?.own === own) return living(run);
  const text = h('div', { class: 'answer' }, thoughts(own, false)), box = paper(); box.grow(own.text); text.append(box.node);
  if (own.error) text.append(h('div', { class: 'why wrong' }, own.error));
  if (chat.pending && isLast) { text.append(h('div', { class: 'why' }, own.error ? 'The server may still be writing it. ' : 'Another tab reads this answer. ', btn(own.error ? 'Look again' : 'Read it here', () => { resume(chat); drawAll(); }, 'btn plain'))); return text; }
  if (own.stat) {
    const open = folds(own).stat;
    text.append(h('button', { type: 'button', class: 'stat', title: 'Show all numbers', 'aria-expanded': String(!!open), onclick: () => { folds(own).stat = !open; drawAll(own); } }, statLine(own.stat) + (open ? '  ▾' : '  ▸'))); if (open) text.append(facts(own.stat));
    if (own.why) text.append(h('div', { class: 'why' }, own.why));
  }
  text.append(h('div', { class: 'acts' }, own.text && btn('Copy', () => copy(bare(own.text)), ''), isLast && own.text && (own.stat?.end === 'stopped' || own.error) && btn('Continue', () => answer(chat, own), 'idle'), isLast && btn('Try again', () => { chat.msgs.pop(); answer(chat); }, 'idle'),
    btn('Branch from here', () => branch(chat, chat.msgs.indexOf(own)), ''), btn('Delete', () => cut(chat, chat.msgs.indexOf(own)), 'idle')));
  return text;
}
/** An answer that is being written. `paint` fills its parts. */
function living(run) {
  const { own } = run, doing = h('div', { class: 'doing num' }), head = h('div'), text = paper(), node = h('div', { class: 'answer' }, doing, head, text.node);
  LIVE.set(run, { doing, head, text, node, thought: -1, length: -1, said: '' }); fill(run); return node;
}
function doing(run) {
  if (run.isBroken) return ['The connection broke. The server writes on, and this page looks for it again.'];
  if (run.state === 'writing') return [];
  if (run.state === 'reading') return [`Reading ${n(run.done)} of ${n(run.total)} tokens` + (run.left >= .5 ? `, ${n(Math.max(1, run.left))} s left` : ''), run.done / Math.max(1, run.total)];
  if (S.loading && !run.id) return [`Loading ${S.loading}`];
  return [run.waited >= 1 ? `Waiting for another answer, ${n(run.waited)} s` : 'Waiting for the server'];
}
function fill(run) {
  const live = LIVE.get(run), { own } = run; if (!live) return;
  const [line, part] = doing(run), said = `${line}|${part}`;
  if (said !== live.said) { live.said = said; live.doing.hidden = !line; live.doing.replaceChildren(...(line ? [h('div', { class: 'soft' }, line)] : []), ...(part != null ? [h('div', { class: 'bar' }, h('i', { style: `width:${part * 100}%` }))] : [])); }
  // The thoughts get a new head when they begin, and when the answer does.
  const stage = own.thought ? own.text ? 2 : 1 : 0;
  if (stage !== live.stage) { live.stage = stage; live.head.replaceChildren(...thoughts(own, true).filter(Boolean)); live.thought = own.thought.length; }
  else if (own.thought.length !== live.thought) { live.head.querySelector('.thought')?.firstChild.appendData(clean(own.thought.slice(live.thought))); live.thought = own.thought.length; }
  if (own.text.length !== live.length) { live.length = own.text.length; live.text.grow(own.text); }
}
const isLow = own => own.scrollHeight - own.scrollTop - own.clientHeight < 60;
/** Shows what is new once the browser draws again. The page only follows while the reader is at the end. */
function paint(run) {
  if (run.isPlanned) return; run.isPlanned = true;
  const go = () => { run.isPlanned = false; const box = $('msgs'); if (run.isOver || !box || !LIVE.get(run)?.node.isConnected) return; const low = isLow(box); fill(run); if (low) box.scrollTop = box.scrollHeight; };
  // A page in the background draws nothing, but its timers go on.
  if (document.hidden) setTimeout(go, 1000); else requestAnimationFrame(go);
}

/** Draws the messages, the list and the ring again, or only one message of them. */
function drawAll(only) {
  if (S.view !== 'chat' || !$('msgs')) return;
  const chat = nowChat(), box = $('msgs'), low = isLow(box), place = box.scrollTop;
  if (only && !chat.msgs.includes(only)) { drawList(); return; }
  if (only && NODES.get(only)?.isConnected) { const old = NODES.get(only), had = [...old.querySelectorAll('button')].indexOf(document.activeElement), fresh = message(chat, only); NODES.set(only, fresh); old.replaceWith(fresh); if (had >= 0) fresh.querySelectorAll('button')[had]?.focus({ preventScroll: true }); }
  else if (!chat.msgs.length) box.replaceChildren(hello());
  else box.replaceChildren(...chat.msgs.map(own => { const node = message(chat, own); NODES.set(own, node); return node; }));
  box.scrollTop = low ? box.scrollHeight : place;
  drawList(); drawRing(); drawSend(); drawTitle();
}
function hello() {
  if (!model() && S.several) return h('div', { class: 'hello' }, h('h1', {}, S.loading ? `Loading ${S.loading}` : 'Choose a model to begin'), !S.loading && h('div', {}, btn('Show my models', event => { event.stopPropagation(); showModels(); }, 'btn go')));
  const fillIn = text => () => { const field = $('ask'); field.value = text; field.dispatchEvent(new Event('input')); field.focus(); };
  return h('div', { class: 'hello' }, h('h1', {}, 'What can I help you with?'), h('div', { class: 'sug' }, [['Explain', 'How does a planner place a model on two cards?'], ['Read a file', 'Add a file below and ask about it'], ['Write', 'A short letter to my landlord about the heating']].map(([name, text], at) => h('button', { type: 'button', onclick: at === 1 ? () => $('files').click() : fillIn(text) }, h('b', {}, name), h('div', { class: 'soft small' }, text)))));
}

const used = chat => chat.used == null || !context() ? null : Math.min(100, chat.used / context() * 100);
function drawRing() { const own = used(nowChat()), text = own == null ? '–' : n(own) + '%'; if (!$('ring')) return; $('ring').style.setProperty('--p', (own ?? 0) + '%'); $('ringn').textContent = text; $('ring').setAttribute('aria-label', own == null ? 'How full the chat is' : `The chat is ${text} full`); }
function drawSend() { const own = $('send'), isBusy = !!runOf(nowChat()); if (own) own.textContent = isBusy ? 'Stop' : 'Send'; $('msgs')?.classList.toggle('busy', isBusy); if ($('ask')) $('ask').placeholder = model() ? 'Ask ' + model() : 'Ask something'; }
const drawTitle = () => { const own = nowChat(); if ($('title')) $('title').textContent = clean(own.temp ? 'This chat is never stored. It is gone once you close or reload the page' : own.title); };
function drawAdds() {
  const own = draft(nowChat());
  $('adds').replaceChildren(...own.files.map((file, at) => h('span', { class: 'file' }, file.blob && h('img', { src: shown(file.blob), alt: '' }), file.name, h('button', { type: 'button', 'aria-label': 'Remove ' + file.name, onclick: () => { own.files.splice(at, 1); drawAdds(); $('ask').focus(); } }, '×'))));
  $('again').replaceChildren(...(own.from == null ? [] : [h('div', { class: 'again' }, h('span', {}, `Sending this replaces the chat from that question on (${n(nowChat().msgs.length - own.from)} messages).`), btn('Cancel', () => { DRAFTS.delete(nowChat().id); $('ask').value = ''; tall(); drawAdds(); }))]));
}
const tall = () => { const own = $('ask'); own.style.height = 'auto'; own.style.height = own.scrollHeight + 'px'; };

function send() {
  const chat = nowChat(); if (runOf(chat)) return stop(chat);
  const box = draft(chat), text = $('ask').value.trim(); if (!text && !box.files.length) return;
  if (!model() && S.several) { toast('Choose a model first'); return showModels(); }
  if (box.from != null) { chat.msgs.length = box.from; chat.used = null; }
  if (!chat.msgs.length && !chat.temp && !chat.named) chat.title = (text || box.files[0].name).replace(/\s+/g, ' ').slice(0, 44);
  chat.msgs.push({ me: true, text, ...(box.files.length ? { files: box.files } : {}) });
  DRAFTS.delete(chat.id); $('ask').value = ''; tall(); drawAdds(); answer(chat);
  $('msgs').scrollTop = $('msgs').scrollHeight; address();
}
function edit(chat, at) { const own = chat.msgs[at]; DRAFTS.set(chat.id, { text: own.text, files: [...(own.files ?? [])], from: at }); $('ask').value = own.text; tall(); drawAdds(); $('ask').focus(); }
function branch(chat, at) {
  const own = { ...fresh(chat.temp), title: chat.temp ? chat.title : chat.title.replace(/ \(branch\)$/, '') + ' (branch)', set: { ...chat.set }, msgs: structuredClone(chat.msgs.slice(0, at + 1)), named: true };
  CHATS.unshift(own); keep(own); openChat(own.id); recount(own); toast('A new chat goes on from here');
}
function cut(chat, at) {
  const [own] = chat.msgs.splice(at, 1), before = chat.used; chat.used = null; keep(chat); drawAll(); recount(chat);
  toast('Deleted. The model no longer sees it.', () => { if (runOf(chat)) return toast('Not while an answer is written'); chat.msgs.splice(Math.min(at, chat.msgs.length), 0, own); chat.used = before; keep(chat); drawAll(); });
}
/** Lets the server count the tokens of a chat, where no answer told them. It does that without the model. */
async function recount(chat) {
  if (!isReady() || runOf(chat) || !chat.msgs.length) return;
  const count = chat.msgs.length;
  try { const { set } = chat, own = await get('/v1/responses/input_tokens', { method: 'POST', quiet: true, body: { model: model(), input: await conversation(chat, chat.msgs, false), ...(set.system ? { instructions: set.system } : {}) } }); if (count === chat.msgs.length && !runOf(chat)) { chat.used = own.input_tokens; keep(chat); if (chat === nowChat()) drawRing(); } } catch { /* The next answer tells it. */ }
}

// ---- the list
function newChat(temp) {
  const own = nowChat(); let chat = CHATS.find(one => !one.msgs.length && one.temp === !!temp && !runOf(one));
  // A temporary chat ends when another one is begun.
  if (own?.temp && own.msgs.length) { stop(own); CHATS.splice(CHATS.indexOf(own), 1); DRAFTS.delete(own.id); }
  if (!chat) { chat = fresh(temp); CHATS.unshift(chat); }
  openChat(chat.id); $('ask')?.focus();
}
function openChat(id) { S.chat = id; S.open = false; hide(); go('chat'); const box = $('msgs'); if (box) box.scrollTop = box.scrollHeight; const chat = nowChat(); if (chat?.used == null) recount(chat); }
/** A chat was changed in another tab. */
function replace(other) { const at = CHATS.findIndex(own => own.id === other.id); if (at < 0) CHATS.unshift(other); else CHATS[at] = other; if (S.chat === other.id && S.view === 'chat') drawAll(); else drawList(); }

const DAY = 864e5;
function group(when) { const start = new Date(); start.setHours(0, 0, 0, 0); const days = Math.ceil((start - when) / DAY); return days <= 0 ? 'Today' : days === 1 ? 'Yesterday' : days < 8 ? 'Last 7 days' : 'Older'; }
function found() {
  const words = S.find.toLowerCase().split(/\s+/).filter(Boolean);
  return CHATS.filter(own => { if (!own.msgs.length) return false; if (!words.length) return true; const text = [own.title, ...own.msgs.map(one => one.text), ...own.msgs.flatMap(one => (one.files ?? []).map(file => file.name))].join('\n').toLowerCase(); return words.every(word => text.includes(word)); }).sort((a, b) => b.changed - a.changed);
}
function drawList() {
  if (!$('found')) return;
  const list = found(), out = []; let last = '';
  for (const chat of list) {
    const day = group(chat.changed); if (day !== last) out.push(h('h2', {}, last = day));
    out.push(h('div', { class: 'c' + (chat.id === S.chat ? ' on' : '') }, runOf(chat) && h('span', { class: 'dot busy', title: 'An answer is being written' }), h('button', { type: 'button', class: 't', title: chat.title, 'aria-current': chat.id === S.chat ? 'true' : null, onclick: () => openChat(chat.id) }, chat.title), h('button', { type: 'button', class: 'm', 'aria-label': `Rename or delete ${chat.title}`, 'aria-haspopup': 'true', onclick: event => more(event, chat) }, '⋯')));
  }
  if (!out.length) out.push(h('p', { class: 'soft small', style: 'padding:10px 9px' }, S.find ? 'No chat has these words' : 'Your chats will be listed here'));
  $('found').replaceChildren(...out); $('foot').hidden = !CHATS.some(own => own.msgs.length);
}
function more(event, chat) {
  event.stopPropagation(); const from = event.currentTarget.getBoundingClientRect(), edge = $('body').getBoundingClientRect();
  const own = pop('', h('button', { type: 'button', class: 'line', onclick: () => { shut(); rename(chat); } }, 'Rename'), h('button', { type: 'button', class: 'line', onclick: () => { shut(); remove(chat); } }, 'Delete'));
  own.style.cssText = `width:150px;left:${Math.max(4, from.right - edge.left - 150)}px;top:${Math.min(from.bottom - edge.top + 2, edge.height - 100)}px`; own.firstChild.focus();
}
async function rename(chat) { const own = await askText('Rename this chat', chat.title); if (own) { chat.title = own; chat.named = true; keep(chat); drawAll(); } }
function remove(chat) {
  const at = CHATS.indexOf(chat); if (at < 0) return; stop(chat); CHATS.splice(at, 1); if (!chat.temp) forget(chat);
  if (S.chat === chat.id) newChat(); else drawList();
  toast('The chat is deleted', () => { CHATS.splice(Math.min(at, CHATS.length), 0, chat); keep(chat); openChat(chat.id); });
}
async function removeAll() {
  const count = CHATS.filter(own => own.msgs.length).length; if (!count) return toast('There are no chats');
  if (!await sure('Delete all chats?', `${count === 1 ? 'The one chat' : `All ${n(count)} chats`} in this browser will be deleted for good, with ${count === 1 ? 'its' : 'their'} files and pictures. This can't be undone.`, 'Delete all chats')) return;
  for (const chat of CHATS) stop(chat);
  CHATS = []; DRAFTS.clear();
  try { await inStore('readwrite', own => own.clear()); others?.postMessage({ cleared: true }); toast('All chats are deleted'); } catch { toast('This browser could not delete the chats'); }
  newChat();
}

// ---- what counts for this chat only
const LONGEST = [[null, 'No limit'], [1000, '1,000 tokens'], [8000, '8,000 tokens'], [32000, '32,000 tokens']];
function options(chat) {
  const { set } = chat, own = defaults(), auto = name => own[name] == null ? 'automatic' : `automatic: ${n(own[name], Number.isInteger(own[name]) ? 0 : 2)}`;
  const change = (name, value) => { if (value == null || value === '') delete set[name]; else set[name] = value; keep(chat); };
  const field = (name, label, low, high, step) => { const input = h('input', { type: 'number', min: low, max: high, step, placeholder: auto(name), value: set[name] ?? '', oninput: () => { const value = input.value === '' ? null : Number(input.value), isRight = value == null || value >= low && value <= high && (step !== 1 || Number.isInteger(value)); input.setCustomValidity(isRight ? '' : `From ${low} to ${high}`); if (isRight) change(name, value); else input.reportValidity(); } }); return h('label', {}, label, input); };
  const warm = h('span', { class: 'soft num' }), warmText = () => { warm.textContent = set.temperature != null ? `${set.temperature}, ${auto('temperature')}` : auto('temperature'); }; warmText();
  return h('aside', { id: 'opts', 'aria-label': 'Chat options' }, h('div', { class: 'head' }, h('h2', {}, 'This chat only'), btn('Close', () => { S.opts = false; showChat(); }, 'btn plain')),
    h('label', {}, 'What the model should know or be', h('textarea', { id: 'system', rows: 4, placeholder: 'For example: You are a careful code reviewer. Answer briefly.', value: set.system ?? '', oninput: event => change('system', event.target.value.trim() ? event.target.value : null) })),
    h('label', {}, 'Creativity', h('input', { id: 'warm', type: 'range', min: 0, max: 1.5, step: .1, value: set.temperature ?? own.temperature ?? .7, oninput: event => { change('temperature', Number(event.target.value)); warmText(); } }), warm),
    h('label', {}, 'Longest answer', h('select', { id: 'longest', onchange: event => change('most', Number(event.target.value) || null) }, LONGEST.map(([value, name]) => h('option', { value: value ?? '', selected: (set.most ?? null) === value }, name)))),
    h('details', { open: ['top_p', 'top_k', 'min_p', 'repeat_penalty'].some(name => set[name] != null) }, h('summary', {}, 'More about how words are chosen'), field('top_p', 'Only the likeliest words, up to this share (top-p)', 0, 1, .01), field('top_k', 'Only this many of the likeliest words (top-k), 0 for all', 0, 1000, 1), field('min_p', 'No word that is less likely than this part of the likeliest (min-p)', 0, 1, .01), field('repeat_penalty', 'Penalty for repeated words, 1 for none', .1, 10, .01)),
    btn('Back to the settings', () => { chat.set = {}; keep(chat); showChat(); toast('This chat follows the server\'s settings again'); }), h('p', { class: 'soft small' }, 'Only what you change here is sent. All else stays as the server has it.'));
}

function full(event) {
  event.stopPropagation(); const chat = nowChat(), most = context(), text = h('h2'), bar = h('i'), room = h('p', { class: 'small soft' });
  const put = () => { const own = used(chat); text.textContent = chat.used == null ? 'Not counted yet' : most ? `${n(chat.used)} of ${n(most)} tokens` : `${n(chat.used)} tokens`; bar.style.width = (own ?? 0) + '%'; room.textContent = chat.used != null && most ? `Room for ${n(Math.max(0, most - chat.used))} more, for questions, thoughts and answers together.` : ''; };
  put(); pop('full', text, h('div', { class: 'bar' }, bar), room, h('p', { class: 'small soft' }, 'Nothing is ever dropped silently. When the chat is full, the server refuses the next question, and you are told so.'));
  recount(chat).then(put);
}

function drawEffort() {
  const own = $('effort'), can = levels(), set = nowChat().set.effort; if (!own) return;
  own.replaceChildren(...['', ...(can ?? (set ? [set] : []))].map(one => h('option', { value: one, selected: one === (set ?? '') }, one || 'automatic'))); own.closest('label').hidden = !!can && !can.length;
}
function showChat() {
  const chat = nowChat(), box = draft(chat), words = $('ask') && $('ask').dataset.chat === chat.id ? $('ask').value : box.text, at = $('msgs')?.dataset.chat === chat.id ? $('msgs').scrollTop : null;
  top(h('span', { class: 'soft hidephone title', id: 'title' }), btn('Chat options', () => { S.opts = !S.opts; showChat(); }, 'btn', { 'aria-expanded': String(S.opts) }));
  const ask = h('textarea', { id: 'ask', rows: 1, 'aria-label': 'Your question', value: words, 'data-chat': chat.id, oninput: event => { draft(chat).text = event.target.value; tall(); },
    onkeydown: event => { if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); if (!runOf(nowChat())) send(); } }, onpaste: event => { const files = [...event.clipboardData.files]; if (files.length) { event.preventDefault(); addFiles(files); } } });
  const files = h('input', { type: 'file', id: 'files', multiple: true, hidden: true, onchange: event => { addFiles([...event.target.files]); event.target.value = ''; } });
  const boxed = h('div', { class: 'boxed' }, h('div', { id: 'again' }), h('div', { id: 'adds' }), ask, h('div', { class: 'tools' }, files, btn('Add file', () => files.click()),
    h('label', { class: 'soft small' }, h('span', { class: 'word' }, 'Thinking '), h('select', { id: 'effort', class: 'btn', 'aria-label': 'Thinking', onchange: event => { const own = nowChat(); if (event.target.value) own.set.effort = event.target.value; else delete own.set.effort; keep(own); } })),
    h('button', { type: 'button', class: 'ring', id: 'ring', title: 'How full the chat is', onclick: full }, h('span', { id: 'ringn' })), btn('Send', send, 'btn go', { id: 'send' })));
  const list = h('aside', { id: 'list', 'aria-label': 'Chats' }, h('div', { class: 'new' }, btn('New chat', () => newChat(), 'btn go'), btn('Temporary', () => newChat(true), 'btn', { title: 'Is never stored' })), h('input', { id: 'find', type: 'search', placeholder: 'Search chats', 'aria-label': 'Search chats', value: S.find, oninput: event => { S.find = event.target.value; drawList(); } }), h('div', { id: 'found' }),
    h('p', { class: 'soft small foot' }, hasStore ? 'Chats stay in this browser, unencrypted. ' : 'This browser stores nothing, so chats are gone after a reload. ', h('span', { id: 'foot' }, btn('Delete all', removeAll, 'btn plain'))));
  const talk = h('section', { id: 'talk', 'aria-label': 'Chat' }, h('div', { id: 'msgs', 'data-chat': chat.id }), h('div', { id: 'compose' }, h('div', {}, boxed, h('p', { class: 'soft small under' }, 'Models make mistakes. Check what matters.'))));
  for (const name of ['dragover', 'dragleave', 'drop']) talk.addEventListener(name, event => { if (!event.dataTransfer?.types.includes('Files')) return; event.preventDefault(); boxed.classList.toggle('drop', name === 'dragover'); if (name === 'drop') addFiles([...event.dataTransfer.files]); });
  $('body').replaceChildren(h('div', { id: 'chat', class: (S.opts ? 'wide ' : '') + (S.open ? 'open' : '') }, list, talk, S.opts && options(chat)));
  drawAll(); drawAdds(); drawEffort(); tall(); $('msgs').scrollTop = at ?? $('msgs').scrollHeight;
}
