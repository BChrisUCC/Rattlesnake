// ---- the text of a model as headings, lists, tables and code. Only nodes with text are made, so nothing in it can become HTML.
const DEEP = 8;

/** An address that may be opened, written out in full. Null for anything but the web, and for one that hides its computer behind a name. */
function web(text) { try { const own = new URL(text); return /^https?:$/.test(own.protocol) && !own.username && !own.password ? own.href : null; } catch { return null; } }
const link = address => h('a', { href: address, target: '_blank', rel: 'noopener noreferrer nofollow' }, address);

const LINK = /(!?)\[([^\[\]\n]{0,400})\]\(\s*<?([^\s()<>]{1,2000}(?:\([^\s()<>]{0,200}\)[^\s()<>]{0,200}){0,4})>?(?:\s+"[^"\n]{0,200}")?\s*\)/y;
const BARE = /https?:\/\/(?:[^\s<>"'`()\[\]{}|\\^*]|\([^\s<>"'`()\[\]{}|\\^*]{0,200}\)){1,2000}/y;
const SPECIAL = /[`*_\\\[!h]/g;
/** Bold, slanted, code and addresses in a line. A link shows where it goes, since only that can be clicked. */
function inline(text, deep = 0) {
  const out = []; let at = 0, plain = 0;
  // Marks without an end are looked for only once, so that a long text of them takes no time.
  const missing = new Set(), find = (mark, from) => { if (missing.has(mark)) return -1; const own = text.indexOf(mark, from); if (own < 0) missing.add(mark); return own; };
  const put = (node, end) => { if (at > plain) out.push(text.slice(plain, at)); out.push(...[node].flat()); at = plain = end; };
  for (;;) {
    SPECIAL.lastIndex = at; const found = SPECIAL.exec(text); if (!found) break;
    at = found.index; const sign = found[0];
    if (sign === '`') {
      let end = at; while (text[end] === '`') end++;
      const mark = text.slice(at, end), close = find(mark, end);
      if (close >= 0 && text[close + mark.length] !== '`') put(h('code', {}, text.slice(end, close).replace(/^ (.*) $/s, '$1')), close + mark.length); else at = end;
    } else if (sign === '\\') {
      if (/[*_`#~|\\]/.test(text[at + 1] ?? '')) put(text[at + 1], at + 2); else at++;
    } else if (sign === '*' || sign === '_') {
      const twice = text[at + 1] === sign, mark = twice ? sign + sign : sign, begin = at + mark.length, before = text[at - 1] ?? ' ';
      let close = deep < DEEP && /\S/.test(text[begin] ?? ' ') && text[begin] !== sign && (sign === '*' || !/\w/.test(before)) ? find(mark, begin) : -1;
      if (close > begin && twice && text[close + 2] === sign) close++;
      if (close > begin && /\S/.test(text[close - 1]) && (twice || text[close + 1] !== sign) && (sign === '*' || !/\w/.test(text[close + mark.length] ?? ' '))) put(h(twice ? 'b' : 'i', {}, inline(text.slice(begin, close), deep + 1)), close + mark.length); else at = begin;
    } else if (sign === 'h') {
      BARE.lastIndex = at; const own = (at === 0 || !/\w/.test(text[at - 1])) && BARE.exec(text), word = own && own[0].replace(/[.,;:!?]+$/, ''), address = word && web(word);
      if (address) put(link(address), at + word.length); else at++;
    } else {
      LINK.lastIndex = at; const own = LINK.exec(text), address = own && web(own[3]);
      if (!own) at++;
      else if (own[1]) put(['picture: ', own[2] || 'without a name', ' (', own[3], ')'], at + own[0].length);
      else put(address ? own[2] === own[3] || own[2] === address ? link(address) : [h('span', {}, inline(own[2].replace(/https?:/g, ''), DEEP)), ' (', link(address), ')'] : [own[2], ' (', own[3], ')'], at + own[0].length);
    }
  }
  if (plain < text.length) out.push(text.slice(plain));
  return out;
}

// ---- code
const words = text => new Set(text.split(' '));
const KEYWORDS = words('abstract alias and as assert async await auto begin bool boolean break byte case catch char class const constexpr continue crate def default defer del delete do done double dyn elif else elsif end ensures enum except export extends extern false False fi final finally float fn for foreach from func function global go goto if impl implements import in include inline instanceof int interface internal is lambda let local long loop match mod module move mut namespace new nil None nonlocal not null nullptr of operator or override package pass private protected proof pub public raise readonly ref requires return self Self short signed sizeof static str string struct super switch template then this throw trait true True try type typedef typename typeof undefined union unsafe unsigned until use using val var virtual void volatile when where while with yield');
const SQL = words('add all alter and as asc between by case create cross default delete desc distinct drop else end exists from full group having in index inner insert into is join key left like limit not null offset on or order outer primary references right select set table then union unique update values view when where with');
// For each family, what a comment looks like: to the end of the line, and from one mark to another.
const FAMILY = {
  c: { line: '//', open: '/*', close: '*/', names: 'c h cpp c++ cc hpp cs csharp java js jsx javascript ts tsx typescript go rust rs rattle rt swift kotlin kt scala dart php cuda glsl wgsl zig json jsonc css scss less proto objc' },
  hash: { line: '#', names: 'py python sh bash zsh shell fish console rb ruby yaml yml toml ini perl r make makefile dockerfile cmake elixir nix julia jl starlark bazel conf' },
  dash: { line: '--', names: 'sql lua haskell hs ada agda antt elm' },
};
const TONGUE = new Map(Object.values(FAMILY).flatMap(own => own.names.split(' ').map(name => [name, own])));
const TOKEN = /"(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?|`(?:[^`\\]|\\.)*`?|[A-Za-z_$][\w$]*|[^"'`A-Za-z_$]/g;
/** One line of code as nodes. `state` keeps whether a comment or a text of several lines is still open. */
function coloured(line, family, isSql, state) {
  if (!family || line.length > 4000) return [line];
  const out = [], put = (kind, text) => { if (!text) return; const last = out.at(-1); if (last && last[0] === kind) last[1] += text; else out.push([kind, text]); };
  let at = 0;
  while (at < line.length) {
    if (state.until) {
      const end = line.indexOf(state.until, at), stop = end < 0 ? line.length : end + state.until.length;
      put(state.kind, line.slice(at, stop)); if (end >= 0) state.until = null; at = stop; continue;
    }
    if (family.open && line.startsWith(family.open, at)) { put('cm', family.open); at += 2; [state.until, state.kind] = [family.close, 'cm']; continue; }
    if (line.startsWith(family.line, at) && (family.line !== '#' || at === 0 || /\s/.test(line[at - 1]))) { put('cm', line.slice(at)); break; }
    const three = line.slice(at, at + 3); if (family.line === '#' && (three === '"""' || three === "'''")) { put('st', three); at += 3; [state.until, state.kind] = [three, 'st']; continue; }
    TOKEN.lastIndex = at; const own = TOKEN.exec(line)[0]; at += own.length;
    // An apostrophe that nothing closes is no text, such as a lifetime.
    if (own[0] === "'" && (own.length === 1 || !own.endsWith("'"))) { put('', "'"); at -= own.length - 1; continue; }
    put(/^["'`]/.test(own) ? 'st' : (isSql ? SQL.has(own.toLowerCase()) : KEYWORDS.has(own)) ? 'kw' : '', own);
  }
  return out.map(([kind, text]) => kind ? h('span', { class: kind }, text) : text);
}
/** A box with code. `grow` takes the whole code again and only draws what is new. */
function code(language) {
  const name = language.toLowerCase().split(/[\s,{:]/)[0], family = TONGUE.get(name), isSql = name === 'sql', inside = h('code'), tail = h('span'); let state = {}, done = 0, text = '';
  inside.append(tail);
  const box = h('div', { class: 'code' }, h('header', {}, h('span', {}, language.slice(0, 40) || 'text'), btn('Wrap', event => event.currentTarget.setAttribute('aria-pressed', String(box.classList.toggle('wrap'))), 'btn plain', { 'aria-pressed': 'false' }), btn('Copy', () => copy(bare(text), 'Code copied'), 'btn plain')), h('pre', { tabindex: '0' }, inside));
  const grow = own => {
    text = own; const kept = [];
    for (let end; (end = text.indexOf('\n', done)) >= 0; done = end + 1) kept.push(...coloured(text.slice(done, end).replace(/\r$/, ''), family, isSql, state), '\n');
    if (kept.length) tail.before(...kept.map(kid => kid instanceof Node ? kid : clean(kid)));
    tail.replaceChildren(...coloured(text.slice(done), family, isSql, { ...state }).map(kid => kid instanceof Node ? kid : clean(kid)));
  };
  return { node: box, grow };
}

// ---- blocks
const FENCE = /^( {0,3})(`{3,}|~{3,})([^`]*)$/, ITEM = /^( {0,40})([-*+]|\d{1,9}[.)])(?:( +)(\S.*)?|)$/, HEAD = /^ {0,3}(#{1,6}) /, QUOTE = /^ {0,3}> ?/;
const isRule = line => { const own = line.replace(/\s/g, ''); return own.length > 2 && /^(-+|\*+|_+)$/.test(own); };
const cells = line => { const own = line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|'); for (let at = own.length - 2; at >= 0; at--) if (own[at].endsWith('\\')) own.splice(at, 2, own[at].slice(0, -1) + '|' + own[at + 1]); return own.map(cell => cell.trim()); };
const isBars = line => line != null && line.includes('-') && line.includes('|') && line.length < 2000 && cells(line).every(cell => /^:?-+:?$/.test(cell));
const spaces = line => line.length - line.trimStart().length;

/** Cuts lines into blocks. Each has the number of its first line and of the one after its last. */
function blocks(lines) {
  const out = []; let at = 0;
  while (at < lines.length) {
    const from = at, line = lines[at]; let own;
    if (!line.trim()) { at++; continue; }
    const fence = FENCE.exec(line);
    if (fence) {
      const [, room, mark, name] = fence, inside = []; at++;
      const ends = text => { const own = text.trim(); return own.length >= mark.length && spaces(text) < 4 && own[0] === mark[0] && own === mark[0].repeat(own.length); };
      while (at < lines.length && !ends(lines[at])) { const text = lines[at++]; inside.push(text.slice(Math.min(room.length, spaces(text)))); }
      at++; own = { kind: 'code', name: name.trim(), text: inside.join('\n') };
    } else if (HEAD.test(line)) { at++; own = { kind: 'head', level: HEAD.exec(line)[1].length, text: line.trim().replace(/^#+/, '').trim().replace(/ #+$/, '') }; }
    else if (isRule(line)) { at++; own = { kind: 'rule' }; }
    else if (QUOTE.test(line)) { const inside = []; while (at < lines.length && QUOTE.test(lines[at])) inside.push(lines[at++].replace(QUOTE, '')); own = { kind: 'quote', lines: inside }; }
    else if (ITEM.test(line)) {
      // An empty line ends a list only if what follows is neither another item nor indented.
      at++; while (at < lines.length) { const next = lines[at]; if (!next.trim()) { let far = at + 1; while (far < lines.length && !lines[far].trim()) far++; if (far >= lines.length || !(ITEM.test(lines[far]) || spaces(lines[far]) >= 2)) break; at = far; continue; } if (spaces(next) < 2 && !ITEM.test(next) && (HEAD.test(next) || FENCE.test(next) || QUOTE.test(next) || isRule(next))) break; at++; }
      own = { kind: 'list', lines: lines.slice(from, at) };
    } else if (line.includes('|') && isBars(lines[at + 1])) { at += 2; const rows = []; while (at < lines.length && lines[at].includes('|')) rows.push(cells(lines[at++])); own = { kind: 'table', heads: cells(line), sides: cells(lines[from + 1]), rows }; }
    else { at++; while (at < lines.length && lines[at].trim() && !HEAD.test(lines[at]) && !FENCE.test(lines[at]) && !QUOTE.test(lines[at]) && !ITEM.test(lines[at]) && !isRule(lines[at]) && !isBars(lines[at + 1])) at++; own = { kind: 'text', text: lines.slice(from, at).map(one => one.trim()).join('\n') }; }
    out.push({ ...own, from, to: Math.min(at, lines.length) });
  }
  return out;
}

function list(lines, deep) {
  const first = ITEM.exec(lines[0]), room = first[1].length, isCounted = /\d/.test(first[2]), items = [];
  for (const line of lines) {
    const own = ITEM.exec(line);
    // Up to one space more is still the same list. Deeper lines belong to the item above.
    if (own && own[1].length <= room + 1) { const gap = own[1].length + own[2].length + (own[3]?.length ?? 1); items.push({ gap, lines: [own[4] ?? ''] }); }
    else { const last = items.at(-1); last.lines.push(line.slice(Math.min(spaces(line), last.gap))); }
  }
  const parts = items.map(({ lines: own }) => { const box = /^\[([ xX])\] /.exec(own[0]); if (box) own[0] = (box[1] === ' ' ? '☐ ' : '☑ ') + own[0].slice(4); const inside = all(own, deep + 1); return h('li', {}, inside.length && inside[0].tagName === 'P' ? [...inside[0].childNodes, ...inside.slice(1)] : inside); });
  return h(isCounted ? 'ol' : 'ul', isCounted ? { start: parseInt(first[2], 10) } : {}, parts);
}

function block(own, deep) {
  if (own.kind === 'code') { const box = code(own.name); box.grow(own.text); return box.node; }
  if (own.kind === 'head') return h('h' + Math.min(5, own.level + 2), {}, inline(own.text));
  if (own.kind === 'rule') return h('hr');
  if (own.kind === 'text' || deep >= DEEP) return h('p', {}, inline(own.text ?? (own.lines ?? []).join('\n')));
  if (own.kind === 'quote') return h('blockquote', {}, all(own.lines, deep + 1));
  if (own.kind === 'list') return list(own.lines, deep);
  const side = at => { const mark = own.sides[at] ?? ''; return mark.endsWith(':') ? { style: 'text-align:' + (mark.startsWith(':') ? 'center' : 'end') } : {}; };
  return h('div', { class: 'scroll', tabindex: '0' }, h('table', {}, h('thead', {}, h('tr', {}, own.heads.map((cell, at) => h('th', side(at), inline(cell))))), h('tbody', {}, own.rows.map(row => h('tr', {}, own.heads.map((_, at) => h('td', side(at), inline(row[at] ?? ''))))))));
}
const all = (lines, deep = 0) => blocks(lines).map(own => block(own, deep));

/** The place where a text is written. `grow` takes the whole text again. All but the last two blocks are done and never touched again, so a long answer stays cheap. */
function paper() {
  const node = h('div', { class: 'paper' }); let from = 0, open = [];
  return { node, grow(text) {
    const lines = text.slice(from).split('\n'), own = blocks(lines);
    open = own.map((part, at) => {
      const raw = lines.slice(part.from, part.to).join('\n'), old = open[at];
      if (old && old.raw === raw && old.kind === part.kind) return old;
      if (old?.box && part.kind === 'code' && old.name === part.name && part.text.startsWith(old.text)) { old.box.grow(part.text); return Object.assign(old, { raw, text: part.text }); }
      const box = part.kind === 'code' ? code(part.name) : null; box?.grow(part.text);
      const fresh = { kind: part.kind, raw, name: part.name, text: part.text, box, node: box ? box.node : block(part, 0) };
      if (old) old.node.replaceWith(fresh.node); else node.append(fresh.node);
      return Object.assign(fresh);
    }).concat(open.slice(own.length).map(old => { old.node.remove(); return null; })).filter(Boolean);
    const done = Math.max(0, own.length - 2);
    if (done) { from += lines.slice(0, own[done].from).reduce((sum, line) => sum + line.length + 1, 0); open = open.slice(done); }
  } };
}
