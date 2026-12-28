// ---- the chats. They are kept in this browser only (IndexedDB), and those that are temporary nowhere.
// A chat: id, title, temp, made, changed, msgs, set (what the user changed for it), used (tokens), pending (an answer that the server still writes).
// A message: { me, text, files } or { text, thought, secs, stat, why, error, when }. A file: { name, text } or { name, blob }.
let CHATS = [];
const FIELDS = ['id', 'title', 'made', 'changed', 'msgs', 'set', 'used', 'pending'];
const store = new Promise(done => {
  try {
    const own = indexedDB.open('rattlesnake', 1);
    own.onupgradeneeded = () => own.result.createObjectStore('chats', { keyPath: 'id' });
    own.onsuccess = () => { own.result.onversionchange = () => own.result.close(); done(own.result); };
    own.onerror = () => done(null);
  } catch { done(null); }
});
/** Runs one step in the store. Null if the browser has none. */
async function inStore(mode, step) {
  const own = await store; if (!own) return null;
  return new Promise((done, failed) => {
    const work = own.transaction('chats', mode), asked = step(work.objectStore('chats'));
    work.oncomplete = () => done(asked?.result); work.onerror = work.onabort = () => failed(work.error);
  });
}
// Other tabs of this page hear what changed.
const others = 'BroadcastChannel' in window ? new BroadcastChannel('rattlesnake') : null;
let hasStore = true;
async function keep(chat) {
  if (chat.temp || !chat.msgs.length || !CHATS.includes(chat)) return;
  try {
    if (await inStore('readwrite', own => own.put(Object.fromEntries(FIELDS.map(name => [name, chat[name]])))) === null) { hasStore = false; return; }
    others?.postMessage({ changed: chat.id });
  } catch { toast('This browser could not store the chat. It may have no room left.'); }
}
async function forget(chat) { try { await inStore('readwrite', own => own.delete(chat.id)); } catch { toast('This browser could not delete the chat'); } others?.postMessage({ gone: chat.id }); }
async function readChats() {
  let all = null; try { all = await inStore('readonly', own => own.getAll()); } catch { /* As without a store. */ }
  hasStore = !!all; CHATS = (all ?? []).filter(own => Array.isArray(own.msgs)).sort((a, b) => b.changed - a.changed);
}
/** The chat as it is in the store now. */
const stored = async id => { try { return await inStore('readonly', own => own.get(id)) ?? null; } catch { return null; } };

const fresh = temp => ({ id: crypto.randomUUID(), title: temp ? 'Temporary chat' : 'New chat', temp: !!temp, made: Date.now(), changed: Date.now(), msgs: [], set: {}, used: null, pending: null });
const nowChat = () => CHATS.find(own => own.id === S.chat);
