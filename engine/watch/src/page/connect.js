// ---- connecting apps. The texts are those of `setup` (engine/aids/src/setup.rt), with this server's address and model, and tools/check_page.py compares them.
const KEYNAME = 'RATTLENODE_API_KEY';
const sh = (value) => /^[A-Za-z0-9._\/:@-]+$/.test(value) ? value : `'${String(value).replace(/'/g, "'\\''")}'`;
/** What `setup` prints for a program. `most` is the longest text, if it is known. No text ever has the key itself. */
const SETUP = {
  'claude-code': (root, name, hasKey, most) => `# In the shell before \`claude\`, or as "env" in ~/.claude/settings.json (there write the key itself).
export ANTHROPIC_BASE_URL=${sh(root)}
export ANTHROPIC_AUTH_TOKEN=${hasKey ? `"$${KEYNAME}"` : 'none'}
${['ANTHROPIC_MODEL', 'ANTHROPIC_DEFAULT_OPUS_MODEL', 'ANTHROPIC_DEFAULT_SONNET_MODEL', 'ANTHROPIC_DEFAULT_HAIKU_MODEL', 'CLAUDE_CODE_SUBAGENT_MODEL'].map(own => `export ${own}=${sh(name)}\n`).join('')}export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
# Leaves out fields that only Anthropic's own service takes.
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
# Leaves out a line at the start of the prompt that differs between chats, so that a new chat needn't read the system prompt again.
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
${most ? `# The server's longest text. Without this, a text of 1,000,000 tokens is assumed, and long chats fail instead of being shortened.
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=${most}
${most >= 100000 ? `export CLAUDE_CODE_AUTO_COMPACT_WINDOW=${most}\n` : ''}` : `# Set these to the server's --ctx-size.
# export CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144
# export CLAUDE_CODE_AUTO_COMPACT_WINDOW=262144
`}`,
  codex: (root, name, hasKey, most) => `# ~/.codex/config.toml. The first lines belong above the first [table] of the file.
model = "${name}"
model_provider = "rattlenode"
${most ? `model_context_window = ${most}\n` : '# Set this to the server\'s --ctx-size.\n# model_context_window = 262144\n'}# The server only takes tools of the type \`function\`.
web_search = "disabled"

[model_providers.rattlenode]
name = "Rattlesnake"
base_url = "${root}/v1"
wire_api = "responses"
# A long text takes a while before the first word.
stream_idle_timeout_ms = 1800000
${hasKey ? `env_key = "${KEYNAME}"\n` : ''}`,
  // `setup` also names the address of the form's description, which this page doesn't have, since it names no address but its own.
  opencode: (root, name, hasKey, most) => `// ~/.config/opencode/opencode.json, or opencode.json in a project. This is the form of version 1, which version 2 also reads.
{
  "model": "rattlenode/${name}",
  "provider": {
    "rattlenode": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Rattlesnake",
      "options": {
        "baseURL": "${root}/v1"${hasKey ? `,\n        "apiKey": "{env:${KEYNAME}}"` : ''}
      },
      "models": {
        "${name}": {${most ? ` "limit": { "context": ${most}, "output": ${Math.min(Math.floor(most / 4), 32000)} } ` : ''}}
      }
    }
  }
}
`,
  continue: (root, name, hasKey) => `${hasKey ? `# The key goes into ~/.continue/.env as ${KEYNAME}=...\n` : ''}# ~/.continue/config.yaml
name: Rattlesnake
version: 0.0.1
schema: v1
models:
  - name: Rattlesnake
    provider: openai
    model: "${name}"
    apiBase: ${root}/v1
    apiKey: ${hasKey ? `\${{ secrets.${KEYNAME} }}` : 'none'}
    roles:
      - chat
      - edit
      - apply
    capabilities:
      - tool_use
`,
  aider: (root, name, hasKey) => `# In the shell, in the project's folder.
export OPENAI_API_BASE=${root}/v1
export OPENAI_API_KEY=${hasKey ? `"$${KEYNAME}"` : 'none'}
aider --model openai/${name}
`,
  cline: (root, name, hasKey, most) => `In the editor, Cline's settings:
  API Provider  OpenAI Compatible
  Base URL      ${root}/v1
  API Key       ${hasKey ? `the key in ${KEYNAME}` : 'none (any text)'}
  Model ID      ${name}
  Under Model Configuration, set the context window to ${most ?? 'the server\'s --ctx-size'}.

The command line version:
  cline auth -p openai -k ${hasKey ? `"$${KEYNAME}"` : 'none'} -m ${name} -b ${root}/v1
`,
  openai: (root, name, hasKey) => `# Python with the package \`openai\`.
import os
from openai import OpenAI

client = OpenAI(base_url="${root}/v1", api_key=${hasKey ? `os.environ["${KEYNAME}"]` : '"none"'})
answer = client.chat.completions.create(model="${name}", messages=[{"role": "user", "content": "Hello"}])
print(answer.choices[0].message.content)

# Or without a package:
# curl ${root}/v1/chat/completions${hasKey ? ` -H "Authorization: Bearer $${KEYNAME}"` : ''} -H 'Content-Type: application/json' \\
#   -d '{"model": "${name}", "messages": [{"role": "user", "content": "Hello"}]}'
`,
};
const address1 = root => root + '/v1', keyStep = hasKey => hasKey ? 'As the key, enter one that the server was started with.' : 'Leave the key empty.';
// For each app: its name, what it is, the steps, the text to copy, and the form in which it asks.
const APPS = {
  unsloth: ['Unsloth Studio', 'Chat, files and web search', hasKey => ['Open Settings, then Connections, then Add Provider.', 'Choose llama.cpp as the type.', 'Paste the address below and pick the model from the list.', ...(hasKey ? [keyStep(true)] : []), 'Don\'t load a model in Unsloth itself at the same time, since it needs the same cards.'], address1, 'chat'],
  'claude-code': ['Claude Code', 'Coding in the terminal', () => ['Paste this into the terminal in which you then start claude.'], SETUP['claude-code'], 'messages'],
  webui: ['Open WebUI', 'Chat page with accounts', hasKey => ['Open the admin\'s Settings, then Connections, and add an OpenAI-compatible connection.', 'Paste the address below. ' + keyStep(hasKey), 'In Docker on Linux, start the container with --network host. Otherwise it can\'t reach this computer.'], address1, 'chat'],
  zed: ['Zed', 'Editor', hasKey => ['Add this to Zed\'s settings.json.', ...(hasKey ? ['Enter the key in the settings of the provider llama.cpp.'] : [])], root => `{\n  "language_models": {\n    "llama.cpp": { "api_url": "${root}" }\n  }\n}`, 'chat'],
  jan: ['Jan', 'Chat app', hasKey => ['Jan names itself as a web page, and the server only lets in pages of this computer. So the server has to be started with --allow-origin tauri://localhost.', 'In Jan, add a model provider with the address below. ' + (hasKey ? keyStep(true) : 'Any text will do as the key.')], address1, 'chat'],
  codex: ['Codex', 'Coding in the terminal', () => ['Put this into Codex\' settings file.'], SETUP.codex, 'responses'],
  opencode: ['opencode', 'Coding in the terminal', () => ['Put this into opencode\'s settings file.'], SETUP.opencode, 'chat'],
  continue: ['Continue', 'In VS Code and JetBrains', () => ['Put this into Continue\'s settings file.'], SETUP.continue, 'chat'],
  aider: ['Aider', 'Coding in the terminal', () => ['Paste this into a terminal.'], SETUP.aider, 'chat'],
  cline: ['Cline', 'In VS Code, and in the terminal', () => ['Enter this in Cline\'s settings.'], SETUP.cline, 'chat'],
  openai: ['Your own program', 'Python, or anything that speaks OpenAI\'s form', () => ['Install the package openai, then:'], SETUP.openai, 'chat'],
};
const TRIES = {
  chat: name => ['/v1/chat/completions', { messages: [{ role: 'user', content: 'Say hello.' }], max_tokens: 8, model: name }, own => own.usage?.completion_tokens],
  messages: name => ['/v1/messages', { messages: [{ role: 'user', content: 'Say hello.' }], max_tokens: 8, model: name }, own => own.usage?.output_tokens],
  responses: name => ['/v1/responses', { input: 'Say hello.', max_output_tokens: 8, store: false, model: name }, own => own.usage?.output_tokens],
};
let tried = { app: null, text: '', isBusy: false, isBad: false };
/** Asks the server one short, real question, in the form that the app speaks. */
async function test(app) {
  const mine = tried = { app, text: 'The server is asked. This waits if another answer is being written.', isBusy: true, isBad: false }; showConnect();
  const [path, body, written] = TRIES[APPS[app][4]](model() ?? undefined), begun = performance.now();
  try {
    const own = written(await get(path, { method: 'POST', body })); if (!Number.isFinite(own)) throw new Fault(200, 'The answer had no numbers');
    mine.text = `It works. The server answered a short question in this app's form after ${n((performance.now() - begun) / 1e3, 1)} s. Whether the app itself is set up right, only a question there can show.`;
  } catch (error) { mine.text = plainly(error); mine.isBad = true; }
  mine.isBusy = false; if (S.view === 'connect') showConnect();
}
function showConnect() {
  top(h('span', { class: 'soft hidephone title' }, 'Only programs on this computer can connect'));
  const name = model() ?? 'default', root = location.origin, [title, , steps, text, ] = APPS[S.app], own = text(root, name, S.hasKey, context()), old = document.activeElement?.id, place = $('body').querySelector('.page')?.scrollTop ?? 0;
  const cell = (label, value, copies = true) => h('div', {}, h('div', { class: 'soft small' }, label), h('code', {}, value), copies && btn('Copy', () => copy(value), 'btn plain', { 'aria-label': 'Copy the ' + label.toLowerCase() }));
  $('body').replaceChildren(h('div', { class: 'page' }, h('div', { class: 'in' }, h('h1', {}, 'Connect an app'),
    h('div', { class: 'box where' }, cell('Address', root + '/v1'), cell('Model', name), S.hasKey ? h('div', { class: 'key-note' }, h('div', { class: 'soft small' }, 'Key'), 'Needed: one of those that the server was started with. It is never shown here.', h('div', { class: 'soft small' }, `The texts below take it from ${KEYNAME}.`)) : cell('Key', 'none needed', false)),
    h('div', { class: 'two' }, h('div', { class: 'apps' }, Object.entries(APPS).map(([app, [title, note]]) => h('button', { type: 'button', id: 'app-' + app, class: app === S.app && 'on', 'aria-pressed': String(app === S.app), onclick: () => { S.app = app; showConnect(); $('steps').scrollIntoView({ block: 'nearest' }); } }, h('b', {}, title), h('div', { class: 'soft small' }, note)))),
      h('section', { class: 'box', id: 'steps', 'aria-label': title }, h('div', { class: 'name' }, title), h('ol', {}, steps(S.hasKey).map(step => h('li', {}, step))), h('div', { class: 'code' }, h('header', {}, h('span', {}, 'With your address and model'), btn('Copy', () => copy(own), 'btn plain')), h('pre', { tabindex: '0' }, own)),
        h('div', { class: 'try' }, btn(tried.isBusy ? 'Testing' : 'Test the server', () => test(S.app), 'btn go', { id: 'try', disabled: tried.isBusy }), h('span', { class: 'small', role: 'status', style: tried.isBad && tried.app === S.app && 'color:var(--bad)' }, tried.app === S.app ? tried.text : '')))))));
  $('body').querySelector('.page').scrollTop = place; if (old?.startsWith('app-') || old === 'try') $(old)?.focus({ preventScroll: true });
}
