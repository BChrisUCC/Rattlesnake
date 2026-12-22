#!/usr/bin/env python3
"""features_page.py OUT.html: makes a page to search and filter from the tables of docs/FEATURES.md."""
import json
import re
import sys
from pathlib import Path

text = (Path(__file__).resolve().parent.parent / "docs/FEATURES.md").read_text()
rows, groups, area = [], [], ""
for line in text.splitlines():
    if found := re.match(r"## \d+\. (.*)", line):
        area = found[1]
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    if area and len(cells) == 6 and re.fullmatch(r"\d+\.\d+", cells[0]):
        rows.append([area] + cells)
    elif not area and len(cells) == 4 and cells[0].isdigit():
        groups.append(cells)
if not rows or not groups:
    sys.exit("docs/FEATURES.md has no tables")
date = re.search(r"As of (\d{4}-\d\d-\d\d)", text)[1]
data = json.dumps({"rows": rows, "groups": groups}).replace("<", "\\u003c")

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Inference engine features</title>
<meta name="claude:search" content="A searchable list of the features of AI inference engines, with the engines that have each one and whether Rattlesnake has it. Filter by state, area or group of work. Sky blue band with a bar of totals on top, then the order of work and the table. A feature matrix or checklist.">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Outfit:wght@600&display=swap">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#0b1726);--ink:light-dark(#10223a,#e8f1f8);--sky:light-dark(#4fb3e8,#14496b);--on:light-dark(#10223a,#fff);--line:light-dark(#c9d6e0,#2a3f55);--soft:light-dark(#52657a,#a5b8c9);--hot:#ff7a1a}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Inter,system-ui,sans-serif;overflow-x:clip}
header,main{padding:clamp(24px,4vw,48px) max(16px,calc(50vw - 620px))}
header{background:var(--sky);color:var(--on)}
h1,h2{font-family:Outfit,Inter,sans-serif;font-weight:600;line-height:1.08;margin:0 0 12px}
h1{font-size:clamp(32px,5vw,48px);max-width:20ch}h2{font-size:26px;margin-top:8px}
p{max-width:68ch;margin:0 0 16px}
.bar{display:flex;height:44px;margin:20px 0 10px}.bar i{display:block}
.sums{display:flex;flex-wrap:wrap;gap:6px 24px}.sums b{font:600 26px Outfit,sans-serif;margin-right:6px}
.dot{display:inline-block;width:12px;height:12px;margin-right:8px}
.Works{background:#10223a}.Partly{background:#5b7fa3}.Missing{background:var(--hot)}.Dropped{background:#b9c6d2}.Doesnt{background:#fff}
:root[data-theme=dark] .Works{background:#9fd8f7}@media(prefers-color-scheme:dark){:root:not([data-theme=light]) .Works{background:#9fd8f7}}
.Doesnt{outline:1px solid #7f93a6;outline-offset:-1px}
.groups{display:grid;gap:4px;margin:0 0 36px}
.groups button{display:grid;grid-template-columns:minmax(0,17em) minmax(0,1fr) 2.5em;gap:4px 14px;align-items:center;text-align:left;font:inherit;color:inherit;background:none;border:0;border-bottom:1px solid var(--line);padding:9px 6px;min-height:44px;cursor:pointer}
.groups button[aria-pressed=true]{background:color-mix(in srgb,var(--hot) 20%,transparent)}
.groups i{display:block;height:14px;background:var(--hot)}.groups small{grid-column:1/-1;color:var(--soft);font-size:14px}
.tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:0 0 12px}
input,select,.clear{font:16px Inter,sans-serif;min-height:44px;padding:8px 12px;color:inherit;background:var(--bg);border:1px solid var(--soft);border-radius:4px}
input{flex:1 1 220px}:focus-visible{outline:3px solid var(--hot);outline-offset:2px}
table{width:100%;border-collapse:collapse;font-size:15px}
th,td{text-align:left;vertical-align:top;padding:9px 12px 9px 0;border-bottom:1px solid var(--line)}
td:first-child{color:var(--soft)}td small{display:block;color:var(--soft);font-size:14px}
tr.area td{font:600 20px Outfit,sans-serif;color:var(--ink);padding-top:26px}
.state{white-space:nowrap}
@media(max-width:600px){thead{display:none}tr{display:block;padding:8px 0;border-bottom:1px solid var(--line)}td{display:inline;border:0;padding:0 8px 0 0}td.f,td.e{display:block}tr.area{border:0}.groups button{grid-template-columns:minmax(0,1fr) 2.5em}.groups i{grid-column:1/-1;order:3}}
</style></head><body>
<header><h1 id="head"></h1><p>From the descriptions of other engines, read on DATE and not tried out. An engine that isn't named in a row can still have the feature.</p>
<div class="bar" id="bar" aria-hidden="true"></div><div class="sums" id="sums"></div></header>
<main><h2>Proposed order of work</h2><p>Choose a group to see its features below.</p><div class="groups" id="groups"></div>
<h2>All features</h2>
<div class="tools"><input id="find" type="search" placeholder="Search a feature or an engine" aria-label="Search"><select id="state" aria-label="State"><option value="">Every state</option></select><select id="area" aria-label="Area"><option value="">Every area</option></select><button class="clear" id="clear">Show all</button><span id="count" role="status"></span></div>
<table id="list"><thead><tr><th>Nr.</th><th>Feature</th><th>Seen in</th><th>Rattlesnake</th></tr></thead><tbody id="body"></tbody></table></main>
<script>{
const D=DATA,$=i=>document.getElementById(i),S=['Works','Partly','Missing','Dropped',"Doesn't fit"],cls=s=>s[0]==='D'&&s[1]==='o'?'Doesnt':s;
const esc=s=>s.replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';').replace(/`([^`]*)`/g,'<code>$1</code>');
const n=s=>D.rows.filter(r=>r[4]===s).length;let group='';
$('head').textContent=`Rattlesnake has ${n('Works')} of ${D.rows.length} features, and ${n('Missing')+n('Partly')} more could be built`;
$('bar').innerHTML=S.map(s=>`<i class="${cls(s)}" style="width:${100*n(s)/D.rows.length}%"></i>`).join('');
$('sums').innerHTML=S.map(s=>`<span><i class="dot ${cls(s)}"></i><b>${n(s)}</b>${s}</span>`).join('');
const most=Math.max(...D.groups.map(g=>+g[2]));
$('groups').innerHTML=D.groups.map(g=>`<button data-g="${g[0]}" aria-pressed="false"><span>${g[0]}. ${esc(g[1])}</span><i style="width:${100*g[2]/most}%"></i><b>${g[2]}</b><small>${esc(g[3])}</small></button>`).join('');
$('state').innerHTML+=S.map(s=>`<option>${s}</option>`).join('');
$('area').innerHTML+=[...new Set(D.rows.map(r=>r[0]))].map(a=>`<option>${esc(a)}</option>`).join('');
const draw=()=>{const q=$('find').value.toLowerCase(),s=$('state').value,a=$('area').value;
const rows=D.rows.filter(r=>(!q||r.join(' ').toLowerCase().includes(q))&&(!s||r[4]===s)&&(!a||r[0]===a)&&(!group||r[5]===group));let last='';
$('body').innerHTML=rows.map(r=>{const top=r[0]===last?'':`<tr class="area"><td colspan="4">${esc(r[0])}</td></tr>`;last=r[0];
return top+`<tr><td>${r[1]}</td><td class="f">${esc(r[2])}${r[6]?`<small>${esc(r[6])}</small>`:''}</td><td class="e">${esc(r[3])}</td><td class="state"><i class="dot ${cls(r[4])}"></i>${r[4]}${r[5]?`<small>Group ${r[5]}</small>`:''}</td></tr>`}).join('');
$('count').textContent=rows.length+' shown';document.querySelectorAll('.groups button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.g===group))};
for(const i of['find','state','area'])$(i).addEventListener('input',draw);
$('groups').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;group=group===b.dataset.g?'':b.dataset.g;draw();if(group)$('find').scrollIntoView({block:'start'})});
$('clear').addEventListener('click',()=>{group='';for(const i of['find','state','area'])$(i).value='';draw()});draw();
}</script></body></html>
"""
Path(sys.argv[1]).write_text(PAGE.replace("DATE", date).replace("DATA", data))
print(len(rows), "features")
