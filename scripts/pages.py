"""Makes listening pages: one HTML file with the audio inside, opens in any browser."""
import base64
import io
import json
from pathlib import Path

import soundfile as sf

from common import load_audio


def audio_data(path):
    x, sr = load_audio(path)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
    return "data:audio/flac;base64," + base64.b64encode(buf.getvalue()).decode()


def write_page(path, title, help_text, mode, items):
    """mode: 'check' (good/bad), 'score' (1 to 5) or 'ab' (which is better).

    items: dicts with id, text, lang, audio (list of [label, file]) and, for 'ab', new ('A' or 'B').
    """
    data = [dict(i, audio=[[label, audio_data(f)] for label, f in i["audio"]]) for i in items]
    payload = json.dumps({"title": title, "help": help_text, "mode": mode, "items": data}, ensure_ascii=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(HTML.replace("__DATA__", payload.replace("</", "<\\/")), encoding="utf-8")


HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Listening page</title><style>
body{font:16px/1.5 system-ui,"Nirmala UI",sans-serif;max-width:760px;margin:24px auto;padding:0 16px;color:#1d2433;background:#f6f7f9}
h1{font-size:22px;margin:0 0 4px}.card{background:#fff;border:1px solid #dde1e8;border-radius:10px;padding:14px 16px;margin:14px 0}
.card.done{border-color:#2f855a}.text{font-size:19px;margin:6px 0 10px}.row{display:flex;align-items:center;gap:10px;margin:6px 0;flex-wrap:wrap}
.row>span{min-width:110px;color:#566074;font-size:14px}audio{height:36px;flex:1;min-width:220px}
button{font:inherit;padding:6px 14px;border:1px solid #c3cad6;border-radius:8px;background:#fff;cursor:pointer}
button:focus-visible{outline:3px solid #90b4f0}button.on{background:#1f4fa3;color:#fff;border-color:#1f4fa3}
#result{position:sticky;bottom:0;background:#fff;border:1px solid #c3cad6;border-radius:10px;padding:12px 16px;white-space:pre-line}
</style></head><body><h1 id="title"></h1><p id="help"></p><div id="list"></div>
<div id="result" aria-live="polite"></div><p><button id="save">Download results (CSV)</button></p>
<script>
const D=__DATA__,A={},$=i=>document.getElementById(i);
$('title').textContent=D.title;$('help').textContent=D.help;
const asks=D.mode==='check'?[['verdict',['good','bad']]]:D.mode==='ab'?[['better',['A','same','B']]]:
 [['similarity',[1,2,3,4,5]],['naturalness',[1,2,3,4,5]],['pronunciation',[1,2,3,4,5]]];
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e}
D.items.forEach((it,n)=>{const c=el('div','card');c.append(el('b','',(n+1)+' of '+D.items.length),el('div','text',it.text));
 it.audio.forEach(([l,s])=>{const r=el('div','row'),a=el('audio');a.controls=true;a.preload='none';a.src=s;r.append(el('span','',l),a);c.append(r)});
 asks.forEach(([q,opts])=>{const r=el('div','row');r.append(el('span','',q));
  opts.forEach(o=>{const b=el('button','',o);b.onclick=()=>{(A[it.id]??={})[q]=o;[...r.querySelectorAll('button')].forEach(x=>x.classList.toggle('on',x===b));
   c.classList.toggle('done',Object.keys(A[it.id]).length===asks.length);show()};r.append(b)});c.append(r)});$('list').append(c)});
const done=()=>D.items.filter(i=>A[i.id]&&Object.keys(A[i.id]).length===asks.length);
function show(){const d=done();let s='Done: '+d.length+' of '+D.items.length;
 if(D.mode==='check'){const bad=d.filter(i=>A[i.id].verdict==='bad').length;s+='\\nBad clips: '+bad;
  if(d.length===D.items.length)s+=bad<=3?'\\nResult: data is ready for training.':'\\nResult: make the limits stricter in config.yaml and clean again.'}
 if(D.mode==='score')['hindi','hinglish'].forEach(l=>{const g=d.filter(i=>i.lang===l);if(g.length)s+='\\n'+l+': '+asks.map(([q])=>q+' '+(g.reduce((t,i)=>t+A[i.id][q],0)/g.length).toFixed(2)).join(', ')});
 if(D.mode==='ab'&&d.length===D.items.length){let w=0,o=0,e=0;d.forEach(i=>{const b=A[i.id].better;b==='same'?e++:b===i.new?w++:o++});
  s+='\\nNew model better: '+w+', old model better: '+o+', same: '+e}
 $('result').textContent=s}
$('save').onclick=()=>{const q=asks.map(a=>a[0]),rows=[['id','lang',...q,...(D.mode==='ab'?['new_model_was']:[])]];
 D.items.forEach(i=>rows.push([i.id,i.lang||'',...q.map(k=>A[i.id]?.[k]??''),...(D.mode==='ab'?[i.new]:[])]));
 const a=el('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\\n')],{type:'text/csv'}));a.download='listening_results.csv';a.click()};
show();
</script></body></html>"""
