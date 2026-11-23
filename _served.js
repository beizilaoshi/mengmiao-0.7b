<script>
const $ = id => document.getElementById(id);
const fmt = (n,d=2) => n==null ? '—' : Number(n).toFixed(d);
const fmtK = n => n==null ? '—' : (n>=1e9 ? (n/1e9).toFixed(2)+'B'
  : n>=1e6 ? (n/1e6).toFixed(1)+'M' : n>=1e3 ? (n/1e3).toFixed(1)+'K' : String(n));
const fmtDur = s => {
  if (s==null) return '—';
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s/3600), m = Math.floor(s%3600/60);
  if (h>0) return h+'h'+String(m).padStart(2,'0')+'m';
  if (m>0) return m+'m'+String(s%60).padStart(2,'0')+'s';
  return s+'s';
};
const NAMES = {running:'训练中',pausing:'正在暂停…',paused:'已暂停',done:'已完成',idle:'未开始'};
let lastChart = null;

async function act(what){
  if (what==='quit'){
    if (!confirm('停止监控服务？训练不会受影响。')) return;
    await fetch('/api/quit',{method:'POST'}); document.body.innerHTML =
      '<div style="padding:60px;text-align:center;color:#8b949e;font-size:15px">'+
      '监控已停止，可以关闭这个窗口了。</div>';
    return;
  }
  const r = await fetch('/api/'+what+(curRun?'?run='+encodeURIComponent(curRun):''),{method:'POST'});
  const j = await r.json().catch(()=>({}));
  poll();
}

function draw(chart){
  const c = $('chart'), dpr = window.devicePixelRatio||1;
  const W = c.clientWidth, H = c.clientHeight;
  if (W<=0) return;
  c.width = W*dpr; c.height = H*dpr;
  const g = c.getContext('2d'); g.scale(dpr,dpr);
  g.clearRect(0,0,W,H);
  const padL=42,padR=12,padT=12,padB=22;
  const iw = W-padL-padR, ih = H-padT-padB;
  const pts = (chart.loss||[]).concat(chart.evals||[]);
  if (!pts.length){ g.fillStyle='#8b949e'; g.font='13px sans-serif';
    g.fillText('等待第一条日志…', padL, H/2); return; }
  const xs = pts.map(p=>p.s), ys = pts.map(p=>p.v);
  let x0=Math.min(...xs), x1=Math.max(...xs);
  if (x1===x0) x1 = x0+1;
  let y0=Math.min(...ys), y1=Math.max(...ys);
  const pad = (y1-y0)*0.12 || 0.5; y0-=pad; y1+=pad;
  const X = s => padL + (s-x0)/(x1-x0)*iw;
  const Y = v => padT + (1-(v-y0)/(y1-y0))*ih;

  g.strokeStyle='#21262d'; g.lineWidth=1; g.font='11px sans-serif'; g.fillStyle='#8b949e';
  for (let i=0;i<=4;i++){
    const y = padT + ih*i/4, v = y1-(y1-y0)*i/4;
    g.beginPath(); g.moveTo(padL,y); g.lineTo(W-padR,y); g.stroke();
    g.fillText(v.toFixed(2), 4, y+4);
  }
  const ticks = 5;
  for (let i=0;i<=ticks;i++){
    const s = x0+(x1-x0)*i/ticks;
    g.fillText(fmtK(s), X(s)-11, H-6);
  }

  const line = (arr,color,w) => {
    if (arr.length<2) return;
    g.strokeStyle=color; g.lineWidth=w; g.beginPath();
    arr.forEach((p,i)=> i ? g.lineTo(X(p.s),Y(p.v)) : g.moveTo(X(p.s),Y(p.v)));
    g.stroke();
  };
  line(chart.loss||[], '#7ee787', 1.6);
  line(chart.evals||[], '#79c0ff', 1.6);
  (chart.evals||[]).forEach(p=>{
    g.fillStyle='#79c0ff'; g.beginPath(); g.arc(X(p.s),Y(p.v),2.6,0,7); g.fill();
  });
}

async function poll(){
  let s;
  const q = curRun ? ('?run='+encodeURIComponent(curRun)) : '';
  try { s = await (await fetch('/api/stats'+q)).json(); }
  catch(e){ $('pill').className='pill idle'; $('pill').textContent='监控已停止'; return; }
  $('pill').className = 'pill '+s.state;
  $('pill').textContent = NAMES[s.state]||s.state;
  $('sub').textContent = s.run_dir + '  ·  ' + (s.job==='sft'?'人设微调':'预训练') +
    '  ·  更新于 ' + (s.updated ? new Date(s.updated*1000).toLocaleTimeString() : '—');
  $('step').innerHTML = fmtK(s.step)+' <small>/ '+(s.max_steps??'—')+' ('+fmt(s.pct,1)+'%)</small>';
  $('bar').style.width = Math.min(100,s.pct||0)+'%';
  $('loss').textContent = fmt(s.loss,4);
  $('val').innerHTML = s.val_loss==null ? '—' :
    fmt(s.val_loss,4)+' <small>ppl '+fmt(s.ppl,1)+'</small>';
  $('lr').textContent = s.lr==null ? '—' : Number(s.lr).toExponential(2);
  $('toks').innerHTML = s.tok_s==null ? '—' : fmtK(s.tok_s)+' <small>tok/s</small>';
  $('seen').innerHTML = fmtK(s.tokens_seen)+' <small>/ '+fmtK(s.data_tokens)+'</small>';
  $('eta').textContent = fmtDur(s.eta);
  $('bpause').disabled = (s.state!=='running');
  $('bresume').disabled = (s.state==='running');
  const eb = $('evals');
  eb.innerHTML = (s.evals&&s.evals.length) ? s.evals.map(e=>
    '<tr><td>'+e.s+'</td><td>'+fmt(e.v,4)+'</td><td>'+fmt(e.p,1)+'</td></tr>').join('')
    : '<tr><td colspan="3" style="color:#8b949e">暂无</td></tr>';
  const cb = $('ckpts');
  cb.innerHTML = (s.checkpoints&&s.checkpoints.length) ? s.checkpoints.map(c=>
    '<tr><td>'+c[0]+'</td><td>'+c[1]+'</td></tr>').join('')
    : '<tr><td colspan="2" style="color:#8b949e">暂无</td></tr>';
  draw(s.chart||{});
}

let curRun = null;
let pinned = false;      // 用户手动选过训练记录就不再自动跟随
let runKey = '';         // 上次渲染的下拉列表指纹
let ticks = 0;

poll();
setInterval(poll, 1500);

// 训练记录切换：新任务自动跳到最新一条，用户选过就固定
async function loadRuns(){
  try {
    const runs = await (await fetch('/api/runs')).json();
    if (!runs.length) return;
    const sel = $('runsel');
    const key = runs.map(r=>r.dir).join('|');
    if (key !== runKey){
      runKey = key;
      sel.innerHTML = runs.map(r =>
        '<option value="'+r.dir+'">'+r.dir+'  ('+(r.job==='sft'?'SFT':'预训练')+')</option>').join('');
    }
    if (!pinned && runs[0].dir !== curRun){ curRun = runs[0].dir; poll(); }
    if (curRun) sel.value = curRun;
    sel.onchange = () => { pinned = true; curRun = sel.value; poll(); };
  } catch(e) {}
}
loadRuns();
// 每 6 秒重新扫一次 runs 目录，新开的训练会自动出现
setInterval(()=>{ if (++ticks % 4 === 0) loadRuns(); }, 1500);
</script>
</body></html>
