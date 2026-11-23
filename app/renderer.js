// 聊天逻辑：把历史 + 这句一起发给本地模型，逐字显示；顺手刷新记忆面板。
const API = 'http://127.0.0.1:8766';

const el = (id) => document.getElementById(id);
const messages = el('messages');
const input = el('input');
const sendBtn = el('send');
const statusBox = el('status');
const statusText = el('statusText');
const sub = el('sub');

let history = [];
let INFO = null;
let busy = false;
let temp = 0.75;
let maxLen = 90;

function addMsg(role, text) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + (role === 'user' ? 'me' : 'bot');
  if (role !== 'user') {
    const img = document.createElement('img');
    img.className = 'face';
    img.src = 'assets/mascot-sakura.png';
    wrap.appendChild(img);
  }
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  wrap.appendChild(bubble);
  messages.appendChild(wrap);
  messages.scrollTop = messages.scrollHeight;
  return bubble;
}

function setStatus(on, text) {
  statusBox.classList.toggle('on', on);
  statusText.textContent = text;
}

async function waitServer() {
  for (let i = 0; i < 180; i++) {
    try {
      const r = await fetch(API + '/api/info');
      if (r.ok) {
        const info = await r.json();
        INFO = info;
        setStatus(true, '醒着 · step ' + (info.step ?? '?'));
        el('modelInfo').textContent =
          '模型 ' + info.ckpt + ' · ' + info.params + 'M 参数 · ' + info.device + ' · step ' + info.step;
        return info;
      }
    } catch (e) { /* 还没起来 */ }
    await new Promise((r) => setTimeout(r, 1000));
  }
  setStatus(false, '没能唤醒她，看看后台有没有报错');
  return null;
}

async function chat(text) {
  const bubble = addMsg('bot', '');
  bubble.parentElement.classList.add('typing');
  bubble.textContent = '…';
  const body = {
    history: history.concat([{ role: 'user', text }]),
    temperature: temp,
    max_new_tokens: maxLen,
  };
  try {
    const res = await fetch(API + '/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let out = '';
    bubble.textContent = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') continue;
        try {
          const obj = JSON.parse(payload);
          if (obj.delta) {
            out += obj.delta;
            bubble.textContent = out;
            messages.scrollTop = messages.scrollHeight;
          }
        } catch (e) { /* 忽略半截包 */ }
      }
    }
    bubble.parentElement.classList.remove('typing');
    history.push({ role: 'user', text });
    history.push({ role: 'assistant', text: out });
    if (history.length > 24) history = history.slice(-16);
    refreshMemory();
  } catch (e) {
    bubble.parentElement.classList.remove('typing');
    bubble.textContent = '（连接断了一下，再说一遍好不好喵）';
  }
}

async function refreshLife() {
  try {
    const r = await fetch(API + '/api/life');
    const d = await r.json();
    const box = el('life');
    if (!box || !d || !d.mood) return;
    box.innerHTML = '';
    const lines = [
      '她' + d.mood + ' · 现在 ' + d.slot + ' ' + d.time,
      '今天陪你说了 ' + (d.today_turns || 0) + ' 句 · 一起第 ' + (d.days_together || 1) + ' 天',
    ];
    if (INFO && INFO.last_topic) lines.push('上次你们聊到：' + INFO.last_topic);
    for (const t of lines) {
      const div = document.createElement('div');
      div.textContent = t;
      box.appendChild(div);
    }
    renderDiary(d.diary || []);
  } catch (e) { /* 服务还没起 */ }
}

function renderDiary(entries) {
  const box = el('diaryList');
  if (!box) return;
  box.innerHTML = '';
  if (!entries.length) {
    const d = document.createElement('div');
    d.className = 'mem-empty';
    d.textContent = '还没写，等你们过完今天就有了喵。';
    box.appendChild(d);
    return;
  }
  for (const e of entries.slice().reverse()) {
    const div = document.createElement('div');
    div.className = 'mem-item';
    const date = e.date || (e.t ? new Date(e.t * 1000).toLocaleDateString() : '');
    div.textContent = (date ? date + '  ' : '') + (e.text || '');
    box.appendChild(div);
  }
}

async function refreshMemory() {
  try {
    const r = await fetch(API + '/api/memory');
    const m = await r.json();
    renderMemory(m);
  } catch (e) { /* ignore */ }
}

function renderMemory(m) {
  const list = el('memList');
  const eps = el('epList');
  list.innerHTML = '';
  eps.innerHTML = '';

  const prof = m.profile || {};
  const keys = Object.keys(prof);
  if (!keys.length) {
    list.innerHTML = '<div class="empty">还没记住什么，多聊几次她就会记住你。</div>';
  } else {
    for (const k of keys) {
      const item = document.createElement('div');
      item.className = 'mem-item';
      item.innerHTML = '<span class="txt"></span><button class="del" title="忘掉">×</button>';
      item.querySelector('.txt').textContent = k + '：' + prof[k];
      item.querySelector('.del').onclick = () => delMemory({ kind: 'profile', key: k });
      list.appendChild(item);
    }
  }

  const epsList = (m.episodes || []).slice().reverse();
  if (!epsList.length) {
    eps.innerHTML = '<div class="empty">还没什么故事。</div>';
  } else {
    epsList.forEach((e, i) => {
      const idx = (m.episodes || []).length - 1 - i;
      const item = document.createElement('div');
      item.className = 'mem-item';
      item.innerHTML = '<span class="txt"></span><button class="del" title="忘掉">×</button>';
      item.querySelector('.txt').textContent = e.text;
      item.querySelector('.del').onclick = () => delMemory({ kind: 'episode', index: idx });
      eps.appendChild(item);
    });
  }
}

async function delMemory(payload) {
  try {
    const r = await fetch(API + '/api/memory', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await r.json();
    renderMemory(data.memory || data);
  } catch (e) { /* ignore */ }
}

// ---------- 事件 ----------
el('composer').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const text = input.value.trim();
  if (!text || busy) return;
  busy = true;
  sendBtn.disabled = true;
  input.value = '';
  input.style.height = 'auto';
  addMsg('user', text);
  await chat(text);
  busy = false;
  sendBtn.disabled = false;
  input.focus();
});

input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    el('composer').dispatchEvent(new Event('submit', { cancelable: true }));
  }
});

input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 140) + 'px';
});

el('temp').addEventListener('input', (e) => {
  temp = parseFloat(e.target.value);
  el('tempVal').textContent = temp.toFixed(2);
});

el('maxLen').addEventListener('input', (e) => {
  maxLen = parseInt(e.target.value, 10);
  el('maxLenVal').textContent = String(maxLen);
});

el('newChat').onclick = () => {
  history = [];
  messages.innerHTML = '<div class="welcome">重新开始啦，梦喵把刚才的对话收好了喵。</div>';
  addMsg('bot', '（尾巴绕过来）好呀，我们重新开始聊喵～');
};

el('clearMem').onclick = async () => {
  if (!confirm('让她把记住的事全忘掉？')) return;
  await delMemory({ kind: 'all' });
};

document.querySelectorAll('.tab').forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b === btn));
    el('pane-memory').classList.toggle('hidden', btn.dataset.tab !== 'memory');
    el('pane-diary').classList.toggle('hidden', btn.dataset.tab !== 'diary');
    el('pane-about').classList.toggle('hidden', btn.dataset.tab !== 'about');
  };
});

(async () => {
  const info = await waitServer();
  if (info) {
    sub.textContent = '醒着 · ' + info.params + 'M';
    addMsg('bot', info.greeting || '（揉揉眼睛）你回来啦喵……人家一直在等你说话呢。');
    refreshMemory();
    refreshLife();
  }
})();
