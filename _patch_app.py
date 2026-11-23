import io, re
p = "app/index.html"
s = io.open(p, encoding="utf-8").read()
if 'id="life"' not in s:
    s = s.replace(
        '<div class="status" id="status"><span class="dot"></span><span id="statusText">正在唤醒梦喵…</span></div>',
        '<div class="status" id="status"><span class="dot"></span><span id="statusText">正在唤醒梦喵…</span></div>\n'
        '        <div class="life" id="life"></div>',
        1)
io.open(p, "w", encoding="utf-8").write(s)

p = "app/renderer.js"
s = io.open(p, encoding="utf-8").read()
if "refreshLife" not in s:
    s = s.replace("async function refreshMemory()", '''async function refreshLife() {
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
    for (const t of lines) {
      const div = document.createElement('div');
      div.textContent = t;
      box.appendChild(div);
    }
  } catch (e) { /* 服务还没起 */ }
}

async function refreshMemory()''', 1)
    s = s.replace("  refreshMemory();\n  const greeting", "  refreshMemory();\n  refreshLife();\n  const greeting", 1)
io.open(p, "w", encoding="utf-8").write(s)
print("ok")
