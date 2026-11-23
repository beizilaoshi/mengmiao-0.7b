const t = await (await fetch("http://127.0.0.1:9333/json")).json();
const page = t.find(x => x.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
const send = (m, p) => ws.send(JSON.stringify({ id: m, method: p.method, params: p.params }));
ws.onopen = () => send(1, { method: "Runtime.evaluate", params: { expression: "document.body.innerText", returnByValue: true } });
ws.onmessage = (e) => {
  const d = JSON.parse(e.data);
  if (d.id === 1) { console.log(d.result?.result?.value ?? JSON.stringify(d).slice(0, 400)); ws.close(); }
};
