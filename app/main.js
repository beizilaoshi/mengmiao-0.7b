// 筑梦喵 · 桌面聊天壳：唤起本地模型服务，再开一个只有对话和记忆的窗口。
const { app, BrowserWindow, shell } = require('electron');
const path = require('path');
const { spawn } = require('child_process');
const http = require('http');

const ROOT = path.resolve(__dirname, '..');
const PY = path.join(ROOT, '.venv', 'Scripts', 'python.exe');
const PORT = 8766;
const CKPT = process.env.MENGMIAO_CKPT || 'runs/scratch700e_sft/best.pt';
const BASE = process.env.MENGMIAO_BASE || 'models/qwen2.5-1.5b-instruct';
const ADAPTER = process.env.MENGMIAO_ADAPTER || 'runs/qwen15b_lora1';
const USE_QWEN = process.env.MENGMIAO_QWEN === '1';

let serverProc = null;
let win = null;

function probe() {
  return new Promise((resolve) => {
    const req = http.get({ host: '127.0.0.1', port: PORT, path: '/api/info', timeout: 1200 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
  });
}

async function ensureServer() {
  if (await probe()) return;
  const args = [
    '-m', 'mengmiao.webchat', '--port', String(PORT), '--no-browser',
  ];
  if (USE_QWEN) {
    args.push('--qwen', BASE, '--adapter', ADAPTER);
  } else {
    args.push('--ckpt', CKPT);
  }
  serverProc = spawn(PY, args, {
    cwd: ROOT,
    windowsHide: true,
    stdio: 'ignore',
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  });
  for (let i = 0; i < 120; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    if (await probe()) return;
  }
}

function createWindow() {
  win = new BrowserWindow({
    width: 1060,
    height: 760,
    minWidth: 780,
    minHeight: 560,
    title: '筑梦喵',
    backgroundColor: '#fdf3f6',
    autoHideMenuBar: true,
    webPreferences: { contextIsolation: true, nodeIntegration: false },
  });
  win.loadFile(path.join(__dirname, 'index.html'));
  win.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: 'deny' };
  });
}

app.whenReady().then(async () => {
  createWindow();
  await ensureServer();
  if (win && !win.isDestroyed()) win.webContents.send('server-ready');
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});

app.on('window-all-closed', () => {
  if (serverProc) { try { serverProc.kill(); } catch (e) {} }
  app.quit();
});

app.on('quit', () => { if (serverProc) { try { serverProc.kill(); } catch (e) {} } });
