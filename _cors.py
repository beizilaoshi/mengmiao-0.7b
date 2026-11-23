import io

p = "mengmiao/webchat.py"
lines = io.open(p, encoding="utf-8").read().split("\n")

# 1) 去掉所有单独成行的 self._cors()（保留 do_OPTIONS 里的那一处，稍后补回）
out = []
for ln in lines:
    if ln.strip() == "self._cors()":
        continue
    out.append(ln)

# 2) 在每处 Content-Type 头后，用相同缩进插入 CORS
fixed = []
for ln in out:
    fixed.append(ln)
    if 'send_header("Content-Type"' in ln:
        indent = ln[: len(ln) - len(ln.lstrip())]
        fixed.append(indent + "self._cors()")

# 3) do_OPTIONS 里补回
for i, ln in enumerate(fixed):
    if 'send_response(204)' in ln:
        indent = ln[: len(ln) - len(ln.lstrip())]
        fixed.insert(i + 1, indent + "self._cors()")
        break

io.open(p, "w", encoding="utf-8", newline="\n").write("\n".join(fixed))
print("done, cors lines:", sum(1 for x in fixed if x.strip() == "self._cors()"))
