import io

p = "mengmiao/model.py"
s = io.open(p, encoding="utf-8").read()
pairs = [
    ("start = 0 if cache is None or cache[0] is None else cache[0].shape[1]",
     "start = 0 if cache is None or cache[0] is None else cache[0].shape[2]"),
    ("k_all = torch.cat((cache[0], k), dim=1)", "k_all = torch.cat((cache[0], k), dim=2)"),
    ("v_all = torch.cat((cache[1], v), dim=1)", "v_all = torch.cat((cache[1], v), dim=2)"),
    ("caches[0][0] is None else caches[0][0].shape[1]", "caches[0][0] is None else caches[0][0].shape[2]"),
]
for a, b in pairs:
    if a not in s:
        print("MISS:", a[:40])
    s = s.replace(a, b)
io.open(p, "w", encoding="utf-8").write(s)
print("patched")
