import io
p="app/main.js"
s=io.open(p,encoding="utf-8").read()
s=s.replace("runs/sft23/best.pt","runs/sft25/best.pt")
io.open(p,"w",encoding="utf-8").write(s)
print("main.js default:", "sft25" in s)
