import io
p = "app/styles.css"
s = io.open(p, encoding="utf-8").read()
if ".life" not in s:
    s += """

.life {
  margin: 8px 0 2px;
  padding: 8px 10px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.55);
  color: #6b5a63;
  font-size: 12px;
  line-height: 1.6;
}
"""
io.open(p, "w", encoding="utf-8").write(s)
print("css ok")
