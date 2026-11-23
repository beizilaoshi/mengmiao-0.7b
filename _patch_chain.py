import io
p="mengmiao/webchat.py"
s=io.open(p,encoding="utf-8").read()
old='''                table_hit = (lookup(last_user) or lookup_phrase(last_user)
                             or match_situation(last_user)'''
new='''                table_hit = (lookup(last_user) or match_situation(last_user)
                             or lookup_phrase(last_user)'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8").write(s)
print("ok")
