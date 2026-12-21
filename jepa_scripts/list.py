import json, re, urllib.request, sys
u="https://review.px4.io/browse_data_retrieval?draw=1&start=0&length=150&search%5Bvalue%5D=&columns%5B0%5D%5Bdata%5D=0&order%5B0%5D%5Bcolumn%5D=0&order%5B0%5D%5Bdir%5D=desc"
r=urllib.request.Request(u,headers={"X-Requested-With":"XMLHttpRequest"})
d=json.load(urllib.request.urlopen(r,timeout=60))["data"]
def secs(s):
    m=re.findall(r"(\d+)([hms])",s); return sum(int(a)*{"h":3600,"m":60,"s":1}[b] for a,b in m)
out=[]
for row in d:
    lid=re.search(r"log=([0-9a-f-]+)",row[1]).group(1)
    if row[3]=="Quadrotor": out.append((lid,row[4],row[5],row[6],secs(row[7]),row[9]))
for o in out:
    if 180<=o[4]<=900: print(*o,sep=" | ")
