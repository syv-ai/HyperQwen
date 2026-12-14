# usage: loop.py TAG TEMP [N_SAMPLES] [MAXTOK] ; temp 1.0 -> top_p .95 top_k 20 ; temp 0.6 -> top_p .95
import sys,json,time,threading,urllib.request,re,zlib,statistics as S,os
sys.path.insert(0,os.path.dirname(__file__))
from prompts import P
tag,T=sys.argv[1],float(sys.argv[2]);NS=int(sys.argv[3]) if len(sys.argv)>3 else 1;MT=int(sys.argv[4]) if len(sys.argv)>4 else 6000
URL=os.environ.get("HQ_URL","http://127.0.0.1:8000")+"/v1/chat/completions"
jobs=[(p,s) for s in range(NS) for p in P];res={};lock=threading.Lock();it=iter(jobs)
def call(p,seed):
    b={"model":"qwen4","messages":[{"role":"user","content":p[2]}],"max_tokens":MT,"temperature":T,"skip_special_tokens":False,"top_p":0.95,"seed":1000+seed*100+int(p[0][1:])+ord(p[0][0]),"chat_template_kwargs":{"reasoning_effort":"xhigh"}}
    if T>=1.0: b["top_k"]=20
    r=json.load(urllib.request.urlopen(urllib.request.Request(URL,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=3600))
    m=r["choices"][0]["message"];c=m.get("content") or ""
    if "</think>" in c: rs,c=c.split("</think>",1)
    else: rs,c=c,""
    return dict(id=p[0],cat=p[1],seed=seed,fin=r["choices"][0]["finish_reason"],ntok=r["usage"]["completion_tokens"],content=c,reasoning=rs)
def worker():
    while True:
        with lock:
            try: p,s=next(it)
            except StopIteration: return
        try: o=call(p,s)
        except Exception as e: o=dict(id=p[0],cat=p[1],seed=s,fin="error",ntok=0,content="",reasoning="",err=str(e))
        chk=p[3]
        o["correct"]=None if chk is None else bool(re.search(chk,o["content"]))
        full=o["reasoning"]+o["content"];w=full.split()
        o["closed"]=bool(o["content"].strip())
        o["zratio"]=len(zlib.compress(full.encode()))/max(1,len(full.encode()))
        g=[" ".join(w[i:i+20]) for i in range(0,max(0,len(w)-19))]
        o["rep20"]=1-len(set(g))/len(g) if g else 0
        ls=[l.strip() for l in full.split("\n") if len(l.strip())>15]
        o["replines"]=1-len(set(ls))/len(ls) if ls else 0
        L=len(o["reasoning"])+len(o["content"]);o["think_tok"]=o["ntok"]*len(o["reasoning"])/L if L else 0
        res[(p[0],s)]=o;print(o["id"],o["fin"],o["ntok"],round(o["think_tok"]),o["closed"],o["correct"],round(o["zratio"],3),round(o["rep20"],3),flush=True)
t0=time.time();th=[threading.Thread(target=worker) for _ in range(2)];[t.start() for t in th];[t.join() for t in th]
R=list(res.values());n=len(R)
sm=dict(tag=tag,T=T,n=n,wall=time.time()-t0,hit_max=sum(r["fin"]=="length" for r in R),unclosed=sum(not r["closed"] for r in R),errors=sum(r["fin"]=="error" for r in R),
 med_think=S.median(r["think_tok"] for r in R),mean_think=S.mean(r["think_tok"] for r in R),mean_ntok=S.mean(r["ntok"] for r in R),
 mean_z=S.mean(r["zratio"] for r in R),mean_rep20=S.mean(r["rep20"] for r in R),n_rep20_gt10=sum(r["rep20"]>0.1 for r in R),mean_replines=S.mean(r["replines"] for r in R),
 checkable=sum(r["correct"] is not None for r in R),correct=sum(bool(r["correct"]) for r in R))
print("SUMMARY",json.dumps(sm))
os.makedirs(os.environ.get("HQ_OUT","."),exist_ok=True)
json.dump(dict(summary=sm,results=[r for r in R]),open(os.path.join(os.environ.get("HQ_OUT","."),f"loop-{tag}-T{T}.json"),"w"))
