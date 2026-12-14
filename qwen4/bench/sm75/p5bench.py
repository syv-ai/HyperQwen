# usage: p5bench.py TAG NTOK CONC TEMP(0|0.6) promptfile[,promptfile2] [effort]
# stream i uses prompt file i%len. Thinking requested via chat_template_kwargs.reasoning_effort (default xhigh).
import sys,json,time,threading,urllib.request,re,os,random
SUFFIX=os.environ.get('P5_SUFFIX','')
NONCE=os.environ.get('P5_NONCE','1')=='1'
URL=os.environ.get("HQ_URL","http://127.0.0.1:8000")
def metrics():
    try: t=urllib.request.urlopen(URL+"/metrics").read().decode()
    except Exception: return (0,0,0)
    g=lambda n:sum(float(l.split()[-1]) for l in t.splitlines() if l.startswith(n+"{") or l.startswith(n+" "))
    return (g("vllm:spec_decode_num_drafts_total"),g("vllm:spec_decode_num_draft_tokens_total"),g("vllm:spec_decode_num_accepted_tokens_total"))
def run(prompt,n,temp,effort,out,i):
    if NONCE: prompt='[run %08x]\n'%random.getrandbits(32)+prompt  # defeats prefix cache
    prompt+=SUFFIX
    b={"model":"qwen4","messages":[{"role":"user","content":prompt}],"max_tokens":n,"temperature":temp,"stream":True,"stream_options":{"include_usage":True},"skip_special_tokens":False,"chat_template_kwargs":{"reasoning_effort":effort}}
    if temp>0: b.update(top_p=0.95)
    if os.environ.get('P5_SEED'): b['seed']=int(os.environ['P5_SEED'])+i
    r=urllib.request.Request(URL+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
    t0=time.time();first=None;txt="";usage=None;ts=[]
    for line in urllib.request.urlopen(r,timeout=1800):
        line=line.decode().strip()
        if not line.startswith("data: ") or line.endswith("[DONE]"):continue
        j=json.loads(line[6:])
        if j.get("usage"):usage=j["usage"]
        if j["choices"]:
            d=j["choices"][0]["delta"];c=(d.get("content") or "")+(d.get("reasoning_content") or d.get("reasoning") or "")
            if c:
                if first is None:first=time.time()
                txt+=c;ts.append(time.time())
    t1=time.time();nt=usage["completion_tokens"]
    out[i]=dict(ttft=first-t0,t0=t0,first=first,t1=t1,ptok=usage["prompt_tokens"],ntok=nt,ts=ts,tps=(nt-1)/(t1-first),text=txt)
if __name__=="__main__":
    tag,n,conc,temp,pfs=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),sys.argv[5].split(",")
    effort=sys.argv[6] if len(sys.argv)>6 else "xhigh"
    ps=[open(pfs[i%len(pfs)]).read() for i in range(conc)]
    out={};m0=metrics()
    th=[threading.Thread(target=run,args=(ps[i],n,temp,effort,out,i)) for i in range(conc)]
    [t.start() for t in th];[t.join() for t in th];m1=metrics()
    d=m1[0]-m0[0];al=(1+(m1[2]-m0[2])/d) if d else None
    agg=sum(o["tps"] for o in out.values())
    w0=max(o["first"] for o in out.values());w1=max(o["t1"] for o in out.values())
    wa=max(o["first"] for o in out.values());wb=min(o["t1"] for o in out.values())
    overlap_tps=sum(o["ntok"]*sum(1 for t in o["ts"] if wa<=t<=wb)/len(o["ts"]) for o in out.values())/(wb-wa) if conc>1 and wb>wa else None
    for i,o in sorted(out.items()):
        print(f"  s{i}: ptok={o['ptok']} ctok={o['ntok']} ttft={o['ttft']:.2f}s tps={o['tps']:.1f} think_close={'</think>' in o['text']} tail={o['text'][-120:]!r}")
    # draft acceptance
    acc=(m1[2]-m0[2])/(m1[1]-m0[1]) if m1[1]!=m0[1] else None
    print(f"RESULT {tag} c={conc} T={temp} sum_tps={agg:.1f} per_stream={agg/conc:.1f} tokens_per_step={al if al is None else round(al,2)} accept_rate={acc if acc is None else round(acc,3)} wall_tps={overlap_tps}",flush=True)
    os.makedirs(os.environ.get("HQ_OUT","."),exist_ok=True)
    json.dump({k:{kk:vv for kk,vv in v.items() if kk!='ts'} for k,v in out.items()},open(os.path.join(os.environ.get("HQ_OUT","."),f"p5-out-{tag}-c{conc}-T{temp}.json"),"w"))
