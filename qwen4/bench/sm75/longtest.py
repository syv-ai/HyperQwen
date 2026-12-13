# usage: longtest.py TARGET_TOKENS NSTREAMS [maxtok]  -- builds distinct ~TARGET-token prompts from real python source with a planted needle at ~40% depth
import sys,os,json,time,threading,urllib.request,glob,random
URL=os.environ.get("HQ_URL","http://127.0.0.1:8000")
T=int(sys.argv[1]);N=int(sys.argv[2]);MT=int(sys.argv[3]) if len(sys.argv)>3 else 700
def post(path,b,timeout=3600):
    return urllib.request.urlopen(urllib.request.Request(URL+path,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=timeout)
def ntok(s): return json.load(post("/tokenize",{"model":"qwen4","prompt":s}))["count"]
import sysconfig
SP=os.environ.get("HQ_CORPUS",sysconfig.get_paths()["purelib"]).rstrip("/")+"/"  # corpus: python source files of this venv
files=sorted(glob.glob("/usr/lib/python3*/**/*.py",recursive=True)+glob.glob(SP+"*/**/*.py",recursive=True))
def build(i):
    rnd=random.Random(100+i);fs=files[:];rnd.shuffle(fs);body=[];n=0
    for f in fs:
        try:t=open(f,errors="ignore").read()
        except Exception:continue
        if len(t)<800 or "\x00" in t:continue
        body.append(f"\n===== FILE {f.split('/')[-1]} =====\n"+t);n+=len(t)
        if n>T*4.6:break
    code=f"{rnd.choice(['topaz','indigo','saffron','umber'])}-{rnd.choice(['otter','lynx','heron','ibis'])}-{rnd.randrange(1000,9999)}"
    k=int(len(body)*0.4);body.insert(k,f"\n# NOTE: the secret release code for deployment {i+1} is '{code}'.\n")
    s="".join(body);q="\n\n===== QUESTION =====\nThe collection above contains one planted note giving the secret release code. State the code exactly, then then write a detailed 800-word description of what the file right after the note does."
    lo,hi=1000,len(s)
    while hi-lo>2000:  # trim to target tokens
        m=(lo+hi)//2
        if ntok("You will be given source files.\n"+s[:m]+q)>T: hi=m
        else: lo=m
    s=s[:lo]
    if code not in s: return build_retry(i)
    return "[run %08x]\nYou will be given source files.\n"%random.Random(7+i).getrandbits(32)+s+q,code
def build_retry(i): raise SystemExit("needle trimmed away")
def run(p,code,out,i):
    b={"model":"qwen4","messages":[{"role":"user","content":p}],"max_tokens":MT,"temperature":0,"stream":True,"ignore_eos":True,"stream_options":{"include_usage":True,"continuous_usage_stats":True},"skip_special_tokens":False,"chat_template_kwargs":{"reasoning_effort":"xhigh"}}
    t0=time.time();first=None;txt="";u=None;ts=[];cu=[]
    for line in post("/v1/chat/completions",b):
        line=line.decode().strip()
        if not line.startswith("data: ") or line.endswith("[DONE]"):continue
        j=json.loads(line[6:])
        if j.get("usage"):u=j["usage"]; cu.append((time.time(),u["completion_tokens"]))
        if j["choices"]:
            d=j["choices"][0]["delta"];c=(d.get("content") or "")+(d.get("reasoning_content") or d.get("reasoning") or "")
            if c:
                if first is None:first=time.time()
                txt+=c;ts.append(time.time())
    t1=time.time();out[i]=dict(ptok=u["prompt_tokens"],ctok=u["completion_tokens"],ttft=first-t0,tps=(u["completion_tokens"]-1)/(t1-first),ts=ts,found=code in txt,text=txt,cu=cu)
ps=[build(i) for i in range(N)];print("built",[ntok(p[0]) for p in ps],flush=True)
out={};th=[threading.Thread(target=run,args=(p,c,out,i)) for i,(p,c) in enumerate(ps)];[t.start() for t in th];[t.join() for t in th]
wa=max(o['cu'][0][0] for o in out.values());wb=min(o['cu'][-1][0] for o in out.values())
def at(cu,t):
    import bisect
    k=bisect.bisect_left([x[0] for x in cu],t);k=min(k,len(cu)-1);return cu[k][1]
if N>1 and wb>wa:
    r=[(at(o['cu'],wb)-at(o['cu'],wa))/(wb-wa) for o in out.values()];print('overlap decode tok/s per stream:',[round(x,1) for x in r],'combined',round(sum(r),1),'window',round(wb-wa,1),'s')
for i,o in sorted(out.items()):print(f"s{i}: ptok={o['ptok']} ctok={o['ctok']} ttft(prefill)={o['ttft']:.1f}s decode_tps={o['tps']:.1f} needle_found={o['found']}\n   tail={o['text'][-300:]!r}")
