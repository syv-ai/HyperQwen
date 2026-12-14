# usage: soak.py MINUTES  -- 2 concurrent clients, mixed short/32K/100K prompts (distinct, needle each), thinking xhigh, sampled.
# Also samples nvidia-smi memory and host RSS of vllm processes every 30 s into soak-mem.csv. Writes soak-result.json.
# Both go to $HQ_OUT (default: the current directory).
import sys,json,time,threading,urllib.request,glob,random,subprocess,os,re
URL=os.environ.get("HQ_URL","http://127.0.0.1:8000");MIN=float(sys.argv[1])
OUT=os.environ.get("HQ_OUT",".");os.makedirs(OUT,exist_ok=True)
def post(path,b,timeout=1800):
    return urllib.request.urlopen(urllib.request.Request(URL+path,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=timeout)
def ntok(s): return json.load(post("/tokenize",{"model":"qwen4","prompt":s}))["count"]
import sysconfig
SP=os.environ.get("HQ_CORPUS",sysconfig.get_paths()["purelib"]).rstrip("/")+"/"  # corpus: python source files of this venv
files=sorted(glob.glob("/usr/lib/python3*/**/*.py",recursive=True)+glob.glob(SP+"*/**/*.py",recursive=True))
Q="\n\n===== QUESTION =====\nThe collection above contains one planted note giving the secret release code. State the code exactly, then briefly (about 100 words) describe the file right after the note."
def build(T,seed):
    rnd=random.Random(seed);fs=files[:];rnd.shuffle(fs);body=[];n=0
    for f in fs:
        try:t=open(f,errors="ignore").read()
        except Exception:continue
        if len(t)<800 or "\x00" in t:continue
        body.append(f"\n===== FILE {f.split('/')[-1]} =====\n"+t);n+=len(t)
        if n>T*4.6:break
    code=f"{rnd.choice(['topaz','indigo','saffron','umber'])}-{rnd.choice(['otter','lynx','heron','ibis'])}-{rnd.randrange(1000,9999)}"
    body.insert(int(len(body)*rnd.uniform(.2,.8)),f"\n# NOTE: the secret release code is '{code}'.\n")
    s="".join(body);lo,hi=1000,len(s)
    while hi-lo>4000:
        m=(lo+hi)//2
        if ntok(s[:m]+Q)>T: hi=m
        else: lo=m
    s=s[:lo]
    return ("[run %08x]\n"%rnd.getrandbits(32))+s+Q,(code if code in s else None)
SHORT=[("What is 17*23+99? Think carefully, answer with a number.","416"),("Explain briefly how a hash map handles collisions.",None),("Write a haiku about GPUs and say how many syllables each line has.",None),("Sum of integers from 1 to 100 divisible by 7? End with 'ANSWER: n'.","735")]
stats=dict(ok=0,err=0,needle_ok=0,needle_bad=0,nan_or_garbage=0,by={}); errs=[];lock=threading.Lock();stop=time.time()+MIN*60;log=[]
def req(kind,msgs,exp,mt):
    b={"model":"qwen4","messages":[{"role":"user","content":msgs}],"max_tokens":mt,"temperature":0.6,"top_p":0.95,"skip_special_tokens":False,"chat_template_kwargs":{"reasoning_effort":"xhigh"}}
    t0=time.time()
    try:
        r=json.load(post("/v1/chat/completions",b));c=r["choices"][0]["message"];txt=(c.get("content") or "")+(c.get("reasoning_content") or c.get("reasoning") or "")
        u=r["usage"];dt=time.time()-t0
        bad=len(txt.strip())==0 or "�" in txt[:2000] or "nan" in txt.lower()[:20]
        ok=True if exp is None else (exp in txt)
        with lock:
            stats["ok"]+=1;stats["by"].setdefault(kind,[0,0,0]);stats["by"][kind][0]+=1
            if exp is not None:
                if ok: stats["needle_ok"]+=1
                else: stats["needle_bad"]+=1;stats["by"][kind][2]+=1
            if bad: stats["nan_or_garbage"]+=1
            log.append(dict(kind=kind,ptok=u["prompt_tokens"],ctok=u["completion_tokens"],sec=round(dt,1),fin=r["choices"][0]["finish_reason"],found=ok,t=round(time.time()-T0)))
    except Exception as e:
        with lock: stats["err"]+=1;errs.append(f"{kind}: {e!r}")
def client(cid):
    rnd=random.Random(cid*77);i=0
    while time.time()<stop:
        i+=1;k=rnd.choices(["short","32k","100k"],[.5,.35,.15])[0]
        if k=="short":
            q,e=rnd.choice(SHORT);req(k,f"[{rnd.getrandbits(24)}] "+q,e,2000)
        else:
            p,e=build(32000 if k=="32k" else 100000,cid*1000+i);req(k,p,e,1500)
def mem():
    f=open(os.path.join(OUT,"soak-mem.csv"),"w");f.write("t_s,gpu0_mib,gpu1_mib,host_rss_gib_vllm,host_used_gib\n")
    while time.time()<stop+60:
        g=subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split()
        rss=0
        for p in subprocess.run(["pgrep","-f","vllm|VLLM"],capture_output=True,text=True).stdout.split():
            try: rss+=int(re.search(r"VmRSS:\s+(\d+)",open(f"/proc/{p}/status").read()).group(1))
            except Exception: pass
        used=int(re.search(r"MemTotal:\s+(\d+)",open("/proc/meminfo").read()).group(1))-int(re.search(r"MemAvailable:\s+(\d+)",open("/proc/meminfo").read()).group(1))
        f.write(f"{int(time.time()-T0)},{g[0]},{g[1]},{rss/1048576:.2f},{used/1048576:.2f}\n");f.flush();time.sleep(30)
T0=time.time()
ts=[threading.Thread(target=client,args=(c,)) for c in (1,2)]+[threading.Thread(target=mem,daemon=True)]
[t.start() for t in ts];[t.join() for t in ts[:2]]
stats["wall_s"]=round(time.time()-T0);stats["errors"]=errs
json.dump(dict(stats=stats,log=log),open(os.path.join(OUT,"soak-result.json"),"w"),indent=1)
print(json.dumps(stats))
