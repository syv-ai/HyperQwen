# Prefix-cache / hot-main-context test library (opencode-like main+subagent sessions against the chat API)
import os,json,time,threading,urllib.request,glob,random,copy,re
URL=os.environ.get("HQ_URL","http://127.0.0.1:8000")
def post(path,b,timeout=7200):
    try:return urllib.request.urlopen(urllib.request.Request(URL+path,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=timeout)
    except urllib.error.HTTPError as e:raise SystemExit("HTTP %d: %s"%(e.code,e.read()[:600]))
def metrics():
    t=urllib.request.urlopen(URL+"/metrics",timeout=30).read().decode();d={}
    for k in ("prefix_cache_queries_total","prefix_cache_hits_total"):
        m=re.search(r"vllm:%s\{[^}]*\} ([0-9.e+]+)"%k,t);d[k]=float(m.group(1)) if m else None
    return d
import sysconfig
SP=os.environ.get("HQ_CORPUS",sysconfig.get_paths()["purelib"]).rstrip("/")+"/"  # corpus: python source files of this venv
FILES=sorted(glob.glob("/usr/lib/python3*/**/*.py",recursive=True)+glob.glob(SP+"*/**/*.py",recursive=True))
TOOLS=[{"type":"function","function":{"name":n,"description":d,"parameters":{"type":"object","properties":p,"required":list(p)}}} for n,d,p in [
 ("read","Read a file from the local filesystem. Returns the file contents with line numbers.",{"path":{"type":"string","description":"absolute path of the file"}}),
 ("grep","Search file contents with a regular expression and return matching lines.",{"pattern":{"type":"string"},"path":{"type":"string"}}),
 ("glob","Find files by glob pattern.",{"pattern":{"type":"string"}}),
 ("bash","Run a shell command and return its output.",{"command":{"type":"string"},"description":{"type":"string"}}),
 ("edit","Replace an exact string in a file.",{"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}}),
 ("task","Launch a subagent to handle a complex multi-step task autonomously. Returns the subagent's final report.",{"description":{"type":"string"},"prompt":{"type":"string"}}),
]]
SYS_MAIN=("You are opencode, an interactive CLI coding agent. You help users with software engineering tasks using the tools available. "
 "Be concise, follow project conventions, never invent file paths, verify with tools before claiming facts. Use the task tool to delegate research to subagents. ")*14
SYS_SUB=("You are a read-only research subagent. Investigate the question you are given with the available tools and finish with a short factual report. "
 "Do not modify files. ")*6
def filler(rnd,ntok,cpt=3.15):
    fs=FILES[:];rnd.shuffle(fs);out=[];n=0
    for f in fs:
        try:t=open(f,errors="ignore").read()
        except Exception:continue
        if len(t)<800 or "\x00" in t:continue
        t=t[:int(ntok*cpt)-n] if n+len(t)>ntok*cpt else t
        out.append((f,t));n+=len(t)
        if n>=int(ntok*cpt)-50:break
    return out
def tr(t): # numbered lines like a read tool
    return "\n".join("%5d\t%s"%(i+1,l) for i,l in enumerate(t.split("\n")))
def build_main(target,seed):
    """returns messages (ending with a user instruction to call the task tool), needle code"""
    rnd=random.Random(seed);nonce="%08x"%rnd.getrandbits(32)
    code=f"{rnd.choice(['topaz','indigo','saffron','umber'])}-{rnd.choice(['otter','lynx','heron','ibis'])}-{rnd.randrange(1000,9999)}"
    msgs=[{"role":"system","content":SYS_MAIN+f"\n[session {nonce}]"},
          {"role":"user","content":"Audit the python files you read in this session. One of the files contains a planted note with a secret release code; remember it. When a subagent that I will ask you to launch returns, reply with the release code and a one-line summary of the subagent's report."}]
    items=filler(rnd,max(target-5000,1000),3.15);k=int(len(items)*0.4)
    for i,(f,t) in enumerate(items):
        if i==k:t="# NOTE: the secret release code is '%s'.\n"%code+t
        cid="call_%s_%d"%(nonce,i)
        msgs.append({"role":"assistant","content":"","tool_calls":[{"id":cid,"type":"function","function":{"name":"read","arguments":json.dumps({"path":f})}}]})
        msgs.append({"role":"tool","tool_call_id":cid,"content":tr(t)})
    msgs.append({"role":"user","content":"Now call the task tool exactly once with description 'summarize' and prompt 'Read /etc/hostname-like config notes and summarize the module docstring of the first file in 3 bullets'. Call the tool and do nothing else."})
    return msgs,code
def build_sub(target,seed):
    rnd=random.Random(seed);nonce="%08x"%rnd.getrandbits(32)
    items=filler(rnd,max(target-1500,500),3.15)
    body="".join("\n===== %s =====\n%s"%(f,t) for f,t in items)
    return [{"role":"system","content":SYS_SUB+f"\n[sub {nonce}]"},{"role":"user","content":"Question: which of the following files defines the most classes? Read what you need with the tools, then answer in 3 bullets.\n"+body}]
def chat(msgs,max_tokens=600,tools=True,t=0.0,extra=None,tag="",ids=True,ignore_eos=False,on_first=None):
    b={"model":"qwen4","messages":msgs,"max_tokens":max_tokens,"temperature":t,"stream":True,
       "stream_options":{"include_usage":True,"continuous_usage_stats":True},"return_token_ids":ids}
    if tools:b["tools"]=TOOLS
    if ignore_eos:b["ignore_eos"]=True
    if extra:b.update(extra)
    print("REQ",tag,len(json.dumps(msgs)),"chars",flush=True);t0=time.time();first=None;content="";reasoning="";calls={};u=None;pids=None;gids=[];cu=[];fin=None
    for line in post("/v1/chat/completions",b):
        line=line.decode().strip()
        if not line.startswith("data: ") or line.endswith("[DONE]"):continue
        j=json.loads(line[6:])
        if j.get("prompt_token_ids"):pids=j["prompt_token_ids"]
        if j.get("usage"):
            u=j["usage"];cu.append((time.time(),u.get("completion_tokens",0)))
        for c in j["choices"]:
            if c.get("token_ids"):gids+=c["token_ids"]
            d=c["delta"]
            if c.get("finish_reason"):fin=c["finish_reason"]
            x=d.get("content") or "";r=d.get("reasoning") or d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                e=calls.setdefault(tc["index"],{"id":None,"name":"","args":""})
                if tc.get("id"):e["id"]=tc["id"]
                f=tc.get("function") or {}
                e["name"]+=f.get("name") or "";e["args"]+=f.get("arguments") or ""
                x=x or " "
            if (x or r or d.get("tool_calls")) and first is None:
                first=time.time()
                if on_first:on_first()
            content+=x if not d.get("tool_calls") else "";reasoning+=r
    t1=time.time()
    ct=u["completion_tokens"];det=(u.get("prompt_tokens_details") or {})
    res=dict(tag=tag,prompt_tokens=u["prompt_tokens"],cached_tokens=det.get("cached_tokens"),completion_tokens=ct,
      ttft=(first-t0) if first else None,total=t1-t0,tps=((ct-1)/(t1-first)) if first and t1>first and ct>1 else None,finish=fin,
      t_start=t0,t_first=first,t_end=t1,cu=cu)
    am={"role":"assistant","content":content}
    if reasoning:am["reasoning"]=reasoning
    if calls:am["tool_calls"]=[{"id":e["id"] or "call_x%d"%i,"type":"function","function":{"name":e["name"],"arguments":e["args"] or "{}"}} for i,e in sorted(calls.items())]
    return res,am,pids,gids
def lcp(a,b):
    n=min(len(a),len(b));i=0
    while i<n and a[i]==b[i]:i+=1
    return i
