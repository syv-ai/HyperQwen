# usage: needle.py [temp]  -- 32K needle prompts A,B concurrently (effort low, 900 tok); checks planted facts in output.
# Reads prompt32k_{A,B}.txt from $HQ_PROMPTS (default: $HQ_OUT, else the current directory; mkprompts.py writes them).
import sys,os,json,threading,urllib.request,random
T=float(sys.argv[1]) if len(sys.argv)>1 else 0
exp={'A':['cobalt-heron-4417','8231'],'B':['amber-falcon-9052','6107']}
res={}
def go(k):
    p='[run %08x]\n'%random.getrandbits(32)+open(os.path.join(os.environ.get('HQ_PROMPTS') or os.environ.get('HQ_OUT') or '.','prompt32k_%s.txt'%k)).read()
    b={"model":"qwen4","messages":[{"role":"user","content":p}],"max_tokens":1500,"temperature":T,"chat_template_kwargs":{"reasoning_effort":"low"}}
    r=json.load(urllib.request.urlopen(urllib.request.Request(os.environ.get("HQ_URL","http://127.0.0.1:8000")+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=900))
    m=r['choices'][0]['message'];t=(m.get('content') or '')+(m.get('reasoning') or m.get('reasoning_content') or '')
    res[k]=(all(e in t for e in exp[k]),'nan' in t.lower().split(),t[:150].replace('\n',' '),r['usage']['completion_tokens'])
th=[threading.Thread(target=go,args=(k,)) for k in 'AB'];[t.start() for t in th];[t.join() for t in th]
for k,v in sorted(res.items()): print(k,'needle_ok=',v[0],'ntok',v[3],'|',v[2])
