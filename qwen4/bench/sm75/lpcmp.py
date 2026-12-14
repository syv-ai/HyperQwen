# usage: lpcmp.py TAG [MAXTOK]  -- greedy, thinking xhigh, 20 prompts sequentially (batch 1), logprobs top-2 -> lp-TAG.json
import sys,json,urllib.request,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));from prompts import P
tag=sys.argv[1];MT=int(sys.argv[2]) if len(sys.argv)>2 else 600;out=[]
sel=P[:20]
for p in sel:
    b={"model":"qwen4","messages":[{"role":"user","content":p[2]}],"max_tokens":MT,"temperature":0,"skip_special_tokens":False,"logprobs":True,"top_logprobs":2,"chat_template_kwargs":{"reasoning_effort":"xhigh"}}
    r=json.load(urllib.request.urlopen(urllib.request.Request(os.environ.get("HQ_URL","http://127.0.0.1:8000")+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=1800))
    L=r["choices"][0]["logprobs"]["content"]
    out.append(dict(id=p[0],toks=[x["token"] for x in L],lp=[x["logprob"] for x in L],top=[[(t["token"],t["logprob"]) for t in x["top_logprobs"]] for x in L]))
    print(p[0],len(L),flush=True)
os.makedirs(os.environ.get("HQ_OUT","."),exist_ok=True)
json.dump(out,open(os.path.join(os.environ.get("HQ_OUT","."),f"lp-{tag}.json"),"w"))
