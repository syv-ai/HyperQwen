# usage: pc.py TARGET_TOKENS MODE(seq|conc) [SEED] [cold]   -> $HQ_OUT/results-<T>-<mode>-<seed>.json (default: the current directory)
import sys,json,time,threading,random,os
from pclib import *
T=int(sys.argv[1]);MODE=sys.argv[2];SEED=int(sys.argv[3]) if len(sys.argv)>3 else 1;DOCOLD=len(sys.argv)>4 and sys.argv[4]=="cold"
R={"target":T,"mode":MODE,"seed":SEED,"req":[]}
def rec(r,extra=None):
    d={k:v for k,v in r.items() if k not in("cu","t_start","t_first","t_end")}
    if extra:d.update(extra)
    R["req"].append(d);print(json.dumps({k:(round(v,2) if isinstance(v,float) else v) for k,v in d.items()}),flush=True)
def toolmsgs(am,text):
    return [{"role":"tool","tool_call_id":c["id"],"content":text} for c in am.get("tool_calls",[])]
msgs1,code=build_main(T,SEED*1000+T//1000)
m0=metrics()
r1,am1,p1,g1=chat(msgs1,max_tokens=4000,tag="main1_cold");rec(r1,{"toolcall":bool(am1.get("tool_calls")),"has_reasoning":bool(am1.get("reasoning"))})
m1=metrics();print("prefix metrics after main1: d_queries",m1["prefix_cache_queries_total"]-m0["prefix_cache_queries_total"],"d_hits",m1["prefix_cache_hits_total"]-m0["prefix_cache_hits_total"])
if not am1.get("tool_calls"):
    am1["tool_calls"]=[{"id":"call_syn","type":"function","function":{"name":"task","arguments":json.dumps({"description":"summarize","prompt":"summarize first file docstring"})}}];print("NOTE: model made no tool call; synthesized")
full1=p1+g1
# subagent in the other slot
sub=build_sub(15000+ (SEED*7919%15000),SEED+77)
subres=[]
def subagent(last_long):
    s=list(sub);txt=""
    for k in range(3):
        last=(k==2)
        mt=1500 if (last and last_long) else 300
        r,am,_,_=chat(s,max_tokens=mt,tag="sub%d"%(k+1),ids=False,ignore_eos=(last and last_long),
                      on_first=(sub_first.set if last else None))
        rec(r);subres.append(r);s.append({k2:v for k2,v in am.items() if k2!="reasoning"})
        txt=am.get("content") or txt
        if last:break
        if am.get("tool_calls"):
            s+=toolmsgs(am,tr(open(random.Random(k+SEED).choice(FILES),errors="ignore").read()[:6000]))
        else:s.append({"role":"user","content":"Continue: read more files with the read tool, then answer."})
    return txt
sub_first=threading.Event()
res2=[None]
def main2(variant,keep):
    am=copy.deepcopy(am1)
    if not keep:am.pop("reasoning",None)
    sub_txt="Subagent report: "+(subtxt[0] or "(none)")[:1200]
    m2=msgs1+[am]+toolmsgs(am,sub_txt)
    r,a2,p2,g2=chat(m2,max_tokens=(1500 if MODE=="conc" else 800),tag="main2_"+variant,ignore_eos=(MODE=="conc" and variant.startswith("B")))
    L=lcp(full1,p2);L_prompt=lcp(p1,p2)
    rec(r,{"lcp_vs_turn1_prompt+gen":L,"turn1_prompt_len":len(p1),"turn1_total_len":len(full1),"lcp_vs_turn1_prompt":L_prompt,"needle_found":code in ((a2.get("content") or "")+(a2.get("reasoning") or "")),"out_head":(a2.get("content") or "")[:150]})
    res2[0]=(r,a2,m2)
    return r,a2,m2
subtxt=[""]
if MODE=="seq":
    subtxt[0]=subagent(False)
    rB,aB,mB=main2("B_noreasoning",False)
else:
    th=threading.Thread(target=lambda:subtxt.__setitem__(0,subagent(True)));th.start()
    sub_first.wait();time.sleep(2)
    tt=time.time();rB,aB,mB=main2("B_noreasoning",False);th.join()
    # overlap decode rates
    s3=subres[-1];lo=max(rB["t_first"],s3["t_first"]);hi=min(rB["t_end"],s3["t_end"])
    def at(cu,t):
        for x in cu:
            if x[0]>=t:return x[1]
        return cu[-1][1]
    if hi>lo:
        a=(at(rB["cu"],hi)-at(rB["cu"],lo))/(hi-lo);b=(at(s3["cu"],hi)-at(s3["cu"],lo))/(hi-lo)
        R["overlap"]={"window_s":hi-lo,"main2_tps":a,"sub_tps":b,"combined":a+b};print("OVERLAP",R["overlap"])
# variant A: reasoning kept (re-sent), after B
main2("A_withreasoning",True)
# turn 3 on top of B: model answer appended -> next request only new tokens
am=aB;m3=mB+[{k:v for k,v in am.items() if k!="reasoning"},{"role":"user","content":"Thanks. Now list the three largest files you read, by line count."}]
r3,a3,p3,g3=chat(m3,max_tokens=500,tag="main3_after_B");rec(r3)
if DOCOLD:
    mc=copy.deepcopy(mB);mc[0]["content"]+=" [cold-variant]"
    rc,ac,_,_=chat(mc,max_tokens=800,tag="main2_cold_reference");rec(rc,{"needle_found":code in ((ac.get("content") or "")+(ac.get("reasoning") or "")),"out_head":(ac.get("content") or "")[:150]})
OUT=os.environ.get("HQ_OUT",".");os.makedirs(OUT,exist_ok=True)
json.dump(R,open(os.path.join(OUT,"results-%d-%s-%d.json"%(T,MODE,SEED)),"w"),indent=1)
