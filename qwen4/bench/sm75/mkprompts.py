# builds two different ~32K-token prompts with planted needles (start + middle) and a reasoning question at the end:
# prompt32k_A.txt and prompt32k_B.txt in $HQ_PROMPTS (default: $HQ_OUT, else the current directory), where matrix.sh,
# quick.sh, needle.py and interf.py read them.
import glob,json,urllib.request,random,sys,os
TARGET=int(sys.argv[1]) if len(sys.argv)>1 else 32000
def ntok(s):
    r=urllib.request.Request(os.environ.get("HQ_URL","http://127.0.0.1:8000")+"/tokenize",json.dumps({"model":"qwen4","prompt":s}).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r))["count"]
import sysconfig
PD=os.environ.get("HQ_PROMPTS") or os.environ.get("HQ_OUT") or ".";os.makedirs(PD,exist_ok=True)
SP=os.environ.get("HQ_CORPUS",sysconfig.get_paths()["purelib"]).rstrip("/")+"/"  # corpus: python source files of this venv
srcs={"A":sorted(glob.glob(SP+"vllm/entrypoints/openai/**/*.py",recursive=True)+glob.glob(SP+"vllm/v1/core/*.py")),
      "B":sorted(glob.glob("/usr/lib/python3*/*.py")+glob.glob("/usr/share/doc/**/*",recursive=True))}
needles={"A":(("The maintenance passphrase for vault 7 is 'cobalt-heron-4417'.","vault 7 passphrase"),("The calibration constant for sensor ZK-12 is 8231.","sensor ZK-12 constant")),
         "B":(("The maintenance passphrase for vault 3 is 'amber-falcon-9052'.","vault 3 passphrase"),("The calibration constant for sensor QT-85 is 6107.","sensor QT-85 constant"))}
for k in "AB":
    chunks=[]
    for f in srcs[k]:
        try: t=open(f,errors="ignore").read()
        except Exception: continue
        if len(t)<500 or "\x00" in t: continue
        chunks.append(f"\n===== FILE {f.split('/')[-1]} =====\n"+t)
    random.Random(k).shuffle(chunks) if k=="B" else None
    # grow until target tokens (est 3.3 chars/token then refine)
    body="";i=0
    while len(body)<TARGET*3.3 and i<len(chunks): body+=chunks[i];i+=1
    mid=len(body)//2
    body=body[:mid]+"\n# "+needles[k][1][0]+"\n"+body[mid:]
    head="You will be given a long collection of source files. Read it carefully.\n# "+needles[k][0][0]+"\n"
    q=("\n\n===== QUESTION =====\nThe collection above contains two planted facts: a vault passphrase (near the start) and a sensor calibration constant (somewhere in the middle). "
       "1) State the passphrase and the calibration constant exactly. 2) Take the four digits of the calibration constant, compute the sum of their squares, and then the sum of the digits of that result; show your reasoning step by step. "
       "3) Then explain in a few sentences what the first source file in the collection is for.")
    # trim to target
    lo,hi=0,len(body)
    full=lambda b:head+b+q
    n=ntok(full(body))
    while abs(n-TARGET)>300:
        # scale body (keep needle in the middle): cut equal amounts from end
        ratio=TARGET/n;body=body[:int(len(body)*ratio)] if ratio<1 else body+"".join(chunks[i:i+1]);i+= ratio>=1
        n=ntok(full(body))
    open(os.path.join(PD,f"prompt32k_{k}.txt"),"w").write(full(body));print(k,n,len(full(body)))
