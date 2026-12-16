import json, math, hashlib, zipfile
w, b, u = json.load(open("net.json"))
B, L, C = {}, {}, []
def node(op, args, fields, parent):
    k = "k" + str(len(B))
    ins = {}
    B[k] = dict(opcode=op, inputs=ins, fields=fields,
        parent=parent, next=None, shadow=False, topLevel=False)
    for key, a in args.items():
        if type(a) is tuple:
            ins[key] = [3, node(*a, k), [4, "0"]]
        elif type(a) is str:
            ins[key] = [3, [12, a, a], [4, "0"]]
        else:
            ins[key] = [1, [4, str(a)]]
    return k
last = node("event_whenflagclicked", {}, {}, None)
B[last].update(x=40, y=40, topLevel=True)
def line(op, args, fields={}):
    global last
    k = node(op, args, fields, last)
    B[last]["next"] = k
    last = k
def put(n, x):
    line("data_setvariableto", dict(VALUE=x), {"VARIABLE":[n,n]})
def table(n, xs):
    L[n] = [n, list(xs)]
    return "data_itemoflist", dict(INDEX="t"), {"LIST":[n,n]}
def op(f, x, y):
    return "operator_"+f, dict(NUM1=x, NUM2=y), {}
def gt(x, y):
    return "operator_gt", dict(OPERAND1=x, OPERAND2=y), {}
def fn(f, x):
    return "operator_mathop", dict(NUM=x), {"OPERATOR":[f,None]}
def rand(y):
    return "operator_random", dict(FROM=0.0001, TO=y), {}
def add(x, y): return op("add", x, y)
def mul(x, y): return op("multiply", x, y)
r = fn("sqrt", mul(-2, fn("ln", rand(1))))
put("z", mul(r, fn("cos", rand(360))))
put("t", 0)
line("control_repeat", dict(TIMES=12))
loop = last
put("t", add("t", 1))
B[loop]["inputs"]["SUBSTACK"] = [2, last]
B[loop]["next"] = None
put("v", 0)
for i in range(len(w)):
    bias = table("b"+str(i), [row[i] for row in b])
    put("q", add(mul("z", w[i]), bias))
    put("v", add("v", mul(u[i], mul("q", gt("q", 0)))))
d = math.pi/24
a = table("a", [math.cos(i*d) for i in range(12,0,-1)])
s = table("s", [math.sin(i*d) for i in range(12,0,-1)])
put("c", add(mul(a, "z"), mul(mul(-1, s), "v")))
put("z", add(mul(math.cos(d), "z"), mul(-math.sin(d), "v")))
face = add(1, add(gt("c", -0.6), gt("c", 0.6)))
line("looks_switchbackdropto", dict(BACKDROP=face))
line("control_wait", dict(DURATION=0.14))
with zipfile.ZipFile("face.sb3", "w", 8) as out:
    for m in (185, 240, 295):
        pic = f'''<svg xmlns="http://www.w3.org/2000/svg"
        width="480" height="360" viewBox="0 0 480 360">
        <rect width="480" height="360" fill="#eef2ff"/>
        <circle cx="240" cy="180" r="134" fill="#ffd768"/>
        <path d="M190 142v19 M290 142v19 M190 240Q240 {m} 290 240"
        stroke="#342451" fill="none" stroke-width="14"
        stroke-linecap="round"/></svg>'''.encode()
        h = hashlib.md5(pic).hexdigest()
        out.writestr(h+".svg", pic)
        C.append(dict(assetId=h, name="face"+str(m), dataFormat="svg",
            bitmapResolution=1, md5ext=h+".svg", rotationCenterX=240, rotationCenterY=180))
    stage = dict(isStage=True, name="Stage", lists=L, blocks=B,
        variables={n:[n,0] for n in "ztvqc"}, costumes=C,
        broadcasts={}, comments={}, sounds=[], currentCostume=1,
        volume=100, tempo=60, layerOrder=0, videoState="off",
        videoTransparency=50, textToSpeechLanguage=None)
    doc = dict(targets=[stage], extensions=[], monitors=[],
        meta=dict(semver="3.0.0", vm="5.0.300", agent=""))
    out.writestr("project.json", json.dumps(doc))
