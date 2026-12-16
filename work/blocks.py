"""Small builder for standard Scratch 3 projects."""
import json, hashlib, zipfile, io
from pathlib import Path
from dataclasses import dataclass,field
from itertools import count

ids=count(1)
def uid(): return 'b'+str(next(ids))
def enc(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'))
assets={}
targets=[]
def asset(name,img):
    buf = io.BytesIO()
    img.save(buf,format='PNG',optimize=True)
    b=buf.getvalue()
    md=hashlib.md5(b).hexdigest()
    assets[md+'.png']=b
    return dict(name=name,assetId=md,md5ext=md+'.png',bitmapResolution=2,
                dataFormat='png',rotationCenterX=img.width//2,rotationCenterY=img.height//2)

@dataclass
class Block:
    op:str
    ins:dict=field(default_factory=dict)
    fields:dict=field(default_factory=dict)
    mut:dict=None
    shadow:bool=False
    comment:str=None

def B(op,**kw): return Block(op,kw)
def info(b,text): b.comment=text;return b
def var(name):return '$'+name
def arg(name):return Block("argument_reporter_string_number",{},dict(VALUE=[name,None]))
def procdef(code,*argnames):
    assert code.count('%s')==len(argnames)
    keys=[uid() for x in argnames]
    procedures[code]=keys
    proto=Block('procedures_prototype',{}, {},dict(tagName="mutation",children=[],proccode=code,warp="true",
        argumentids=enc(keys),argumentnames=enc(argnames),argumentdefaults=enc(['']*len(keys))),True)
    for k,n in zip(keys,argnames):
        a=arg(n);a.shadow=True
        proto.ins[k]=a
    return B('procedures_definition',custom_block=proto)
procedures={}
def call(code,*vals):
    keys=procedures[code];assert len(keys)==len(vals),code
    return Block('procedures_call',dict(zip(keys,vals)),{},dict(tagName='mutation',children=[],proccode=code,
        warp='true',argumentids=enc(keys)))

class Sprite:
    def __init__(self,name,costumes,x=0,y=0,vis=True,stage=False,initial=0):
        self.obj=dict(isStage=stage,name=name,variables={},lists={},broadcasts={},blocks={},comments={},currentCostume=initial,
            costumes=costumes,sounds=[],volume=100,layerOrder=len(targets))
        if stage: self.obj.update(tempo=60,videoTransparency=50,videoState="off",textToSpeechLanguage=None)
        else:self.obj.update(visible=vis,x=x,y=y,size=100,direction=90,draggable=False,rotationStyle="don't rotate")
        targets.append(self.obj)
        self.blocks=self.obj['blocks']
        self.names={} if stage else globalsym.copy()
        if stage: globalsym.clear()
    def define(self,seq,is_list=False):
        for name,value in seq.items():
            assert name not in self.names,name
            key=uid()
            self.obj['lists' if is_list else 'variables'][key]=[name,value]
            self.names[name]=[name,key]
            if self.obj['isStage']:globalsym[name]=[name,key]
    def script(self,x,y,*blocks):
        id=self.chain(blocks,None)
        self.blocks[id].update(x=x,y=y)
        if 'comment' in self.blocks[id]:
            self.obj['comments'][self.blocks[id]['comment']].update(x=x+655,y=y+8)
    def chain(self,seq,parent):
        first=prev=None
        for v in seq:
            if not v:continue
            new=self.emit(v,prev or parent)
            if prev:self.blocks[prev]['next']=new
            else:first=new
            prev=new
        return first
    def emit(self,b,parent):
        id=uid()
        assert isinstance(b,Block),b
        fields={k:self.names[v] if k in ['VARIABLE','LIST'] else v for k,v in b.fields.items()}
        data=dict(opcode=b.op,next=None,parent=parent,inputs={},fields=fields,shadow=b.shadow,topLevel=parent is None)
        self.blocks[id]=data
        if b.mut:data['mutation']=b.mut
        if b.comment:
            cid=uid()
            self.obj['comments'][cid]=dict(blockId=id,width=325,height=168,minimized=False,text=b.comment)
            data['comment']=cid
        for k,v in b.ins.items():
            if isinstance(v,list):
                if v:data['inputs'][k]=[2,self.chain(v,id)]
                continue
            if isinstance(v,Block) and v.shadow:
                data['inputs'][k]=[1,self.emit(v,id)]
                continue
            if k in ('CONDITION','OPERAND','custom_block') or b.op in ('operator_and','operator_or'):
                data['inputs'][k]=[2,self.emit(v,id)];continue
            typ=10 if k in ('VALUE','ITEM','STRING','STRING1','STRING2','OPERAND1','OPERAND2','QUESTION') or b.op=='procedures_call' else 4
            if b.op in ('data_changevariableby','sound_seteffectto'):typ=4
            if k in ('TIMES','LETTER'):typ=6
            if k=='INDEX':typ=7
            if k=='COLOR':typ=9
            if isinstance(v,Block) or (isinstance(v,str) and v.startswith('$')):
                child=self.emit(v,id) if isinstance(v,Block) else [12,*self.names[v[1:]]]
                if k=='SOUND_MENU':
                    sh=self.emit(Block('sound_sounds_menu',{},dict(SOUND_MENU=[self.obj['sounds'][0]['name'],None]),shadow=True),id)
                elif k=='COSTUME':
                    sh=self.emit(Block('looks_costume',{},dict(COSTUME=[self.obj['costumes'][0]['name'],None]),shadow=True),id)
                elif k=='KEY_OPTION':
                    sh=self.emit(Block('sensing_keyoptions',{},dict(KEY_OPTION=['space',None]),shadow=True),id)
                else:sh=[typ,('' if typ==10 else '1' if typ in (6,7) else '0')]
                data['inputs'][k]=[3,child,sh]
            else:
                data['inputs'][k]=[1,[typ,str(v)]]
        return id

globalsym={}
def save(path):
    data=dict(targets=targets,monitors=[],extensions=['pen'],meta=dict(semver='3.0.0',vm='5.0.300',agent=''))
    js=enc(data).encode()
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('project.json',js)
        for k,v in assets.items(): z.writestr(k,v)
    print(path,len(js),len(assets),'assets',sum(len(t['blocks']) for t in targets),'blocks',path.stat().st_size,'bytes')

def V(n):return '$'+n
def Set(n,v):return Block('data_setvariableto',dict(VALUE=v),dict(VARIABLE=n))
def Inc(n,v=1):return Block('data_changevariableby',dict(VALUE=v),dict(VARIABLE=n))
def Add(n,v):return Block('data_addtolist',dict(ITEM=v),dict(LIST=n))
def Clear(n):return Block('data_deletealloflist',{},dict(LIST=n))
def Put(n,i,v):return Block('data_replaceitemoflist',dict(INDEX=i,ITEM=v),dict(LIST=n))
def Item(n,i):return Block('data_itemoflist',dict(INDEX=i),dict(LIST=n))
def Len(n):return Block('data_lengthoflist',{},dict(LIST=n))
def If(c,a,b=None):return B('control_if_else',CONDITION=c,SUBSTACK=a,SUBSTACK2=b) if b else B('control_if',CONDITION=c,SUBSTACK=a)
def Repeat(n,*a):return B('control_repeat',TIMES=n,SUBSTACK=list(a))
def Until(c,*a):return B('control_repeat_until',CONDITION=c,SUBSTACK=list(a))
def Forever(*a):return B('control_forever',SUBSTACK=list(a))
def Wait(t):return B('control_wait',DURATION=t)
def Flag():return B('event_whenflagclicked')
def Math(f,x):return Block('operator_mathop',dict(NUM=x),dict(OPERATOR=[f,None]))
def Sin(x):return Math('sin',x)
def Cos(x):return Math('cos',x)
def Abs(x):return Math('abs',x)
def Floor(x):return Math('floor',x)
def Ceil(x):return Math('ceiling',x)
def Sqrt(x):return Math('sqrt',x)
def Round(x):return B('operator_round',NUM=x)
def arith(op,a,b):return B('operator_'+op,NUM1=a,NUM2=b)
def Plus(a,b):return arith('add',a,b)
def Sub(a,b):return arith('subtract',a,b)
def Mul(a,b):return arith('multiply',a,b)
def Div(a,b):return arith('divide',a,b)
def Mod(a,b):return arith('mod',a,b)
def Squared(x):return Mul(x,x)
def norm(x,y):return Sqrt(Plus(Squared(x),Squared(y)))
def compare(op,a,b):return B('operator_'+op,OPERAND1=a,OPERAND2=b)
def Eq(a,b):return compare('equals',a,b)
def Lt(a,b):return compare('lt',a,b)
def Gt(a,b):return compare('gt',a,b)
def And(a,b,*other):return compare('and',a, And(b,*other) if other else b)
def Or(a,b,*other):return compare('or',a, Or(b,*other) if other else b)
def Not(a):return B('operator_not',OPERAND=a)
def Join(a,b):return B('operator_join',STRING1=a,STRING2=b)
def Char(i,s):return B('operator_letter_of',LETTER=i,STRING=s)
def Length(s):return B('operator_length',STRING=s)
def Move(x,y):return B('motion_gotoxy',X=x,Y=y)
def Up():return B('pen_penUp')
def Down():return B('pen_penDown')
def Erase():return B('pen_clear')
def Color(c):return B('pen_setPenColorToColor',COLOR=c)
def Size(n):return B('pen_setPenSizeTo',SIZE=n)
def Stamp():return B('pen_stamp')
def Suit(n):return B('looks_switchcostumeto',COSTUME=n)
def Show():return B('looks_show')
def Hide():return B('looks_hide')
def Key(n):return B('sensing_keypressed',KEY_OPTION=Block('sensing_keyoptions',{},dict(KEY_OPTION=[n,None]),shadow=True))
mouseX=B('sensing_mousex')
mouseY=B('sensing_mousey')
pressed=B('sensing_mousedown')

