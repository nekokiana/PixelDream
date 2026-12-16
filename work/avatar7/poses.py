"""Indexed character plates. Project the face into a local turn, then frame
the figure with a pixel-aligned camera. The output stays exactly 64 x 64."""
import numpy as np
from PIL import Image, ImageDraw

SIDE=80
# camera zoom, head centre x/y, inclination, face turn, mirror
SHOTS=[
 (1,31.5,31.5,0,0,0), (1,31.5,31.5,0,0,1),
 (1.04,30,30,.18,0,0), (.96,33,30,-.13,-1,0),
 (1.12,32,29,-.1,0,0), (1,33,31,0,1,0),
 (1.04,30,29,.11,1,0), (1.02,33,31,-.14,-1,1),
 (.94,30,28.1,.1,-1,1), (1.1,32,29,.04,1,1),
 (1,33,30,-.16,1,0), (1,33,32,0,-1,0),
 (1.02,31,31,0,0,1), (1.02,32,31,-.09,0,1),
 (.87,29,27.8,0,1,0), (.86,33.8,27.9,0,1,1),
 (.89,32,27,.20,-1,0), (.91,31,28,-.21,1,1),
 (.88,31,28.1,0,0,0), (.91,30.8,28,.115,0,1),
 (1.12,28,31,-.06,1,0), (1.1,34,30,.12,-1,0),
 (1.02,30,30,.24,0,1), (1.02,32,30,-.245,0,1),
 (.94,30,29.1,.075,1,0), (.96,34,29,-.08,-1,0)
]

def cameras():
    result=[]
    for z,cx,cy,roll,turn,flip in SHOTS:
        y,x=np.mgrid[:64,:64].astype(float)
        if flip:x=63-x
        # Three discrete shears keep fine outlines connected on diagonal views.
        x-=cx
        y-=cy
        x+=np.rint(np.tan(roll/2)*y)
        y-=np.rint(np.sin(roll)*x)
        x+=np.rint(np.tan(roll/2)*y)
        u=np.floor(32+x/z).astype(int)
        v=np.floor(32+y/z).astype(int)
        # Anchor narrow mouths on complete pixel rows at wide angles.
        if z<1:
            lip_y = (y >= 13*z) & (y < 20*z)
            anchor=round(cy+15.5*z)
            v[lip_y]=(47+np.floor(y[lip_y]+cy-anchor+.5)).astype(int)
        result.append((80*np.clip(v+4,0,79)+np.clip(u+8,0,79)).ravel())
    return np.stack(result)

def turn_features(inks,k,turn):
    """At a turn, shorten the far eye and move the nose towards the profile."""
    if not turn:return inks
    if k==4:
        return np.roll(inks,2*turn,axis=1)
    if k not in (5,6,10):return inks
    src=inks[:,::-1] if turn<0 else inks
    # Move the near eye towards the bridge without increasing its width.
    # Narrow the far eye only at the periphery, leaving the pupil intact.
    dest=np.zeros_like(src)
    dest[:,3:35]=src[:,:32]
    dest[:,35:53]=src[:,[32,33,34,35,37,38,39,40,41,42,43,44,46,47,48,49,50,51]]
    return dest[:,::-1] if turn<0 else dest

def extend_shirt(a,i):
    # The lower 12 rows are visible in the wider portraits.
    b=Image.fromarray(a)
    d=ImageDraw.Draw(b)
    def poly(c,*pts):
        d.polygon([(x+8,y+4)for x,y in pts],fill=c)
    def line(c,*pts):
        d.line([(x+8,y+4)for x,y in pts],fill=c,width=1)
    base=[CD,CW,C,CD,CW,CS,CL,CD,CS,C,DK][i]
    poly(O,(10,63),(53,63),(61,78),(2,78))
    poly(base,(12,63),(51,63),(59,78),(4,78))
    for flip in [False,True]:
        def L(c,*pts):line(c,*[(63-x if flip else x,y)for x,y in pts])
        L(CS if base!=CD else C,(14,65),(16,69),(16,75))
        if i in [0,1,4]:
            L(CL,(14,64),(24,68),(29,69))
            L(CL,(14,65),(24,69),(28,70))
        if i in [2,6]:
            L(CD,(17,64),(24,67),(22,70),(27,75))
            L(W,(29,64),(29,69))
        if i in [3,5,7,10]:
            L(Y,(18,64),(25,69),(30,71))
            L(CS,(19,65),(25,70),(30,72))
    if i in [0,1,4]:
        poly(MP if i!=4 else CS,(28,63),(35,63),(39,72),(32,69),(24,73))
        poly(ML if i!=4 else C,(30,63),(33,63),(37,70),(32,67),(26,70))
        poly(Y,(30,63),(33,63),(32,65),(31,65))
    elif i==8:
        poly(CD,(13,63),(49,63),(43,69),(22,66))
        poly(C,(14,63),(48,63),(42,68),(25,65))
        line(CL,(20,64),(40,66),(44,65))
    else:
        line(Y if i!=2 else CW,(31,63),(31,76))
        line(CL,(32,63),(32,76))
    return np.asarray(b)

def pad(src,layer,number):
    if layer==0:return np.pad(src,((4,12),(8,8)),mode='reflect')
    out=np.zeros((80,80),np.uint8)
    out[4:68,8:72]=src
    if layer==2:return extend_shirt(out,number)
    if layer==10 and number==12:
        out=np.roll(out,(-1,-3),axis=(0,1))
    if layer==10 and number==10:
        out=np.roll(out,3,axis=1)
    if layer==10 and number==16:
        out=np.roll(out,3,axis=0)
    if layer in (1,7,9,10):
        # Taper edge strands and continue cropped sleeves to the bottom.
        for p in range(12):
            row=src[-1].copy()
            if layer in (1,7):
                outline=np.logical_and(row!=0,np.roll(row,1)==0)
                row[outline]=K
            out[68+p,8:72]=row
        if layer==10 and number==12:
            out[67:,6:32]=CS
            out[69:,10:27]=CW
    return out

def prepare(ns,groups):
    globals().update({k:v for k,v in ns.items() if k.isupper() and type(v)==int})
    plates=[]; offsets=np.zeros((len(SHOTS),len(groups)),np.int32)
    for k,variants in enumerate(groups):
        ref={}; plate=[]
        for pose,(_,_,_,_,turn,_) in enumerate(SHOTS):
            if k not in (3,4,5,6,10):turn=0
            if turn not in ref:
                ref[turn]=len(plate)
                for n,src in enumerate(variants):
                    a=turn_features(src,k,turn) if k!=10 or n in (7,8) else src
                    if k==3: a=ns["face"](n,turn)
                    plate.append(pad(a,k,n))
            offsets[pose,k]=ref[turn]
        plates.append(np.stack(plate))
    return plates,offsets


def components(a):
    """Eight-connected ink components on a projected plate."""
    remain=set(zip(*np.nonzero(a)))
    while remain:
        queue=[remain.pop()]
        for y,x in queue:
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    q=(y+dy,x+dx)
                    if q in remain:
                        remain.remove(q)
                        queue.append(q)
        yield queue


def preserve_stroke(src, pixels):
    """Fill only missing bridge pixels between parts of a rasterized lip.
    Work in screen coordinates, then store the corrections on the 80px plate.
    """
    out=src.copy()
    for _ in range(10):
        groups=list(components(out.ravel()[pixels]))
        if len(groups)==1:
            return out
        length,(y,x),(v,u)=min(
            (max(abs(y-v),abs(x-u)),(y,x),(v,u))
            for y,x in groups[0] for segment in groups[1:] for v,u in segment)
        for i in range(1,length):
            k=pixels[round(y+(v-y)*i/length),round(x+(u-x)*i/length)]
            out.flat[k]=MP
    raise ValueError("Lip contour could not be joined")


def refine(plates,offsets,cameras):
    """Store unique corrected component masks. No dependence on seed numbers."""
    banks=list(plates)
    lookup=[]
    for layer,conditions in ((4,1),(5,1),(6,28)):
        unique={}
        masks=[]
        n={4:16,5:32,6:8}[layer]
        ids=np.empty((len(cameras),conditions,n),np.int32)
        for camera,flat in enumerate(cameras):
            look=flat.reshape(64,64)
            for h in range(conditions):
                for code in range(n):
                    src=plates[layer][offsets[camera,layer]+code]
                    if layer==4:
                        result=preserve_stroke(src,look)
                    elif layer==5:
                        # Remove specks detached from the lash by resampling.
                        result=src.copy()
                        for component in components(src.ravel()[look]):
                            if len(component)<3:
                                for y,x in component:
                                    result.flat[look[y,x]]=0
                    else:
                        # Keep coherent strokes under bangs. A single exposed
                        # corner of an eyebrow otherwise reads as a stray dot.
                        hair=plates[8][h]
                        vis=(src.ravel()[look]!=0)&(hair.ravel()[look]==0)
                        result=np.zeros_like(src)
                        for group in components(vis):
                            if len(group)>=4:
                                for y,x in group:
                                    j=look[y,x]
                                    result.flat[j]=src.flat[j]
                    signature=result.tobytes()
                    if signature not in unique:
                        unique[signature]=len(masks)
                        masks.append(result)
                    ids[camera,h,code]=unique[signature]
        banks[layer]=np.stack(masks)
        lookup.append(ids)
    return banks,lookup[0][:,0],lookup[1][:,0],lookup[2]
