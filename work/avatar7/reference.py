"""Independent NumPy sampler for verifying every Scratch pen frame, including noise."""
from pathlib import Path
import json, math, io, zipfile
from functools import lru_cache
import numpy as np
from PIL import Image
import atlas, pairing

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent.parent/'outputs'
SB=OUT/'像素绘梦1.0·从噪声到头像.sb3'
N=12

# 48271**k mod (2**31-1). Multiplication by seed+1 commutes with this recurrence.
prime=2147483647
powers=np.fromiter((pow(48271,i+1,prime) for i in range(12288)),np.int64)
def start(seed):
    uniform=(powers*(int(seed)+1)%prime).astype(np.float64)/prime
    radius=np.sqrt(-2*np.log(uniform[::2]))
    angle=2*math.pi*uniform[1::2]
    g=(radius[:,None]*np.stack([np.cos(angle),np.sin(angle)],1).round(10)).ravel()
    return g.reshape(96,128).sum(axis=1)/np.sqrt(128),g.reshape(3,64,64).transpose(1,2,0)*76

@lru_cache(None)
def readnet():
    net=json.loads((ROOT/'run.json').read_text('utf8'))
    assert net['sizes']==atlas.SIZES
    params={}
    for k in ['1','2','3','C']:
        b=np.array(net['B'+k]).reshape(1 if k=='C' else N,-1)
        params[k]=(np.array(net['W'+k]).reshape(b.shape[1],-1),b)
    def linear(x,layer,t):
        w,b=params[layer]
        return w@x+b[t]
    return net,linear

def trajectory(seed):
    net,fc=readnet()
    x,rgb=start(seed)
    seq=[]
    for t in range(N):
        a=np.maximum(0,fc(x,'1',t))
        b=np.maximum(0,fc(a,'2',t))
        v=fc(b,'3',t)
        estimate=net['P'][t]*x+net['Q'][t]*v
        x=net['A'][t]*x+net['B'][t]*v
        logits=fc(estimate,'C',0)
        seq.append(pairing.select(logits,net['sizes']))
    return rgb,np.array(seq)
def denoise(seed):
    return trajectory(seed)[1][-1]
def preview(rgb):
    bins=np.clip(np.floor(4+rgb*(7/255)),0,7)
    return np.round(bins*(255/7)).astype('uint8')
def compute(seed):
    current,labels=trajectory(seed)
    predicted=atlas.render(labels)
    frames=[preview(current)]
    # Derive the next state via the residual, independently from Scratch's coefficient tables.
    theta=np.linspace(np.pi/2,0,N+1)
    for i,clean in enumerate(predicted):
        image=clean-127.5
        epsilon=(current-np.cos(theta[i])*image)/np.sin(theta[i])
        current=np.cos(theta[i+1])*image+np.sin(theta[i+1])*epsilon
        frames.append(preview(current) if i<N-1 else np.rint(current+127.5).astype('uint8'))
    return np.stack(frames),labels

def fetch(file):
    d=json.loads(file.read_text('utf8'))
    v=np.asarray(d['pixels'],np.uint32).reshape(64,64)
    p=np.stack([v>>16,v>>8&255,v&255],2).astype('uint8')
    frames,labels=compute(int(d['seed']))
    np.testing.assert_array_equal(p,frames[-1],err_msg=file.name)
    np.testing.assert_array_equal(p,np.array(Image.open(file.with_suffix('.png'))))
    directory=file.parent/'frames'/file.stem
    if directory.exists():
        for i,frame in enumerate(frames):
            png=directory/f'{i:02}.png'
            np.testing.assert_array_equal(np.array(Image.open(png)),frame,err_msg=str(png))
    return d,p
def replay(archive,scene):
    @lru_cache(None)
    def getimage(md,scale):
        if md.endswith('.svg'):
            import subprocess
            return Image.open(io.BytesIO(subprocess.check_output(['rsvg-convert','-z','2','-f','png'],input=archive.read(md)))).convert('RGBA')
        src=Image.open(io.BytesIO(archive.read(md))).convert('RGBA')
        if scale!=100:return src.resize((round(src.width*scale/100),round(src.height*scale/100)),0)
        return src
    stage=getimage(scene['stage']['md5ext'],100).copy()
    for s in scene['strokes']:
        assert s['type']=='stamp'
        im=getimage(s['md5ext'],s['size']); x,y=round(2*(240+s['x'])-im.width*.5),round(2*(180-s['y'])-im.height*.5)
        stage.alpha_composite(im,(x,y))
    return stage

def check(folder):
    path=ROOT/folder
    runs=json.loads((path/'summary.json').read_text('utf8'))['runs']
    buf=[];seeds=[];elapsed=[];nf=0
    with zipfile.ZipFile(SB) as archive:
        for run in runs:
            file=path/(run['name']+'.json')
            d,px=fetch(file);buf.append(px);seeds.append(int(d['seed']));elapsed.append(d['elapsedMs'])
            nf+=run.get('frameCount',0)
            strokes=file.with_suffix('.stage.json')
            if strokes.exists():
                s=replay(archive,json.loads(strokes.read_text('utf8')))
                raster=np.asarray(s)[116:628,40:552,:3]
                np.testing.assert_array_equal(raster,np.repeat(np.repeat(px,8,axis=0),8,axis=1))
                s.save(path/(file.stem+'.screen.png'))
    print(len(runs),'verified,',nf,'total frames,',len(set(seeds)),'seeds, mean',np.mean(elapsed),'ms')
    atlas.contact(buf,'verify.png',cols=5,s=3)
    return buf,seeds

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:check(sys.argv[1])
    else:
        ids=[61745,42,0,1,2,7,9,10,37,100,233,520,777,888,1024,2026,2027,123456,654321,999999]
        atlas.contact(atlas.render(np.stack([denoise(i)for i in ids])),'seeds.png')

