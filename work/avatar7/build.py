"""Build a Scratch 3.0 archive with an offline DDIM denoiser, discrete decoder and pixel UI."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from blocks import *
from PIL import Image
import vector_ui as ui, panel, atlas, extras, trace, pairing
import numpy as np

OUT=ROOT.parent.parent/'outputs'
OUT.mkdir(exist_ok=True)
filename=OUT/'像素绘梦1.0·从噪声到头像.sb3'
net=json.loads((ROOT/'run.json').read_text())
assert atlas.SIZES==net['sizes']
D=net['D']; H=net['H']
N=12
assert (D,H)==(96,224) and len(net['A'])==N
groups=atlas.SIZES; nout=sum(groups)
def dec(col):return int.from_bytes(bytes(col),'big')
def info_art():
    from panel import PAPER,INK,SUB,INDIGO,MINT
    ui.canvas(480,360,PAPER)
    def line(x,y,t,s=12,col=INK,w=480):
        ui.label(x,y,t,s,col,w,"left")
    panel._logo()
    line(55,26,'头像是怎样生成的',18,INK,740)
    ui.box((385,11,462,41),9,'#FFFFFF','#D4D6F2',1)
    ui.label(423,26,'返回画板',12,INDIGO,630)
    for n,(t,a,b) in enumerate([
        ('用噪声启动模型','画板上 4,096 个点的红、绿、蓝通道各取一个高斯随机数。','把这 12,288 个数分组求和并归一化，得到 96 维起点。'),
        ('让轮廓慢慢显现','网络每步预测潜变量的变化方向，解码出当前估计的头像。','DDIM 结合这次估计和上一帧的像素，更新整幅图，共 12 步。'),
        ('停下来看看细节','按 P 暂停或继续，按右方向键只走一步。生成后点进度条回看。','按 R 用当前配色重新生成。发色和瞳色的彩色圆点代表自动。')]):
        y=52+75*n
        ui.box((17,y,463,y+68),10,'#FFFFFF','#DFE2F2',.7)
        ui.dot(39,y+21,12,'#EDECFD')
        ui.label(39,y+21,str(n+1),12,INDIGO,720)
        line(61,y+16,t,13,INK,680)
        line(61,y+36,a,11.5,SUB)
        line(61,y+53,b,11.5,SUB)
    line(19,291,'保存头像',12.5,MINT,680)
    line(84,291,'保存和分享将当前画面传给对应积木。按 E 显示 PPM 数据。',11.5)
    line(19,315,'本版使用独立绘制的 CC0 合成数据，共 196,608 张像素头像。',11.5,SUB)
    line(19,335,'点 DDIM 查看采样值，点致谢查看论文、数据和训练说明。',11.5,SUB)
    return ui.done('工作原理')
hairchoices=[0,3,2,1,5]; eyechoices=[0,1,2,3,4]
haircolors=[dec(atlas.PALETTES[0][k][4]) for k in hairchoices]
eyecolors=[dec(atlas.PALETTES[1][k][2]) for k in eyechoices]
# The generated poster is packaged at the native 2x bitmap density of Scratch.
cover=Image.open(OUT/'像素绘梦2·封面.png').convert('RGB')
assert cover.width*3==cover.height*4
stage=Sprite('Stage',[asset('封面',cover.resize((960,720),Image.Resampling.LANCZOS)),extras.bg(),
    asset('截取白底',Image.new('RGB',(960,720),'white'))],stage=True)
restore_id=uid()
stage.obj['broadcasts'][restore_id]='恢复画板'
# Give the VM a redraw boundary even when the only changes are variable writes.
# Otherwise unchanged polling scripts can consume the rest of the 25 ms slice.
stage.script(40,680,info(Flag(),'保持舞台不透明，让计时和输入脚本每帧调度一次，避免静止时重复轮询。'),
    Forever(Block('looks_seteffectto',dict(VALUE=0),dict(EFFECT=['GHOST',None]))))
names='状态 种子 发色 瞳色 暂停 帧号 进度格 模式 页面号 切换目标 换页进度 浮层进度 弹窗结果 弹窗中 弹窗样式 弹窗正文 弹窗页 查看步 查看维度 读数次数 播放速度 过渡动效 换图配色 脸型偏好 镜像选项'
stage.define({name:0 for name in names.split()})
stage.define({'截取中':0,'截取就绪':0})
stage.define({'中间读数':[]},True)
costumes=[]
# The individual square costumes make a mathematically exact 4x enlargement.
suits={}
def tile(col):
    v=dec(col)
    if v not in suits:
        costumes.append(asset(f'色块 {v:06X}',Image.new('RGB',(8,8),tuple(col))))
        suits[v]=len(costumes)
    return suits[v]
inks=[0]*len(costumes);triples=['']*len(costumes)
starts=[];widths=[];sw=[]
for g in atlas.PALETTES:
    starts.append(1+len(sw));widths.append(len(g[0]))
    for pal in g:
        sw.extend(map(tile,pal))
flat=list(map(tile,atlas.CONST))
# An 8-level RGB cube is for the preview only. The sampler retains floating point states.
from itertools import product
noise=[tile(c) for c in product([round(k*255/7) for k in range(8)],repeat=3)]
axes=[[0]*len(inks) for _ in range(3)]
for rgb,index in suits.items():
    assert index==len(inks)+1
    for channel,v0 in zip(axes,rgb.to_bytes(3,'big')):channel.append((v0-127.5))
    inks.append(rgb);triples.append(' '.join(str(d)for d in rgb.to_bytes(3,'big')))
# Encode the raster decoder as runs of nontransparent ink.
runs=[];ystart=[];yend=[];layerstart=[]
for layer in atlas.BANKS:
    layerstart.append(len(ystart)+1)
    for variant in layer:
        ystart.append(1+len(runs))
        px=variant.flatten().tolist()
        j=0
        while j<len(px):
            c=px[j];k=j+1
            while k<len(px) and px[k]==c:k+=1
            if c:
                runs.append((j+1,k-j,c))
            j=k
        yend.append(len(runs))
print('raster table',len(runs),'tiles',len(suits))
z=Sprite('扩散采样与像素画笔',costumes,vis=False)
def vars_(names):z.define({n:0 for n in names.split()})
def lists(**kw):z.define(kw,True)
def v(s):return [V(x)for x in s.split()]
def proc(x,y,code,description,*rows):
    z.script(x,y,info(procdef(code),description),*rows)
def c(s):return call(s)
a,m,sub,div=Plus,Mul,Sub,Div
def plus1(x):return a(1,x)
def inc2(x,n):return a(x,n) if n else x
def to(x,y):return Move(sub(x,240),sub(180,y))
def clickbox(x,y,r,b):
    return And(Gt(mouseX,x-241),Lt(mouseX,r-239),Lt(mouseY,181-y),Gt(mouseY,179-b))
def keystrokes(name):return Key(name)
def ans():return B('sensing_answer')
def del_last(name):return Block('data_deleteoflist',{'INDEX':Len(name)},dict(LIST=name))
def hide_ppm():return Block('data_hidelist',{},dict(LIST='头像 PPM'))
def open_ppm():return Block('data_showlist',{},dict(LIST='头像 PPM'))
vars_('操作锁 单步 构图首项 保留系数 信号系数 角度 噪声甲 噪声乙 量化值 调色索引 速率')
vars_('SVG内容 SVG起点 SVG行 SVG列 SVG位置 SVG当前色 SVG前色 SVG帧偏移')
lists(SVG路径=[],SVG色值=[f'#{int(v):06X}'for v in inks])
vars_('随机状态 步数 工具锁 请求输入 显示数据 上一项')
vars_('行号 列号 权位 偏移 和 维度 半径 分量 当前速度 候选组 组内序 最大值 最优值 色行 色数')
vars_('图层 笔段 终段 笔点 变体 填色 像素序 色块 横格 纵格 字位 除数 选色号 文字 行内位 纹理')
a0=np.array(net['alpha']);s0=np.array(net['sigma'])
keep=s0[1:]/s0[:-1];signal=a0[1:]-keep*a0[:-1]
assert keep[-1]==0 and signal[-1]==1
lists(红场=[],绿场=[],蓝场=[],红色=axes[0],绿色=axes[1],蓝色=axes[2],降噪记录=[],面向偏移=atlas.VARIANTS.reshape(-1).tolist(),
      构图映射=(atlas.MAPS.reshape(-1)+1).tolist(),保留表=keep.tolist(),信号表=signal.tolist())
lists(像素=[],潜变量=[],预测=[],隐层甲=[],隐层乙=[],速度=[],评分=[],编码=[],画布=[],色表=[],历史=[],底图=[],组宽=groups,
      发色色号=hairchoices,瞳色色号=eyechoices,图层首项=layerstart,字形起点=ystart,字形终点=yend,
      笔段位置=[r[0]for r in runs],笔段长度=[r[1]for r in runs],笔段颜色=[r[2] for r in runs],
      色行起点=starts,色行宽度=widths,调色盘=sw,公共色=flat,颜色值=inks,颜色文本=triples,噪声色=noise)
lists(**{'头像 PPM':[]})
for key in ['W1','B1','W2','B2','W3','B3','WC','BC','A','B','P','Q']:
    lists(**{key:[float(f'{x:.8g}')for x in net[key]]})
state,seed,hair,eye,rng,step,lock,ask,export=v('状态 种子 发色 瞳色 随机状态 步数 工具锁 请求输入 显示数据')
i,j,idx,bi,acc,d,r,x,vel=v('行号 列号 权位 偏移 和 维度 半径 分量 当前速度')
gi,off,best,pick,row,num=v('候选组 组内序 最大值 最优值 色行 色数')
layer,run,last,pt,variant,pcol,pix,ink,xx,yy,di,unit,choice,txt,il,tex=v('图层 笔段 终段 笔点 变体 填色 像素序 色块 横格 纵格 字位 除数 选色号 文字 行内位 纹理')
sc=V('上一项')
pause,act,single,frame,offset,carry,coef,angle,z1,z2,quant,ci,rate=v('暂停 操作锁 单步 帧号 构图首项 保留系数 信号系数 角度 噪声甲 噪声乙 量化值 调色索引 速率')
reset_trace,record_trace,inspect_trace=trace.install(z,net)
vars_('弹窗选择 弹窗总页 弹窗操作 弹窗偏移 动画时钟 页面来源 设置行 记录脸型 记录镜像 展示用图层 镜像列')
lists(停留秒数=[0,0.056,0.44],帧缓冲=[],偏好脸型=[0,1,4])
page,fade,modal,result,kind,mp,setting,fx,behave,profile,mirror=v('页面号 浮层进度 弹窗中 弹窗结果 弹窗样式 弹窗页 播放速度 过渡动效 换图配色 脸型偏好 镜像选项')
showstep,showdim=v('查看步 查看维度')
def normal(block):
    if block.op=='procedures_definition':block.ins['custom_block'].mut['warp']='false'
    else:block.mut['warp']='false'
    return block
def direct(code,*args):return normal(call(code,*args))
def unwarp(x,y,code,doc,*rows):
    z.script(x,y,info(normal(procdef(code)),doc),*rows)
def waituntil(cond):return B('control_wait_until',CONDITION=cond)

def size(p):return B('looks_setsizeto',SIZE=p)
def draw_progress(k):return [Set('进度格',k)]
def draw_mode(k):return [Set('模式',k)]
def draw_save():return []

def hook(code,x,y):
    stub=normal(procdef(code,'SVG文本'))
    z.script(x,y,info(stub,'在这里接入插件。参数“SVG文本”是完整的 64 × 64 SVG 源码，可直接作为 .svg 文件内容。此定义特意留空。'))
    return direct(code,V('SVG内容'))
save_call=hook('保存图片 %s',-1690,-450)
share_call=hook('分享图片 %s',-1690,-225)
capturing=V('截取中')
unwarp(-1690,-1220,'截取头像','在这个空积木下面接截屏扩展。函数开始时头像已经在白底上居中。截取完成后调用「恢复画板」，或从扩展广播同名消息。')
def backdrop(name):
    return B('looks_switchbackdropto',BACKDROP=Block('looks_backdrops',{},dict(BACKDROP=[name,None]),shadow=True))
svg,begin,sy,sx,sp,cur,old,fo=v('SVG内容 SVG起点 SVG行 SVG列 SVG位置 SVG当前色 SVG前色 SVG帧偏移')
def concat(*values):
    if len(values)==1:return values[0]
    half=len(values)//2
    return Join(concat(*values[:half]),concat(*values[half:]))
def flush_segment():
    return Put('SVG路径',old,concat(Item('SVG路径',old),'M',begin,' ',sy,'h',sub(sx,begin),'v1H',begin,'Z'))
svg_head='<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64" shape-rendering="crispEdges">'
proc(16100,50,'编码当前画面为 SVG','按行寻找同色段，同一颜色的段合写为一条填充路径。坐标均为整数，只有当前图的像素，不含操作面板、外链或脚本。回看时读取帧缓存。',
    Clear('SVG路径'),Repeat(len(inks),Add('SVG路径','')),
    Set('SVG位置',1),Set('SVG行',0),Set('SVG帧偏移',m(4096,frame)),
    Repeat(64,Set('SVG前色',0),Set('SVG列',0),
        Repeat(64,
            If(Eq(state,4),[Set('SVG当前色',Item('降噪记录',a(fo,sp)))],[Set('SVG当前色',Item('底图',sp))]),
            If(Not(Eq(cur,old)),[If(Gt(old,0),[flush_segment()]),Set('SVG起点',sx),Set('SVG前色',cur)]),
            Inc('SVG位置'),Inc('SVG列')),
        flush_segment(),Inc('SVG行')),
    Set('SVG内容',svg_head),Set('SVG位置',1),
    Repeat(len(inks),
        If(Gt(Length(Item('SVG路径',sp)),0),[
          Set('SVG内容',concat(svg,'<path fill="',Item('SVG色值',sp),'" d="',Item('SVG路径',sp),'"/>'))]),
        Inc('SVG位置')),
    Set('SVG内容',Join(svg,'</svg>')),Clear('SVG路径'))
proc(40,50,'刷新面板','画笔仅用于实时计算的 64 × 64 像素。按钮、数字、页面和提示都有独立的矢量造型。',Erase(),Hide(),size(100))
# The unrounded state is measured in RGB intensity units relative to mid-grey.
# Each of the 96 disjoint groups contributes 128 independent normals to the latent.
SIGMA=76
channels=['红','绿','蓝']
def fill(channel):
    return Repeat(32,Set('和',0),Repeat(64,
      Set('随机状态',Mod(m(rng,48271),2147483647)),Set('半径',Sqrt(m(-2,Math('ln',div(rng,2147483647))))),
      Set('随机状态',Mod(m(rng,48271),2147483647)),Set('角度',m(360,div(rng,2147483647))),
      Set('噪声甲',m(r,Cos(angle))),Set('噪声乙',m(r,Sin(angle))),
      Add(channel+'场',m(SIGMA,z1)),Add(channel+'场',m(SIGMA,z2)),Inc('和',a(z1,z2))),
      Add('潜变量',div(acc,128**.5)))
def quantize(channel):
    return [Set('量化值',Round(a(3.5,m(7/255,Item(channel+'场',pix))))),
            If(Lt(quant,0),[Set('量化值',0)],[If(Gt(quant,7),[Set('量化值',7)])]),
            Set('调色索引',a(m(8,ci),quant))]
def display():
    return [Set('调色索引',0),*[b for ch in channels for b in quantize(ch)],
            Set('色块',Item('噪声色',plus1(ci))),Add('降噪记录',ink)]
def stamp_pixel():
    return If(Not(Eq(Item('底图',pix),ink)),[
        Put('底图',pix,ink),Put('像素',pix,Item('颜色值',ink)),
        If(Not(Eq(tex,ink)),[Suit(ink),Set('纹理',ink)]),Move(xx,yy),Stamp()])
def grid(*body):
    return [Set('像素序',1),Set('纵格',120),Set('纹理',0),
         Repeat(64,Set('横格',-218),Repeat(64,*body,
           Inc('横格',4),Inc('像素序')),Inc('纵格',-4))]
# Read only the current frame's color indices. Never write to the diffusion
# buffers or change 状态 / 帧号 when relocating the image.
# 360 / 64 = 45 / 8. Stamp the 6px square at each rounded boundary.
# Subsequent squares cover a 1px overlap when a cell is only 5px wide.
lists(眼形映射=atlas.EYE_INDEX.ravel().tolist(),嘴形映射=atlas.LIP_INDEX.ravel().tolist(),眉形映射=atlas.BROW_INDEX.ravel().tolist())
lists(截取网格=[(45*k+4)//8 for k in range(64)])
relocate='重放画面 %s'
is_full=Eq(arg('截取模式'),1)
z.script(14350,2350,info(procdef(relocate,'截取模式'),
    '参数 1 用于居中截取，0 恢复画板。截取时将每个像素边界对齐到整数，铺满舞台中央 360 × 360，避免出现缝隙。'),
    c('刷新面板'),If(is_full,[size(150)]),Set('像素序',1),Set('纹理',0),Set('行号',1),Set('偏移',m(4096,frame)),
    Repeat(64,Set('列号',1),If(is_full,[Set('纵格',sub(177,Item('截取网格',i)))],[Set('纵格',sub(124,m(4,i)))]),
       Repeat(64,If(is_full,[Set('横格',sub(Item('截取网格',j),177))],[Set('横格',sub(m(4,j),222))]),
        If(Eq(state,4),[Set('色块',Item('降噪记录',a(bi,pix)))],[Set('色块',Item('底图',pix))]),
        If(Not(Eq(tex,ink)),[Suit(ink),Set('纹理',ink)]),Move(xx,yy),Stamp(),
        Inc('列号'),Inc('像素序')),Inc('行号')))
proc(-475,-1220,'恢复画板','在截取完成时回调一次，恢复同一帧和原配色。重复调用无副作用。',
    If(Eq(capturing,1),[Set('截取就绪',0),backdrop('头像画板'),call(relocate,0),
                        Set('工具锁',1),Set('截取中',0)]))
z.script(-1690,-925,info(Block('event_whenbroadcastreceived',{},dict(BROADCAST_OPTION=['恢复画板',restore_id])),
    '其他角色或异步扩展也可广播「恢复画板」，由此处执行同一个回调。'),c('恢复画板'))
unwarp(14350,3720,'进入截取模式','等待界面隐藏并完成刷新再运行插件。空积木返回不会退出，直到收到恢复回调。',
    Set('截取就绪',0),Set('截取中',1),backdrop('截取白底'),call(relocate,1),
    Wait(0),Wait(0),
    If(Eq(capturing,1),[Set('截取就绪',1),direct('截取头像'),waituntil(Eq(capturing,0))]),
    Set('工具锁',1))
proc(40,3400,'提交整帧','集中提交一幅完整画面，只盖与上一帧颜色不同的方块。分批计算时仍能显示完整的上一帧。',
    *grid(Set('色块',Item('帧缓冲',pix)),stamp_pixel()))
proc(40,4130,'量化初始场','按行记录第零步噪声的颜色。',Set('像素序',1),Clear('帧缓冲'),
    Repeat(4096,*display(),Add('帧缓冲',ink),Inc('像素序')))
for ch_idx,ch in enumerate(channels):
    proc(1850+ch_idx*1050,3630,'抽样'+ch+'场','计算 '+ch+' 通道的噪声和对应的 32 个潜变量。',fill(ch))
proc(40,5010,'复位缓冲','分配 4096 个像素，清空上一次的采样数据。',
    *[Clear(n)for n in ['像素','底图','画布','潜变量','头像 PPM','红场','绿场','蓝场','降噪记录']],
    Repeat(6400,Add('画布',0)),Repeat(4096,Add('像素',0),Add('底图',0)))
unwarp(40,1150,'初始噪声','用 Park–Miller 和 Box–Muller 生成 12,288 个标准正态数。每 128 个求和除以 √128，正好给网络 96 个标准正态输入。屏幕和网络使用同一份噪声。',
    Set('状态',1),*reset_trace,Set('记录脸型',profile),Set('记录镜像',mirror),Set('步数',0),Set('速率',0),Set('操作锁',1),Set('帧号',-1),Set('显示数据',0),Set('暂停',0),Set('单步',0),hide_ppm(),*draw_mode(0),*draw_progress(0),
    c('复位缓冲'),Set('随机状态',plus1(seed)),
    *[b for ch in channels for b in (c('抽样'+ch+'场'),Wait(0))],
    c('量化初始场'),Wait(0),c('刷新面板'),c('提交整帧'),Set('帧号',0))
def dot(items):
    if len(items)==1:return items[0]
    return a(dot(items[:len(items)//2]),dot(items[len(items)//2:]))
def dense(x0,y0,name,src,dst,kind,cols,rows,relu=True,temporal=True):
    wt='W'+kind;bt='B'+kind
    assert len(net[wt])==rows*cols
    assert len(net[bt])==rows*(N if temporal else 1)
    width=8
    assert cols%width==0
    formula=dot([m(Item(wt,inc2(idx,k)),Item(src,inc2(j,k)))for k in range(width)])
    proc(x0,y0,name,f'{src} → {dst}。{rows} 行 × {cols} 列，权重按行连续存储，每批做八次乘加。'+('每步有独立偏置。'if temporal else '输出各组的解码评分。')+('负数截为零。'if relu else ''),
      Clear(dst),Set('权位',1),Set('偏移',plus1(m(sub(step,1),rows))if temporal else 1),
      Repeat(rows,Set('和',Item(bt,bi)),Set('列号',1),
        Repeat(cols//width,Inc('和',formula),Inc('权位',width),Inc('列号',width)),
        If(Lt(acc,0),[Set('和',0)]) if relu else None,Add(dst,acc),Inc('偏移')))
dense(1850,50,'去噪层甲','潜变量','隐层甲','1',D,H)
dense(1850,850,'去噪层乙','隐层甲','隐层乙','2',H,H)
dense(1850,1650,'估计速度','隐层乙','速度','3',H,D,False)
dense(1850,2450,'解码参数','预测','评分','C',D,nout,False,False)
proc(5850,50,'推进扩散','R 为神经网络预测的速度。每一步计算当前无噪估计 P·x + Q·R，再将潜变量更新为 A·x + B·R。最后一步二者相等。系数来自训练时的 DDIM 时刻表。',
   c('估计速度'),Clear('预测'),Set('维度',1),
   Repeat(D,Set('分量',Item('潜变量',d)),Set('当前速度',Item('速度',d)),
    Add('预测',a(m(Item('P',step),x),m(Item('Q',step),vel))),Put('潜变量',d,a(m(Item('A',step),x),m(Item('B',step),vel))),Inc('维度')))
def conditional_scores():
    offsets,weights=[],[]
    for src,dest,table in pairing.load():
        assert table.shape==(groups[src],groups[dest])
        offsets.append((src+1,dest+1,1+sum(groups[:dest]),1+len(weights)))
        weights.extend(table.ravel().tolist())
    lists(搭配权重=weights,搭配依据=[q[0]for q in offsets],搭配目标=[q[1]for q in offsets],
          评分起点=[q[2]for q in offsets],搭配起点=[q[3]for q in offsets])
    vars_('搭配序 搭配值')
    ix,value=v('搭配序 搭配值')
    proc(5850,3600,'协调表情与造型','根据眼形调整嘴和眉的评分，根据前发调整后发、鬓发和发饰，再结合动作选择构图。每组选项的分数修正来自训练数据中的搭配频率。',
         Set('搭配序',1),Repeat(len(offsets),Set('候选组',Item('搭配目标',ix)),Set('行号',Item('评分起点',ix)),
         Set('偏移',a(Item('搭配起点',ix),m(Item('组宽',gi),Item('编码',Item('搭配依据',ix))))),
         Set('最大值',-1e20),Set('组内序',0),
         Repeat(Item('组宽',gi),Set('搭配值',a(Item('评分',i),Item('搭配权重',bi))),
             If(Gt(value,best),[Set('最大值',value),Set('最优值',off)]),Inc('组内序'),Inc('行号'),Inc('偏移')),
         Put('编码',gi,pick),Inc('搭配序')))
conditional_scores()
proc(5850,1060,'选择轮廓与配色','先用线性投影读取 17 组评分，再用搭配权重调整其中 6 组，最后按用户的手动配色更新色表。',
     c('解码参数'),Clear('编码'),Set('候选组',1),Set('行号',1),
     Repeat(len(groups),Set('最大值',-1e20),Set('组内序',0),
      Repeat(Item('组宽',gi),If(Gt(Item('评分',i),best),[Set('最大值',Item('评分',i)),Set('最优值',off)]),Inc('组内序'),Inc('行号')),
      Add('编码',pick),Inc('候选组')),c('协调表情与造型'))
proc(5850,1950,'配色','发色、瞳色、背景、肤色、衣着分别映射到带明暗层次的色阶。第零个按钮使用神经网络的结果。',
     Clear('色表'),Set('候选组',1),Repeat(5,Set('选色号',Item('编码',gi)),
        If(And(Eq(gi,1),Gt(hair,0)),[Set('选色号',Item('发色色号',hair))]),
        If(And(Eq(gi,2),Gt(eye,0)),[Set('选色号',Item('瞳色色号',eye))]),
        Set('色数',Item('色行宽度',gi)),Set('色行',a(Item('色行起点',gi),m(choice,num))),
        Repeat(num,Add('色表',Item('调色盘',row)),Inc('色行')),Inc('候选组')),
     Set('色行',1),Repeat(len(flat),Add('色表',Item('公共色',row)),Inc('色行')))
proc(7300,50,'解码像素图','按面向移动下巴和五官。嘴形映射保留旋转后的连笔，眼形和眉形映射清除睫毛与刘海下方的孤立残点。然后逐层合成 80 × 80 工作画布，预留头部旋转和肩部空间。按镜头位置取 64 × 64 像素输出。',
    Set('图层',1),Repeat(len(atlas.PLATES),
      Set('展示用图层',Item('编码',a(5,layer))),
      If(And(Eq(layer,4),Gt(V('记录脸型'),0)),[Set('展示用图层',Item('偏好脸型',V('记录脸型')))]),
      Set('变体',a(a(Item('图层首项',layer),V('展示用图层')),Item('面向偏移',a(m(len(atlas.PLATES),Item('编码',len(groups))),layer)))),
      If(Eq(layer,5),[Set('变体',a(Item('图层首项',5),Item('嘴形映射',plus1(a(m(16,Item('编码',17)),Item('编码',10))))))]),
      If(Eq(layer,6),[Set('变体',a(Item('图层首项',6),Item('眼形映射',plus1(a(m(32,Item('编码',17)),Item('编码',11))))))]),
      If(Eq(layer,7),[Set('变体',a(Item('图层首项',7),Item('眉形映射',plus1(a(m(8,a(m(28,Item('编码',17)),Item('编码',14))),Item('编码',12))))))]),
      Set('笔段',Item('字形起点',variant)),Set('终段',Item('字形终点',variant)),
      Until(Gt(run,last),Set('笔点',Item('笔段位置',run)),Set('填色',Item('笔段颜色',run)),
        Repeat(Item('笔段长度',run),Put('画布',pt,pcol),Inc('笔点')),Inc('笔段')),Inc('图层')))
def color_source():
    return Set('色块',Item('色表',Item('画布',Item('构图映射',a(offset,a(pix,m(V('记录镜像'),sub(63,m(2,Mod(sub(pix,1),64))))))))))
def advance_rgb(ch):
    return Put(ch+'场',pix,a(m(carry,Item(ch+'场',pix)),m(coef,Item(ch+'色',ink))))
proc(12450,50,'更新三色像素场','按上一步 RGB 场计算 2,048 个新像素。保留浮点精度，预览用 8 级量化，最后一步用原始色板。',
    Repeat(2048,color_source(),*[advance_rgb(ch)for ch in channels],
          If(Lt(step,N),display()),Add('帧缓冲',ink),Inc('像素序')))
proc(12450,1850,'准备像素场','DDIM 确定性更新。保留系数乘当前值，再加信号系数乘本步头像预测。两半使用相同参数。',
    c('配色'),Set('构图首项',m(4096,Item('编码',len(groups)))),
    Set('保留系数',Item('保留表',step)),Set('信号系数',Item('信号表',step)),
    Clear('帧缓冲'),Set('像素序',1))
proc(7300,1080,'绘制像素','完成后换色不重新采样。按最终构图映射进行取样，画笔放大 4 倍显示 64 × 64 个像素。按 R 使用新配色重新运行所有步骤。',
    c('配色'),*grid(color_source(),stamp_pixel()))
proc(7300,2000,'重画当前头像','换色、返回画板时保留已有轮廓。进度条回看的是上次采样过程。',c('刷新面板'),Clear('底图'),Repeat(4096,Add('底图',0)),c('绘制像素'),Set('帧号',N),Set('状态',2),*draw_mode(2),*draw_save(),*draw_progress(N+1),Clear('头像 PPM'))
proc(7300,2600,'导出颜色列表','按 E 显示或收起标准 P3 纯文本 PPM。每行四个 RGB 三元组，复制或用 Scratch 编辑器右键导出该列表。用 .ppm 扩展名即可离线读取。',
     If(Eq(export,1),[hide_ppm(),Set('显示数据',0)],[Clear('头像 PPM'),Add('头像 PPM','P3'),Add('头像 PPM','64 64'),Add('头像 PPM','255'),Set('像素序',1),
      Repeat(1024,Set('文字',Item('颜色文本',Item('底图',pix))),Inc('像素序'),
       Repeat(3,Set('文字',Join(Join(txt,' '),Item('颜色文本',Item('底图',pix)))),Inc('像素序')),Add('头像 PPM',txt)),
      Set('显示数据',1),open_ppm()]))

proc(9000,50,'记录历史','保存种子以及当时的手动发色和瞳色。上一个会还原这三项，重新通过网络推理。',
     If(Gt(Len('历史'),99),[Block('data_deleteoflist',dict(INDEX=1),dict(LIST='历史'))]),
     Add('历史',a(m(100,seed),a(m(1000000000,V('记录脸型')),a(m(100000000,V('记录镜像')),a(m(10,hair),eye))))))
unwarp(9000,650,'上一张','回到前一张结果。初次使用还没有历史记录时，保持原画面。',
     If(Gt(Len('历史'),0),[Set('上一项',Item('历史',Len('历史'))),del_last('历史'),
        Set('种子',Mod(Floor(div(sc,100)),1000000)),Set('脸型偏好',Mod(Floor(div(sc,1000000000)),10)),Set('镜像选项',Mod(Floor(div(sc,100000000)),10)),Set('发色',Mod(Floor(div(sc,10)),10)),Set('瞳色',Mod(sc,10)),direct('初始噪声')]))
unwarp(9000,1380,'新种子','随机选择与当前种子不同的六位数字。只在此处使用 Scratch 随机数。',
     c('记录历史'),If(Eq(behave,1),[Set('发色',0),Set('瞳色',0)]),Set('种子',Mod(a(seed,B('operator_random',FROM=1,TO=999999)),1000000)),direct('初始噪声'))
proc(9000,2950,'校验数字','在同一帧内检查输入，最多读六个字符。',
    Set('行号',1),Set('候选组',0),If(And(Gt(Length(ans()),0),Lt(Length(ans()),7)),[
      Set('候选组',1),Repeat(Length(ans()),
      If(Not(B('operator_contains',STRING1='0123456789',STRING2=Char(i,ans()))),[Set('候选组',0)]),Inc('行号'))]))
unwarp(9000,1950,'校验种子','只接收 1 到 6 个十进制数字。留空或无效输入保留原图，允许 000000。',
    c('校验数字'),If(Eq(gi,1),[
       If(Not(Eq(seed,ans())),[c('记录历史')]),Set('种子',a(0,ans())),direct('初始噪声')]),
    Set('请求输入',0),Set('工具锁',1))
def tapkey(key,box):
    return Or(Key(key),And(pressed,clickbox(*box)))
def tint(name,v0,y):
    return If(And(pressed,clickbox(297,y-13,463,y+13)),[Set('选色号',Round(div(sub(mouseX,70),28))),If(Not(Eq(v0,choice)),[Set(name,choice),c('重画当前头像')])])
cursor=Round(div(sub(mouseX,-142),14))
timeline=And(pressed,clickbox(20,323,276,351))
proc(14350,50,'回看一帧','只缓存本次运行产生的前 12 幅画面，不改变最终颜色列表和导出结果。第 13 个点恢复成图。',
     If(Lt(frame,0),[Set('帧号',0)]),
     If(Gt(frame,N-1),[c('重画当前头像')],[
         Set('状态',4),Set('偏移',m(4096,frame)),*draw_mode(3),
         *grid(Set('色块',Item('降噪记录',a(bi,pix))),Suit(ink),Move(xx,yy),Stamp()),*draw_progress(frame)]))
proc(14350,1380,'选择回看位置','点击进度条或使用左右方向键。点击头像返回成图。',
    If(timeline,[Set('帧号',cursor),c('回看一帧')],[
       If(Key('left arrow'),[Inc('帧号',-1),c('回看一帧')],[
          If(Key('right arrow'),[Inc('帧号'),c('回看一帧')],[c('重画当前头像')])])]))
clock=V('动画时钟')
def now():return B('sensing_timer')
def ease(opening):
    # Time-based easing. Lead by 12 ms so that even the press tick is visible.
    duration=.275 if opening else .217
    elapsed=sub(now(),clock)
    t=div(elapsed,duration)
    e=m(100,Sin(m(90,t))) if opening else m(50,a(1,Cos(m(180,t))))
    return [If(Eq(fx,1),[Set('动画时钟',sub(now(),.012)),
            Until(Not(Lt(elapsed,duration)),Set('浮层进度',e))]),
            Set('浮层进度',100 if opening else 0)]
unwarp(16900,50,'弹出面板','按实际经过时间计算正弦缓出，点击当帧开始。遮罩独立固定，只有卡片随进度移动。',*ease(True))
unwarp(16900,950,'收起面板','用余弦缓入缓出，关闭后才移除遮罩。',*ease(False))
def half(start):
    elapsed=sub(now(),clock)
    return If(Eq(fx,1),[Set('动画时钟',sub(now(),.016)),
      Until(Not(Lt(elapsed,.112)),Set('换页进度',a(start,m(25,sub(1,Cos(m(180,div(elapsed,.112)))))))),
      Set('换页进度',start+50)])
unwarp(16900,3050,'切换前半段','先淡出旧内容，再切换数据。',Set('换页进度',0),half(0))
unwarp(16900,3780,'切换后半段','在遮盖层下更新造型，然后平滑显示新内容。',half(50),Set('换页进度',100))
def slide(*rows):return [direct('切换前半段'),*rows,direct('切换后半段')]
tab='切换致谢页 %s'
z.script(16900,4580,info(normal(procdef(tab,'下一页')),'标签滑块与正文同时移动。'),
    If(Not(Eq(page,arg('下一页'))),[Set('切换目标',arg('下一页')),*slide(Set('页面号',V('切换目标')))]))
def click(*box):return And(pressed,clickbox(*box))
def downup(neg,pos):
    return Or(Key(neg),click(*pos))
def idlekey():
    return Not(Or(pressed,Key('enter'),Key('x'),Key('left arrow'),Key('right arrow')))
prevtext=downup('left arrow',(83,132,118,170))
nexttext=downup('right arrow',(362,132,397,170))
confirm=downup('enter',(246,204,360,240))
cancel=downup('x',(120,204,234,240))
cmd='弹窗 %s'
body=arg('显示文本')
vars_('完整提示')
pageclip=V('弹窗偏移')
proc(16840,1990,'取得一页提示','通用弹窗按每页 22 个字符分段，支持左右翻页。',Set('弹窗正文',''),
     Set('弹窗偏移',plus1(m(22,sub(mp,1)))),Repeat(22,Set('弹窗正文',Join(V('弹窗正文'),Char(pageclip,V('完整提示')))),Inc('弹窗偏移')))

prompt1='确认分享这张头像吗？';prompt2='确认分享这一帧吗？'
z.script(18400,50,info(normal(procdef(cmd,'显示文本')),'两条作者文案和分享提示各有专用矢量造型。其余文本支持左右翻页。函数结束后读取全局变量「弹窗结果」，确认 1，取消 0。'),
    waituntil(And(Eq(modal,0),Eq(capturing,0))),Set('弹窗选择',-1),Set('弹窗结果',0),Set('弹窗页',1),
    Set('完整提示',Join('',body)),Set('弹窗总页',Ceil(div(Length(body),22))),
    Set('弹窗样式',3),If(Gt(V('弹窗总页'),1),[Set('弹窗样式',4)]),
    If(Eq(body,prompt1),[Set('弹窗样式',1)]),If(Eq(body,prompt2),[Set('弹窗样式',2)]),
    If(Eq(body,extras.SUPPORT_TEXT),[Set('弹窗样式',5)]),If(Eq(body,extras.THANKS_TEXT),[Set('弹窗样式',6)]),
    If(Gt(kind,4),[Set('弹窗总页',1),Set('弹窗正文',body)],[c('取得一页提示')]),
    Set('浮层进度',0),Set('弹窗中',1),direct('弹出面板'),waituntil(idlekey()),
    Until(Gt(V('弹窗选择'),-1),
      If(confirm,[Set('弹窗选择',1)],[If(cancel,[Set('弹窗选择',0)],[
         If(And(Gt(mp,1),prevtext),[*slide(Inc('弹窗页',-1),c('取得一页提示')),waituntil(idlekey())]),
         If(And(Lt(mp,V('弹窗总页')),nexttext),[*slide(Inc('弹窗页'),c('取得一页提示')),waituntil(idlekey())])]) ])),
    Set('弹窗结果',V('弹窗选择')),direct('收起面板'),waituntil(idlekey()),Set('弹窗中',0),Set('工具锁',1))
unwarp(875,-1220,'支持作者','按钮调用示例。第一句确认后才调用第二句。每次弹窗函数返回时都可以立即读取「弹窗结果」。',
    direct(cmd,extras.SUPPORT_TEXT),If(Eq(result,1),[direct(cmd,extras.THANKS_TEXT)]))
def share():
    return [If(Eq(state,4),[direct(cmd,prompt2)],[direct(cmd,prompt1)]),
            If(Eq(result,1),[c('编码当前画面为 SVG'),share_call])]
defaults=[Set('播放速度',1),Set('过渡动效',1),Set('换图配色',0),Set('脸型偏好',0),Set('镜像选项',0)]
def inspect():
    return [*inspect_trace,Inc('读数次数')]
def openpage(n,status):
    return [Set('页面来源',state),Set('状态',status),Set('切换目标',2),Set('页面号',n),Set('浮层进度',0),
            *([Set('查看步',12),If(And(Eq(V('页面来源'),4),Gt(frame,0)),[Set('查看步',frame)]),*inspect()] if n==6 else []),
            direct('弹出面板')]
def closepage():
    return [direct('收起面板'),Set('页面号',0),Set('状态',V('页面来源'))]
def dd_change(name,target,amount,limit,key,box):
    return If(downup(key,box),slide(Set(name,plus1(Mod(a(sub(target,1),amount),limit))),*inspect()))
def choice_tab(n):
    return If(click(16+151*n,52,161+151*n,82),[direct(tab,n+2)])
options=['播放速度','过渡动效','换图配色','脸型偏好','镜像选项']
def option(i):
    y=79+47*i
    n=len(extras.SELECTORS[i][1])
    return If(click(158,y-17,445,y+17),[Set(options[i],Floor(div(a(mouseX,82),288//n)))])
unwarp(24400,50,'页面操作','左右键切换 DDIM 步数，上下键选择潜变量维度。可切换论文和生成设置。',Set('工具锁',1),
    If(Or(click(384,10,464,43),Key('i'),Key('space'),And(Eq(page,1),pressed)),closepage(),[
       If(Eq(page,6),[
          dd_change('查看步',showstep,-1,12,'left arrow',(74,59,104,91)),
          dd_change('查看步',showstep,1,12,'right arrow',(198,59,228,91)),
          dd_change('查看维度',showdim,-1,96,'down arrow',(303,59,333,91)),
          dd_change('查看维度',showdim,1,96,'up arrow',(427,59,457,91))],[
         If(Eq(page,5),[
            *[option(i)for i in range(5)],If(click(253,313,349,345),defaults),
            If(click(356,313,452,345),[*closepage(),direct('初始噪声')])],[
            If(Gt(page,1),[*[choice_tab(n)for n in range(3)],
               If(Key('left arrow'),[direct(tab,a(2,Mod(sub(page,3),3)))]),
               If(Key('right arrow'),[direct(tab,a(2,Mod(sub(page,1),3)))])])])])]))
def chain(options,tail):
    for condition,do in reversed(options):
        tail=[If(condition,do,tail)]
    return tail
unwarp(26300,50,'画板操作','所有页面和确认流程都在同一条主线程按顺序完成，避免点击穿透。',Set('工具锁',1),
   *chain([
     (Gt(page,0),[direct('页面操作')]),
     (Eq(export,1),[If(Or(Key('e'),Key('space'),And(pressed,clickbox(287,1,479,358))),[c('导出颜色列表')])]),
     (click(372,9,464,43),[c('编码当前画面为 SVG'),save_call]),
     (click(298,9,364,43),share()),
     (click(296,322,376,352),[direct('进入截取模式')]),
     (click(384,322,464,352),[direct('支持作者')]),
     (Or(Key('d'),click(141,9,193,43)),openpage(6,7)),
     (Or(Key('g'),click(198,9,246,43)),openpage(5,6)),
     (Or(Key('c'),click(253,9,295,43)),openpage(2,5)),
     (Or(Eq(state,4),timeline),[c('选择回看位置')]),
     (Key('r'),[direct('初始噪声')]),
     (Key('e'),[c('导出颜色列表')]),
     (tapkey('i',panel.INFO_BOX),openpage(1,3)),
     (tapkey('s',panel.SEED_BOX),[Set('请求输入',1)]),
     (tapkey('space',panel.GENERATE_BOX),[direct('新种子')]),
     (tapkey('left arrow',panel.PREVIOUS_BOX),[direct('上一张')])],
     [tint('发色',hair,159),tint('瞳色',eye,215)]))

unwarp(10700,2220,'生成一步','推进网络和像素两条采样路径。每次显示更新后的带噪像素，不提前显示对成图的猜测。第 12 步残余噪声为零。',
     Set('单步',0),Inc('步数'),c('去噪层甲'),c('去噪层乙'),Wait(0),c('推进扩散'),*record_trace,Wait(0),
     c('选择轮廓与配色'),c('解码像素图'),c('准备像素场'),Wait(0),
     c('更新三色像素场'),Wait(0),c('更新三色像素场'),Wait(0),c('提交整帧'),
     If(Eq(step,N),[Set('暂停',0),*draw_mode(2),*draw_save(),*draw_progress(N+1),Set('帧号',N),Set('状态',2)],
        [*draw_progress(step),Set('帧号',step)]))
keys=Or(pressed,*[Key(k)for k in ('space','s','r','left arrow','right arrow','up arrow','down arrow','i','e','d','g','c')])
def onkey(key):
    return Block('event_whenkeypressed',{},dict(KEY_OPTION=[key,None]))
def pause_toggle():
    return [Set('暂停',sub(1,pause)),Set('单步',0)]
z.script(-1690,100,info(Flag(),'像素绘梦 1.0   /   从噪声到头像\n左上方保留保存和分享积木，可接入自己的插件。通用弹窗在右侧，结果写入全局“弹窗结果”。'),
    Hide(),Set('截取中',0),Set('截取就绪',0),Set('弹窗中',0),Set('弹窗结果',0),Set('页面号',0),Set('切换目标',2),Set('换页进度',100),Set('浮层进度',0),Set('查看步',1),Set('查看维度',1),Set('读数次数',0),*defaults,
    backdrop('头像画板'),
    Set('工具锁',0),Set('发色',0),Set('瞳色',0),Set('请求输入',0),Clear('历史'),Set('种子',B('operator_random',FROM=0,TO=999999)),direct('初始噪声'),
    Forever(If(Eq(state,1),[
       If(Not(Eq(rate,pause)),[Set('速率',pause),*draw_mode(pause)]),Wait(Item('停留秒数',plus1(setting))),If(Or(Eq(pause,0),Eq(single,1)),[direct('生成一步')])],[
       If(And(Eq(modal,0),Eq(capturing,0)),[If(keys,[If(Eq(lock,0),[direct('画板操作')])],[Set('工具锁',0)])]),
       If(Eq(ask,1),[B('sensing_askandwait',QUESTION='输入 0 到 999999 的整数。留空保留当前头像。'),direct('校验种子')])])))

# Independent event hats change flags only. All stamping stays in the main thread.
z.script(-1690,1350,onkey('p'),If(Eq(state,1),pause_toggle()))
z.script(-1690,1750,onkey('right arrow'),If(Eq(state,1),[Set('暂停',1),Set('单步',1)]))
z.script(-1690,2150,Flag(),Set('操作锁',1),Forever(If(pressed,[
  If(And(Eq(state,1),Eq(act,0)),[Set('工具锁',1),If(clickbox(*panel.GENERATE_BOX),pause_toggle())]),Set('操作锁',1)
  ],[Set('操作锁',0)])))
def comment(cx,cy,width,h,t):
    stage.obj['comments'][uid()]={'blockId':None,'x':cx,'y':cy,'width':width,'height':h,'minimized':False,'text':t}
comment(40,38,495,435,"""像素绘梦 1.0   /   从噪声到头像
点绿旗随机取种子。生成过程中按 P 或点击暂停按钮，按右箭头单步。结束后点进度条回看任意帧，可用左右箭头翻帧。点头像返回成图。
在成图页按空格随机，S 指定种子，左方向键回上一张，I 查看原理，R 用当前颜色重算本图。色环可覆盖模型配色，彩色圆点恢复自动。换色只改成图，进度条保留最近一次的真实采样记录。
点击 DDIM 查看各步数据。设置包括播放速度、过渡动效、随机时配色、脸型和镜像。保存图片与分享图片两个积木接收当前图的 SVG，函数体留空。分享会先弹窗确认。按 E 可打开成图 PPM 列表，右键导出并改用 .ppm 扩展名。
运行只用标准 Scratch 3 和官方画笔，无需网络。本文件不含训练集图像或预制降噪帧。""")
comment(560,38,530,550,"""十二步确定性采样
初始 RGB 场来自 12,288 个高斯随机数。每 128 个归一化求和，作为网络的 96 个潜变量。每一步利用当前状态估计速度，更新潜变量，并从本步的无噪估计解码出结构化的头像预测。
训练时，卷积编码器从 RGB 学习 96 维特征，监督信号为 17 个绘画属性。速度网络 96 → 224 → 224 → 96 使用两层 ReLU。解码器结合线性评分和搭配权重，选出 5 组配色、11 组像素轮廓和 1 组构图。成图受这些选项限制。
设 α=cos θ、σ=sin θ，θ 从 π/2 降至 0。给定当前像素场 x 和本步的头像估计 u，残余噪声 ε = (x − αu) / σ。下一帧 x′ = α′u + σ′ε。保留表存 σ′/σ，信号表存 α′ − ασ′/σ。每步用上一帧的浮点数计算。预览量化到 512 色，成图用原色。
网络负责潜空间速度，像素空间使用解码结果作为条件，按确定性 DDIM 公式递推。没有另外训练像素级 U-Net。""")
comment(1110,38,490,340,"""数据集与授权
本版使用程序绘制的原创 64 × 64 像素头像，造型、色板和构图在本地生成。196,608 张中 188,416 张用于训练，8,192 张用于验证。
合成图像及标签以 CC0 1.0 提供。
https://creativecommons.org/publicdomain/zero/1.0/
训练过程在桌面环境离线完成。SB3 内置训练后的推理权重和绘图字典，推理、像素更新、画面绘制均在积木中完成。""")
comment(1650,38,680,800,'参考论文及用途\n\n'+extras.sources())
import roles
roles.install(info_art(),haircolors,eyecolors)
# The hidden pen driver must run before the actors, which read its progress.
# Scratch scans green-flag hats from the top layer down. Pen marks stay below UI.
for order,obj in enumerate([stage.obj,*targets[2:],z.obj]):
    obj['layerOrder']=order
# Keep the capture hook, restore callback and the dialog example near the origin.
for node in [*z.blocks.values(),*z.obj['comments'].values()]:
    if 'x' in node:
        node['x']+=1730
        node['y']+=1260
# Define one standard list monitor that can be shown explicitly with E.
key=z.names['头像 PPM'][1]
mon=dict(id=key,mode='list',opcode='data_listcontents',params={'LIST':'头像 PPM'},spriteName=z.obj['name'],value=[],
        width=268,height=305,x=12,y=40,visible=False)
project=dict(targets=targets,monitors=[mon],extensions=['pen'],meta=dict(semver='3.0.0',vm='5.0.300',agent=''))
src=enc(project).encode('utf8')
assert len(src)<5_000_000
assert not [n for n,x in z.obj['lists'].values() if len(x)>200000]
with zipfile.ZipFile(filename,'w',zipfile.ZIP_DEFLATED,compresslevel=9)as file:
    file.writestr('project.json',src)
    for name,data in assets.items():file.writestr(name,data)
print('built',filename,len(src),len(z.blocks),filename.stat().st_size)

