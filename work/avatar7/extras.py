"""Scratch artwork for project-native dialogs and source notes."""
import vector_ui as ui
from panel import PAPER,WHITE,RULE,INK,SUB,MINT,INDIGO,_logo,_star
from pathlib import Path
ROOT=Path(__file__).parent
papers=[
 ("Denoising Diffusion Probabilistic Models","Jonathan Ho, Ajay Jain, Pieter Abbeel",
 "加州大学伯克利分校","NeurIPS 2020","2006.11239","学习从不同噪声强度的样本中恢复图像。"),
 ("Denoising Diffusion Implicit Models","Jiaming Song, Chenlin Meng, Stefano Ermon",
 "斯坦福大学","ICLR 2021","2010.02502","用确定性 DDIM 更新潜变量与画板上的像素。"),
 ("High-Resolution Image Synthesis with Latent Diffusion Models","Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer",
 "慕尼黑大学、海德堡大学 IWR、Runway","CVPR 2022","2112.10752","参考潜空间扩散思路，在 96 维向量上运行去噪网络。"),
 ("Progressive Distillation for Fast Sampling of Diffusion Models","Tim Salimans, Jonathan Ho",
 "Google Research · Brain 团队","ICLR 2022","2202.00512","采用论文中的速度预测参数化。本版直接训练 12 步模型。")]
def sources():
    return '\n\n'.join(f'{title}\n{names}\n{inst}   /   {pub}\nhttps://arxiv.org/abs/{number}\n{use}'for title,names,inst,pub,number,use in papers)
def line(x,y,t,s=12,col=INK,wt=540,maxw=411,f='sans'):
    while ui.font(s,wt,f).getlength(t)>maxw*ui.S:s-=.2
    ui.label(x,y,t,s,col,wt,'left',f)
def credits(index):
    ui.canvas(480,360,PAPER)
    _logo()
    line(55,26,'致谢与参考',18,INK,735)
    ui.box((385,11,462,41),9,WHITE,'#D4D6F2',1)
    ui.label(423,26,'返回画板',12,INDIGO,635)
    for i,text in enumerate(('项目与数据','去噪与采样','潜空间与速度')):
        x=16+i*151
        ui.box((x,52,x+145,82),8,WHITE,RULE,.75)
        ui.label(x+72.5,67,text,12.6,SUB,635)
    if index==0:
        ui.box((16,94,464,317),10,WHITE,RULE,.75)
        rows=[('模型训练','PyTorch 从头训练，采用 96 维潜空间'),('模型结构','96 → 224 → 224 → 96，12 步 DDIM'),
              ('数据集提供者','《像素绘梦》项目自制，CC0 1.0'),('数据规模','196,608 张原创合成头像，含 8,192 张验证图'),
              ('美术与实现','程序绘制轮廓和色板，Scratch 3 积木实现推理'),('封面绘制','OpenAI 图像生成工具参考旧版种子 000000 绘制')]
        for i,(a,b) in enumerate(rows):
            y=114+i*36.4
            if i:ui.line([(32,y-18),(448,y-18)],'#EDEFFA',.7)
            line(31,y,a,12,INDIGO,625,96);line(135,y,b,12,INK,490,312)
        line(18,337,'论文与研究机构收录在后两页。论文编号和原文链接也附在舞台注释中。',11.4,SUB,515,443)
    else:
        for n,(title,names,inst,pub,number,use) in enumerate(papers[2*index-2:2*index]):
            y=93+n*118
            ui.box((16,y,464,y+110),10,WHITE,RULE,.75)
            line(30,y+15,pub,11.4,INDIGO,650)
            ui.label(450,y+15,'arXiv  '+number,11.8,INDIGO,600,'right','consolab.ttf')
            line(30,y+36,title,13.4,INK,690,420,'seguisb.ttf')
            line(30,y+55,names,11.5,SUB,530,420,'segoeui.ttf')
            line(30,y+74,inst,11.6,SUB,510)
            line(30,y+94,use,11.5,MINT,575,420)
        line(18,338,'机构按论文发表时的作者署名列出。项目模型和数据由本作独立制作。',11.4,SUB,500,443)
    return ui.done(['致谢与参考','去噪与采样论文','潜空间与速度论文'][index])
SUPPORT_TEXT='喜欢这次生成的头像，愿意支持这个项目吗？'
THANKS_TEXT='感谢对本项目的支持！'
def heart(x,y,color,scale=1):
    # Rounded lobes and a small point, in stage coordinates.
    def p(u,v):return f'{x+u*scale:g} {y+v*scale:g}'
    ui._path(f'M{p(0,6)} C{p(-2,4)} {p(-7,.6)} {p(-7,-2.3)} '
             f'C{p(-7,-6.5)} {p(-2.6,-7.5)} {p(0,-4)} '
             f'C{p(2.6,-7.5)} {p(7,-6.5)} {p(7,-2.3)} '
             f'C{p(7,.6)} {p(2,4)} {p(0,6)} Z',color)

def utility(capture):
    ui.canvas(82,32)
    ui.box((1,1,81,31),8,WHITE,RULE,.85)
    if capture:
        for dx in (-1,1):
            for dy in (-1,1):
                ui.line([(17+3*dx,16+6*dy),(17+6*dx,16+6*dy),
                         (17+6*dx,16+3*dy)],INDIGO,1.65)
        ui.dot(17,16,2.45,INDIGO,False,1.35)
    else:
        heart(17,16,INDIGO,.94)
    title='截取头像' if capture else '支持作者'
    ui.label(49,16,title,11.45,INK,600)
    return ui.done(title)

def personal(thanks):
    ui.canvas(480,360)
    ui.box((78,96,402,264),16,WHITE)
    ui.dot(118,127,16,'#EFEEFF')
    heart(118,127,INDIGO,1.15)
    line(144,126,'来自项目作者',16,INK,700)
    if thanks:
        line(105,172,THANKS_TEXT,15,INK,530)
    else:
        first,second=SUPPORT_TEXT.split('，')
        line(105,157,first+'，',14.2,INK,515)
        line(105,179,second,14.2,INK,515)
    for i,txt in enumerate(('取消','确认')):
        x=177+126*i
        ui.box((x-57,204,x+57,240),9,INDIGO if i else '#F0F1FA')
        ui.label(x,222,txt,14,WHITE if i else SUB,640)
    return ui.done('感谢支持' if thanks else '支持本项目',(76,94,328,172))

def dialog(mode):
    ui.canvas(480,360)
    if mode<3:
        ui.box((86,102,394,258),16,WHITE)
        ui.dot(123,142,19,'#EFEEFF')
        share_icon(123,142,INDIGO,1.1)
        line(154,139,'分享图片',17,INK,720)
        line(112,178,['','确认分享这张头像吗？','确认分享这一帧吗？'][mode],14,INK,510)
    else:
        ui.box((74,66,406,261),16,WHITE)
        line(101,90,'请确认',15,INK,690)
        if mode==4:
            for x,ic in [(100,'prev'),(380,'next')]:
                ui.dot(x,151,13,'#EFEEFF')
                ui.icon(ic,x,151,INDIGO)
            ui.label(374,90,'左右翻页',11,SUB,500,'right')
    for i,txt in enumerate(('取消','确认')):
        x=177+126*i
        ui.box((x-57,204,x+57,240),9,INDIGO if i else '#F0F1FA')
        ui.label(x,222,txt,14,WHITE if i else SUB,640)
    return ui.done(['','分享头像确认框','分享过程帧确认框','通用确认框','多页确认框'][mode],
                   (84,100,312,160) if mode<3 else (72,64,336,232))
def anchor():
    ui.canvas(24,24)
    ui.dot(12,12,11,INDIGO)
    _star(12,12,2,WHITE)
    return ui.done('正文锚点')
def share_icon(x,y,c,s=1):
    pts=[(x+5*s,y-5.5*s),(x-5*s,y),(x+5*s,y+5.5*s)]
    ui.line(pts,c,1.6*s)
    for p in pts:ui.dot(*p,2.65*s,c)

import panel
def bg():
    ui.canvas(480,360,PAPER)
    _logo(); line(54,26,'像素绘梦',18.6,INK,735)
    panel._preview()
    return ui.done('头像画板')
def palette(hair,eyes):
    ui.canvas(176,184,PAPER)
    line(4,14,'随机种子',12.8,INK,620)
    ui.label(172,14,'64 × 64',11.5,SUB,600,'right','seguisb.ttf')
    ui.box((4,28,172,62),8,WHITE,'#CDD2E6',1)
    ui.label(17,45,'#',16.2,SUB,550,'center','consolab.ttf')
    ui.line([(140,37),(140,53)],'#E0E4F0',.85)
    ui.icon('pen',156,45,INDIGO)
    for y,txt,colors in [(107,'发色',hair),(163,'瞳色',eyes)]:
        line(4,y-27,txt,13,INK,620)
        panel._auto(18,y)
        for i,c in enumerate(colors):
            x=46+28*i
            ui.dot(x,y,9,panel._color(c))
            if sum(c.to_bytes(3,'big'))>625: ui.dot(x,y,9,'#B7BDD0',False,.75)
    return ui.done('种子与调色板')
def actions():
    ui.canvas(176,38,PAPER)
    for x,t in [(4,'上一个'),(92,'原理')]:
        ui.box((x,4,x+80,34),8,WHITE,RULE,.9)
        ui.label(x+49,19,t,12,INK,555)
    ui.icon('again',21,19,SUB)
    ui.dot(113,19,6,SUB,False,1.3);ui.dot(113,16,.8,SUB)
    ui.line([(113,19),(113,21.5)],SUB,1.3)
    return ui.done('历史与原理')
def toolbar(enabled):
    ui.canvas(324,40,PAPER)
    for i,(x,w,name) in enumerate([(26,52,'DDIM'),(82,49,'设置'),(137,49,'致谢'),(204,72,'分享'),(290,91,'保存图片')]):
        if i==4:x=278
        if i==3:x=191;w=66
        if i==2:x=134;w=42
        if i==1:x=82;w=48
        if i==0:x=27;w=52
        color=(INDIGO if i>=3 or i==0 else INK) if enabled else '#8792AC'
        ui.box((x-w/2,4,x+w/2,36),8,('#EAE9FF' if i==4 else WHITE) if enabled else '#EBEEF6',RULE if enabled and i!=4 else None,.7)
        if i==3:share_icon(x-16,20,color,.82)
        if i==4:
            a=x-28
            ui.line([(a,14),(a,22)],color,1.65)
            ui.line([(a-3,19),(a,22),(a+3,19)],color,1.6)
            ui.line([(a-5,23),(a-5,26),(a+5,26),(a+5,23)],color,1.4)
        ui.label(x+(9 if i>=3 else 0),20,name,12.2 if i else 12.8,color,640,'center','seguisb.ttf' if i==0 else 'sans')
    return ui.done('画板工具' if enabled else '计算中')
def bar_title(title):
    ui.canvas(480,360,PAPER)
    _logo();line(54,26,title,17.6,INK,740)
    ui.box((385,11,462,41),9,WHITE,'#D4D6F2',1)
    ui.label(423,26,'返回画板',12,INDIGO,630)
SELECTORS=[('帧间停留',['快速','标准','慢放']),('过渡动效',['关闭','开启']),('随机时配色',['保留手选','恢复自动']),('脸型偏好',['自动','柔和','偏长','偏圆']),('水平镜像',['关闭','开启'])]
def settings():
    bar_title('生成设置')
    ui.box((16,55,464,292),12,WHITE,RULE,.8)
    for i,(label,opts)in enumerate(SELECTORS):
        y=79+i*47
        line(31,y,label,13,INK,620)
        ui.box((155,y-17,449,y+17),9,'#EFF1F9')
        for j,op in enumerate(opts):
            ui.label(158+(j+.5)*288/len(opts),y,op,12,SUB,545)
    line(19,320,'脸型和镜像在下一次生成时生效。',11.8,SUB,540)
    line(19,339,'按 R 可用相同种子重新计算。',11.5,SUB,500)
    for x,t,c in [(301,'恢复默认',SUB),(404,'重新生成',WHITE)]:
        ui.box((x-48,313,x+48,345),8,WHITE if x==301 else INDIGO,RULE,.65)
        ui.label(x,329,t,12.6,c,610)
    return ui.done('设置')
def select_item(k,j):
    ui.canvas(288//len(SELECTORS[k][1]),30)
    w=288/len(SELECTORS[k][1])
    ui.box((1,1,w-1,29),7,INDIGO)
    ui.label(w/2,15,SELECTORS[k][1][j],12,WHITE,645)
    return ui.done('选择'+SELECTORS[k][1][j])
def ddim():
    bar_title('DDIM 中间值')
    for x,t,den in [(16,'步数','12'),(245,'维度','96')]:
        ui.box((x,54,x+219,95),9,WHITE,RULE,.8)
        line(x+13,74.5,t,12.4,INK,625)
        for u,ic in [(x+73,'prev'),(x+197,'next')]:
            ui.box((u-14,61,u+14,89),7,'#EEEDFF');ui.icon(ic,u,75,INDIGO)
        line(x+135,74.5,'/ '+den,13,SUB,550)
    rows=[['当前信号  α','当前噪声  σ','下一步  α′','下一步  σ′','向量 RMS'],['输入  z','速度  v','无噪估计  z₀','噪声估计  ε','下一步  z′']]
    for k,x in enumerate([16,245]):
        ui.box((x,106,x+219,277),10,WHITE,RULE,.7)
        for i,t in enumerate(rows[k]):
            y=124+i*33.5
            if i:ui.line([(x+13,y-17),(x+205,y-17)],'#EBEDF6',.7)
            line(x+13,y,t,12.2,INK,560,116)
    line(19,295,'z₀ = αz − σv       ε = σz + αv       z′ = α′z₀ + σ′ε',13.8,INDIGO,630,442)
    line(19,319,'左右键切换步数，上下键选择维度。数值来自本次采样，保留 4 位小数。',11.4,SUB,520,444)
    line(19,338,'RMS 表示下一步全部 96 个分量的均方根。',11.4,SUB,510)
    return ui.done('DDIM 中间值')
def numchar(c):
    ui.canvas(10,20)
    ui.label(5,13.7 if c=='.' else 10,c,15,INDIGO,600,'center','consolab.ttf')
    return ui.done('字符'+c)


