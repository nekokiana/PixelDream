"""Vector interface rendered as native, independently movable Scratch sprites."""
from blocks import *
import panel, extras
import vector_ui as ui
from PIL import Image
def at(x,y):return Move(Sub(x,240),Sub(180,y))
def ghost(v):return Block('looks_seteffectto',dict(VALUE=v),dict(EFFECT=['GHOST',None]))
def prop(x):return B('looks_setsizeto',SIZE=x)
def waiting(condition):return B('control_wait_until',CONDITION=condition)
def visibility(c,condition):
    c.script(40,1350,Flag(),Hide(),Forever(waiting(condition),Show(),waiting(Not(condition)),Hide()))
def fixed(name,costume,x,y):
    c=Sprite(name,[costume],x=x-240,y=180-y,vis=False)
    visibility(c,Eq(V('截取中'),0))
    return c
def selector(name,cs,x,y,index,condition=None):
    c=Sprite(name,cs,x=x-240,y=180-y,vis=False)
    c.define({'编号':-1})
    c.script(40,40,Flag(),Set('编号',-1),Forever(If(Not(Eq(V('编号'),index)),[
        Set('编号',index),Suit(V('编号'))])))
    visibility(c,condition if condition is not None else Eq(V('截取中'),0))
    return c
def glide(c,x,y,stage_layer=False):
    # Store the actual current position as the next origin so rapid clicks
    # interrupt a gliding selection without snapping back to its first keyframe.
    goal,current,origin,t=[V(v)for v in ['目标位置','横位置','起始位置','滑行时刻']]
    c.define({'目标位置':0,'横位置':0,'起始位置':0,'滑行时刻':1,'起滑秒数':0})
    eased=Mul(.5,Sub(1,Cos(Mul(180,t))))
    yy=y
    c.script(40,520,Flag(),Set('横位置',x),Set('目标位置',x),Set('滑行时刻',1),at(x,yy),
        Forever(
          If(Not(Eq(x,goal)),[Set('起始位置',current),Set('滑行时刻',0),Set('目标位置',x),
                              Set('起滑秒数',Sub(B('sensing_timer'),.017))]),
          If(Lt(t,1),[
            Set('滑行时刻',Div(Sub(B('sensing_timer'),V('起滑秒数')),.235)),
            If(Or(Eq(V('过渡动效'),0),Gt(t,1)),[Set('滑行时刻',1)]),
            Set('横位置',Plus(origin,Mul(eased,Sub(goal,origin))))]),
          If(Or(Not(Eq(B('motion_xposition'),Sub(current,240))),Not(Eq(B('motion_yposition'),Sub(180,yy)))),[at(current,yy)])))
def card(name,costumes,enabled,num):
    if name=='页面':
        # The small registration mark establishes the temporary zoom. Scratch
        # normally clamps the set-size block on a stage-sized costume to 150%.
        costumes.append(dict(extras.anchor(),name='全屏预览定位点'))
    c=Sprite(name,costumes,vis=False)
    fade=V('浮层进度')
    c.define({'上一造型':-1,'上次进度':-1})
    # Cache the vector skins at the actual stage resolution. Schedule one
    # invisible costume between samples, never several full pages per tick.
    warm=[]
    sequence=[5,6,2,3,4,1] if name=='页面' else list(range(1,len(costumes)+1))
    for i,index in enumerate(sequence):
        n=i+({'页面':0,'弹窗':6,'支持请求':7,'感谢弹窗':8}[name])
        warm.extend([waiting(Or(Gt(V('帧号'),n-1),Eq(V('状态'),2))),
                  If(Eq(V('状态'),1),[Wait(0),Suit(index),ghost(100),Show(),Wait(0),Hide()])])
    if name=='页面':
        # Request the 4x MIP of the two heavy dashboards even in small-stage
        # mode. They share the existing vector skins, no duplicate bitmaps.
        for n,index in [(10,5),(11,6)]:
            warm.extend([waiting(Or(Gt(V('帧号'),n-1),Eq(V('状态'),2))),
                If(Eq(V('状态'),1),[Wait(0),Suit(7),prop(210),Suit(index),
                                  ghost(100),Show(),Wait(0),Hide(),prop(100)])])
    move=[Move(0,Mul(-.105,Sub(100,fade)))] if name!='页面' else []
    c.script(40,40,info(Flag(),'生成第一张图时分步预热矢量造型，减轻首次点击时的渲染开销。'),
        Hide(),Move(0,0),prop(100),*warm,Set('上一造型',-1),Set('上次进度',-1),
        Forever(If(enabled,[
          If(Not(Eq(num,V('上一造型'))),[Suit(num),Set('上一造型',num)]),
          If(Not(Eq(fade,V('上次进度'))),[
             ghost(Sub(100,fade)),*move,Set('上次进度',fade),Show()])],
          [If(Gt(V('上次进度'),-1),[Hide(),Set('上次进度',-1)])])))
    return c
def numerals():
    # All 74 glyphs come from copies of one 12-costume sprite. The renderer keeps
    # the type outlines sharp when stage resolution changes.
    c=Sprite('DDIM 数字',[extras.numchar(s) for s in '0123456789.-'],vis=False)
    rows=[];xs=[];ys=[];cols=[]
    for i in range(12):
        n=2 if i>=10 else 7
        x=[215,215,215,215,444,444,444,444,444,215,136,365][i]
        y=(124+33.5*[0,1,2,3,0,1,2,3,4,4][i]) if i<10 else 75
        for j in range(n):
            rows.append(i+1);xs.append(x-j*9);ys.append(y);cols.append(j)
    c.define({'字行':rows,'横坐标':xs,'纵坐标':ys,'右起位数':cols},True)
    c.define({'字形序':0,'数据行':0,'数字串':'','字形':'','版本':-1})
    k,row,t,ch,rev=[V(n)for n in ('字形序','数据行','数字串','字形','版本')]
    active=And(Eq(V('页面号'),6),Gt(V('浮层进度'),0))
    c.define({'已显示透明度':-1})
    c.script(1660,40,B('control_start_as_clone'),Set('已显示透明度',-1),Forever(
        waiting(And(active,Not(Eq(V('已显示透明度'),V('浮层进度'))))),
        Set('已显示透明度',V('浮层进度')),ghost(Sub(100,V('浮层进度'))),
        at(Item('横坐标',k),Item('纵坐标',k))))
    make=B('control_create_clone_of',CLONE_OPTION=Block('control_create_clone_of_menu',{},dict(CLONE_OPTION=['_myself_',None]),shadow=True))
    c.script(40,40,procdef('初始化数字'),Set('字形序',0),Repeat(len(rows),Inc('字形序'),make))
    active=And(Eq(V('页面号'),6),Gt(V('浮层进度'),0))
    c.script(40,490,Flag(),Hide(),waiting(Eq(V('页面号'),6)),call('初始化数字'))
    c.script(780,40,B('control_start_as_clone'),Hide(),
      Set('数据行',Item('字行',k)),at(Item('横坐标',k),Item('纵坐标',k)),
      Forever(waiting(active),Set('版本',V('读数次数')),
        If(Gt(row,10),[If(Eq(row,11),[Set('数字串',Join('',V('查看步')))],[Set('数字串',Join('',V('查看维度')))])],
           [Set('数字串',Item('中间读数',row))]),
        Set('字形',Char(Sub(Length(t),Item('右起位数',k)),t)),
        If(Eq(ch,''),[Hide()],[If(Eq(ch,'.'),[Suit(11)],[If(Eq(ch,'-'),[Suit(12)],[Suit(Plus(1,ch))])]),Show()]),
        waiting(Or(Not(active),Not(Eq(rev,V('读数次数'))))),If(Not(active),[Hide()])))
def install(info_page,haircolors,eyecolors):
    page,modal,fx,mode,kind=[V(x)for x in ('页面号','弹窗中','过渡动效','模式','弹窗样式')]
    fixed('调色板',extras.palette(haircolors,eyecolors),380,144)
    fixed('历史与原理',extras.actions(),380,299)
    digits=[panel._digit(d)for d in range(10)]
    for i in range(6):
        x=Plus(1,Mod(Floor(Div(V('种子'),10**(5-i))),10))
        selector('种子'+str(i+1),digits,327+14*i,97,x)
    for n,y in (('发色',159),('瞳色',215)):
        glide(fixed(n+'色环',panel._selection(),310,y),Plus(310,Mul(28,V(n))),y)
    selector('进度条',[panel._progress(i)for i in range(14)],148,337,Plus(1,V('进度格')))
    selector('工具栏',[extras.toolbar(False),extras.toolbar(True)],302,26,Plus(1,Gt(V('状态'),1)))
    selector('快捷键',[panel.hint(i)for i in range(2)],380,337,Plus(Mod(mode,2),1),
             And(Eq(V('截取中'),0),Lt(mode,2)))
    for capture,x,name in [(True,336,'截取头像按钮'),(False,424,'支持作者按钮')]:
        action=Sprite(name,[extras.utility(capture)],x=x-240,y=-157,vis=False)
        visibility(action,And(Eq(V('截取中'),0),Gt(mode,1)))
        action.define({'缩放':100,'目标比例':100})
        hit=And(Eq(page,0),Eq(modal,0),Eq(V('截取中'),0),Eq(fx,1),Gt(mode,1),
                Lt(Abs(Sub(mouseX,x-240)),40),Lt(Abs(Plus(mouseY,157)),15))
        diff=Sub(V('目标比例'),V('缩放'))
        action.script(40,45,Flag(),Set('缩放',100),prop(100),Forever(
            If(hit,[If(pressed,[Set('目标比例',95)],[Set('目标比例',102)])],[Set('目标比例',100)]),
            If(Not(Eq(diff,0)),[If(Lt(Abs(diff),.12),[Set('缩放',V('目标比例'))],
                    [Inc('缩放',Mul(.48,diff))]),prop(V('缩放'))])))
    button=selector('生成按钮',[panel.mode(i)for i in range(4)],380,257,Plus(mode,1))
    hover=And(Eq(page,0),Eq(modal,0),Gt(mouseX,56),Lt(mouseX,224),Lt(mouseY,-58),Gt(mouseY,-96))
    button.define({'按钮目标':100,'按钮比例':100})
    diff=Sub(V('按钮目标'),V('按钮比例'))
    button.script(40,480,Flag(),Set('按钮比例',100),prop(100),Forever(
        If(And(Eq(fx,1),hover),[If(pressed,[Set('按钮目标',96)],[Set('按钮目标',102.4)])],[Set('按钮目标',100)]),
        If(Not(Eq(diff,0)),[If(Lt(Abs(diff),.1),[Set('按钮比例',V('按钮目标'))],[Inc('按钮比例',Mul(.4,diff))]),prop(V('按钮比例'))])))
    card('页面',[info_page,*[extras.credits(i)for i in range(3)],extras.settings(),extras.ddim()],Gt(page,0),page)
    tabs=[]
    for txt in ['项目与数据','去噪与采样','潜空间与速度']:
        ui.canvas(146,30);ui.box((.5,0,145.5,30),8,extras.INDIGO)
        ui.label(73,15,txt,12.6,extras.WHITE,635)
        tabs.append(ui.done(txt))
    pill=Sprite('致谢标签',tabs,vis=False)
    pill.define({'当前标签':-1,'可见度':-1})
    pill.script(45,45,Flag(),Hide(),Set('当前标签',-1),Set('可见度',-1),Forever(
       If(And(Gt(page,1),Lt(page,5)),[
          If(Not(Eq(V('可见度'),V('浮层进度'))),[Set('可见度',V('浮层进度')),ghost(Sub(100,V('可见度')))]),
          If(Not(Eq(V('当前标签'),page)),[Set('当前标签',page),Suit(Sub(page,1)),Show()])],
          [If(Gt(V('当前标签'),-1),[Set('当前标签',-1),Set('可见度',-1),Hide()])])))
    glide(pill,Plus(88.5,Mul(151,Sub(V('切换目标'),2))),67,True)
    for i,n in enumerate(['播放速度','过渡动效','换图配色','脸型偏好','镜像选项']):
        count=len(extras.SELECTORS[i][1])
        x=Plus(158,Mul(288/count,Plus(.5,V(n))))
        marker=Sprite('设置·'+n,[extras.select_item(i,j)for j in range(count)],vis=False)
        marker.define({'当前选项':-1,'可见度':-1})
        marker.script(40,40,Flag(),Hide(),Set('当前选项',-1),Set('可见度',-1),Forever(
            If(Eq(page,5),[
               If(Not(Eq(V('可见度'),V('浮层进度'))),[Set('可见度',V('浮层进度')),ghost(Sub(100,V('可见度')))]),
               If(Not(Eq(V('当前选项'),V(n))),[Set('当前选项',V(n)),Suit(Plus(1,V(n))),Show()])],
               [If(Gt(V('当前选项'),-1),[Set('当前选项',-1),Set('可见度',-1),Hide()])])))
        glide(marker,x,79+i*47,True)
    numerals()
    # Only the changing content is covered. The navigation and formula remain still.
    # Only flat, axis-aligned masks use bitmap skins. A full-stage SVG for a
    # solid fill would force a new screen-sized SVG raster on first display.
    sheet=Image.new('RGBA',(960,720))
    sheet.paste(extras.PAPER,(0,174,960,720))
    paper=asset('论文正文过渡',sheet)
    sheet=Image.new('RGBA',(960,720))
    for k in [0,1]:
        bx=16+229*k
        sheet.paste(extras.WHITE,(2*(bx+92),116,2*(bx+126),182))
        for j in range(5):
            y=248+67*j
            sheet.paste(extras.WHITE,(2*(bx+124),y-26,2*(bx+212),y+26))
    mask=Sprite('内容渐变',[paper,asset('采样值过渡',sheet)],vis=False)
    progress=V('换页进度')
    mask.define({'记录进度':-1})
    mask.script(35,40,Flag(),Hide(),Set('记录进度',-1),
        Forever(If(And(Gt(page,1),Lt(progress,100)),[
           If(Not(Eq(V('记录进度'),progress)),[Set('记录进度',progress),
             If(Eq(page,6),[Suit(2)],[Suit(1)]),ghost(Abs(Sub(100,Mul(2,progress)))),Show()])],
           [If(Gt(V('记录进度'),-1),[Hide(),Set('记录进度',-1)])])))
    curtain=Sprite('弹窗遮罩',[asset('全屏遮罩',Image.new('RGBA',(960,720),(17,23,55,128)))],vis=False)
    curtain.script(40,40,info(Flag(),'从弹窗开始到收起完毕始终盖住舞台。透明度写入造型，只移动上方的卡片。'),
        Hide(),Move(0,0),ghost(0),Forever(waiting(Eq(modal,1)),Show(),waiting(Eq(modal,0)),Hide()))
    card('弹窗',[extras.dialog(i)for i in range(1,5)],And(Eq(modal,1),Lt(kind,5)),kind)
    card('支持请求',[extras.personal(False)],And(Eq(modal,1),Eq(kind,5)),1)
    card('感谢弹窗',[extras.personal(True)],And(Eq(modal,1),Eq(kind,6)),1)
    bubble=Sprite('弹窗文字',[extras.anchor()],x=-105,y=-4,vis=False)
    enabled=And(Eq(modal,1),Gt(kind,2),Lt(kind,5),Gt(V('浮层进度'),55))
    bubble.define({'上次位置':-1})
    bubble.script(40,850,Flag(),Set('上次位置',-1),Forever(
       If(And(enabled,Not(Eq(V('上次位置'),progress))),[
          Set('上次位置',progress),ghost(Mul(.9,Sub(100,Abs(Sub(100,Mul(2,progress)))))),
          Move(Sub(-105,Mul(8,Sin(Mul(3.6,progress)))),-4)])))
    bubble.define({'显示页':-1})
    bubble.script(40,40,Flag(),Hide(),Set('显示页',-1),Forever(
      If(enabled,[If(Not(Eq(V('显示页'),V('弹窗页'))),[
         Show(),B('looks_say',MESSAGE=V('弹窗正文')),Set('显示页',V('弹窗页'))])],
        [If(Gt(V('显示页'),-1),[B('looks_say',MESSAGE=''),Hide(),Set('显示页',-1)])])))

