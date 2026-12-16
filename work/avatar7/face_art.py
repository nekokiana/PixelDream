"""Indexed pixel art for the 64 px portrait decoder. All coordinates are native."""

SIZES = (9, 16, 32, 8)


def install(ns):
    # Bind paint keys by name to allow the atlas to own every RGB ramp.
    keys = "Ink K D S M H L G I J E U T A B F R FH CD CS C CL CW W O BN MP ML MH Y YD GR SL DK"
    globals().update({k: ns[k] for k in keys.split()})
    ns.update(face=face, mouth=mouth, eyes=eyes, brow=brow)


# Outline from temple to chin. The paired centre pixels join at x=31/32.
JAW = [
    [(13,37),(14,42),(16,46),(21,51),(27,54),(30,55),(31,55)],
    [(13,38),(14,44),(18,49),(24,53),(29,55),(31,55)],
    [(12,36),(14,43),(17,47),(22,51),(28,54),(31,54)],
    [(13,37),(14,42),(17,47),(21,51),(26,54),(30,56),(31,56)],
    [(12,38),(13,43),(16,48),(21,52),(27,54),(31,54)],
    [(13,38),(15,45),(18,49),(23,53),(29,55),(31,55)],
    [(13,36),(14,43),(18,49),(24,53),(29,55),(31,55)],
    [(12,38),(14,44),(17,48),(23,52),(28,54),(31,54)],
    [(13,36),(14,42),(17,48),(22,51),(27,53),(30,54),(31,54)]
]


def face(k, turn=0):
    q = Ink()
    for side in q.reflect():
        # At the cheeks the skull stays put. A mild turn shifts the point of
        # the chin toward the near edge of the silhouette, under the mouth.
        direction = -turn if side else turn
        jaw = [(x + direction * (int(y >= 46) + int(y >= 51)), y)
               for x,y in JAW[k]]
        profile = [(32,9),(15,18)] + jaw
        if k == 3:
            q.p(BN,(17,37),(2,31),(5,39),(9,43),(14,45),(18,43))
            q.p(F,(16,37),(4,33),(6,39),(10,43),(15,44),(17,42))
            q.p(B,(14,39),(6,35),(9,41),(13,43))
            q.l(A,(8,37),(11,39),(10,41))
            q.e(YD,9,43,1)
            q.r(Y,9,44,9,46)
            q.star(C,9,48,2)
        else:
            q.e(BN,13,38,5,6)
            q.e(F,13,38,4,5)
            q.e(B,13,39,2,3)
            q.l(A,(10,38),(11,36),(14,37),(12,40))
            if k in (0,4):
                q.e(CD,11,44,1)
                q.r(Y,11,43,11,45)
            if k == 5 and not side:
                q.r(O,9,42,11,43)
                q.r(GR,10,42,10,42)
            if k == 1:
                q.e(YD,12,44,1)
                q.star(Y,12,47,2)
            if k == 6 and side:
                q.e(CD,11,44,2)
                q.e(CL,11,44,1)
                q.r(W,11,44,11,44)
                q.l(Y,(11,46),(11,48))
                q.e(C,11,49,1)
        q.p(BN,*profile)
        q.p(B,*[(min(x+1,32+2*direction),y-int(y>=50)) for x,y in profile])
        q.p(F,*[(min(x+(2 if y<43 else 1),32+2*direction),y-int(y>=44)) for x,y in profile])
        q.l(BN,*jaw)
    # Keep the cheeks bare. A short nose accent lives between the two irises.
    # Fill the common forehead once after both cheeks. This avoids an
    # outline pixel leaking from the mirrored edge on three-quarter views.
    q.r(F,27,19,36,40)
    nose=31+3*turn
    if k in (1,5,6):
        q.r(B,nose,42,nose+1,42)
        q.r(FH,nose+1,41,nose+1,41)
    else:
        q.r(B,nose,42,nose,42)
    return q()


def mouth(k):
    q = Ink()
    line = {
        0: [(28,45),(29,46),(30,47),(33,47),(34,46),(35,45)],
        1: [(29,48),(30,47),(33,47),(34,48)],
        2: [(29,46),(34,46)],
        5: [(28,46),(29,47),(34,47),(35,46)],
        6: [(29,47),(30,48),(33,48),(34,47)],
        8: [(28,47),(29,48),(33,48),(35,46)],
        9: [(30,46),(31,47),(32,47),(33,46)],
        14: [(28,46),(30,47),(33,47),(35,45)]
    }
    if k in line:
        q.l(MP,*line[k])
    elif k == 3:
        q.p(MP,(28,46),(35,46),(35,47),(33,49),(30,49),(28,47))
        q.r(ML,30,48,33,48)
        q.r(MH,31,48,32,48)
    elif k == 4:
        q.e(MP,31,48,1,2)
        q.r(ML,31,48,31,49)
    elif k == 7:
        q.p(MP,(27,46),(36,46),(35,49),(33,51),(30,51),(28,49))
        q.l(W,(29,47),(34,47))
        q.r(ML,29,49,34,49)
        q.r(MH,30,50,33,50)
    elif k == 10:
        q.p(MP,(28,46),(31,47),(35,46),(34,49),(32,50),(30,50),(28,48))
        q.r(W,29,47,31,47)
        q.r(W,30,48,30,48)
        q.r(MH,31,49,33,49)
    elif k == 11:   # grin with one canine just peeking out
        q.p(MP,(28,45),(35,45),(35,47),(33,49),(30,49),(28,47))
        q.r(ML,30,48,33,48)
        q.r(W,31,46,33,46)
        q.r(W,33,47,33,47)
    elif k == 12:   # small, round gasp
        q.p(MP,(29,47),(30,46),(33,46),(34,47),(34,49),(33,50),(30,50),(29,49))
        q.r(ML,30,48,33,49)
        q.r(MH,31,49,32,49)
    elif k == 13:   # tongue peeking out at one corner
        q.l(MP,(27,46),(29,47),(34,47),(36,46))
        q.p(MP,(29,47),(34,47),(34,49),(33,50),(30,50),(29,49))
        q.r(ML,30,48,33,49)
        q.r(MH,30,49,32,49)
    elif k == 15:   # broad, closed-tooth smile
        q.p(MP,(26,46),(37,46),(35,49),(33,50),(30,50),(28,49))
        q.r(W,28,47,35,47)
        q.r(W,29,48,34,48)
        q.r(MH,31,49,32,49)
    return q()


def inset(plane):
    """Keep a strip of skin between the outside lashes and the hair."""
    distance=2
    out=plane.copy()
    out[:,:]=0
    # The temple moves in two pixels. Keep one pixel more clearance
    # at the nose and fold only a column of the outer sclera.
    for side in (0,1):
        dest=out[:,::-1] if side else out
        src=plane[:,::-1] if side else plane
        edge=17
        dest[:,distance:edge+distance]=src[:,:edge]
        dest[:,edge+distance:32]=src[:,edge+1:33-distance]
    return out

def brow(k):
    q = Ink()
    styles = [
        [(17,26),(20,25),(24,25),(26,26)],
        [(17,25),(20,25),(25,27)],
        [(17,27),(20,26),(24,25)],
        [(17,26),(20,25),(23,25),(25,26)],
        [(17,27),(19,25),(22,24),(25,25)],
        [(17,26),(20,26),(24,26)],
        [(16,24),(19,23),(21,23),(25,25)],
        [(17,25),(19,23),(23,23),(26,25)]
    ]
    for side in q.reflect():
        shape = styles[1] if k==6 and side else styles[k]
        q.l(K,*shape)
        if k in (1,5):
            q.r(S,18,25,21,25)
        if k == 4:
            q.l(S,(18,26),(20,25),(22,25))
        if k == 6 and not side:
            q.r(S,19,24,21,24)
        if k == 7:
            q.l(S,(18,25),(20,24),(22,24))
    return inset(q())


# Eyelid styles describe just the upper lash. The sclera and iris taper
# directly into skin at the bottom, with no painted crease or tear track.
LASH = {
    'round': [(14,1),(17,2),(19,0),(23,0),(26,2),(27,5),(24,2),
              (22,1),(19,2),(17,4),(16,7),(16,4)],
    'soft': [(14,2),(17,2),(20,0),(24,0),(27,3),(24,2),(20,2),
             (17,4),(16,6),(15,4)],
    'wing': [(13,0),(17,1),(21,0),(25,1),(27,4),(24,3),
             (20,2),(17,3),(16,5),(15,3)],
    'sleep': [(14,0),(18,1),(24,1),(27,3),(24,2),(20,2),(17,4),(16,5)],
    'fox': [(13,0),(17,1),(21,1),(25,3),(27,5),(21,3),(17,3),(16,6),(15,3)],
    'down': [(15,6),(15,3),(17,4),(19,1),(23,0),(25,0),(27,3),
             (24,2),(21,2),(18,5),(17,7)],
    'flat': [(14,1),(18,1),(19,0),(24,0),(27,3),(24,2),(18,2),(16,5)],
    'high': [(14,4),(16,3),(19,0),(23,0),(26,2),(27,4),(23,2),
             (20,2),(17,5),(16,7),(15,6)],
    'diamond': [(13,2),(17,2),(21,0),(25,2),(27,4),(21,2),
                (18,4),(17,6),(15,5)],
    'small': [(15,1),(17,2),(20,0),(23,0),(26,2),(27,4),(23,2),(20,2),(17,5)],
    'wide': [(15,6),(16,3),(18,1),(20,0),(23,0),(25,1),(27,4),
             (25,3),(24,2),(20,1),(17,4),(16,7)],
    'petal': [(14,4),(17,4),(20,1),(23,0),(26,1),(27,3),(24,2),
              (22,2),(20,3),(17,6),(17,8),(15,6)],
    'cat': [(12,0),(18,2),(21,1),(25,2),(27,5),(23,3),(19,3),(16,5)],
    'arch': [(14,5),(16,3),(17,1),(21,0),(25,1),(27,4),
             (23,2),(20,2),(18,3),(16,6)],
    'pearl': [(14,1),(17,2),(20,0),(23,0),(25,1),(27,4),(24,2),
              (21,1),(17,4),(16,7),(15,3)],
    'calm': [(15,0),(18,2),(23,1),(25,1),(27,3),(24,2),(19,3),(16,5)]
}


# (lash, y, iris width radius, visible height, gaze direction, light treatment)
EYES = [
    ('round',30,4,10,0,'classic'), ('flat',31,4,9,0,'classic'),
    ('soft',30,4,10,1,'classic'), ('wing',31,4,8,-1,'classic'),
    ('high',29,5,11,0,'gloss'), ('soft',30,4,10,-1,'diamond'),
    ('round',29,5,11,0,'gloss'), ('soft',30,4,10,0,'classic'),
    ('wing',30,4,10,0,'gold'), None,
    ('round',29,4,11,0,'gloss'), ('sleep',31,4,9,0,'narrow'),
    ('fox',30,4,9,0,'narrow'), ('down',29,4,11,0,'gloss'),
    None, ('round',29,5,11,0,'star'),
    ('flat',29,4,11,0,'diamond'), ('down',30,4,10,1,'classic'),
    ('high',29,4,11,-1,'star'), ('diamond',30,4,10,0,'gloss'),
    ('small',31,4,9,0,'mini'), ('wing',30,4,10,1,'slit'),
    ('soft',29,5,11,0,'heart'), ('high',30,4,10,0,'classic'),
    ('wide',29,4,11,0,'surprised'), ('high',30,4,10,0,'gloss'),
    None, ('petal',30,4,10,0,'petal'),
    ('cat',30,4,10,0,'slit'), ('arch',29,4,10,0,'up'),
    ('pearl',29,5,11,0,'sparkle'), ('calm',31,4,8,-1,'calm')
]


def _gaze(q, side, spec):
    kind, top, r, height, offset, light = spec
    small = kind == 'small'
    x = 21 + (-offset if side else offset)
    bottom = top + height
    mid = (top + bottom) // 2
    extent = 5 if small else 6
    # The three lower tips stop on pale colors, even for dark irises.
    q.e(W,21,mid+1,extent,height//2-1)
    q.r(W,21-extent+1,top+3,21+extent-1,mid+1)
    if kind in ('wide','high','round','pearl','arch'):
        q.e(W,21,mid,6,5)
    if kind == 'wide':
        q.r(W,16,top+2,26,mid+1)
    if light == 'up':
        bottom -= 1
        mid -= 1
    for y in range(top+1, bottom+1):
        distance = bottom-y
        span = r - (2 if distance == 0 else 1 if distance == 1 or y <= top+2 else 0)
        if r == 5 and distance <= 2:
            span -= 1
        if light=='surprised':
            span -= 1
        q.r(I if y<mid else J if distance>1 else E,x-span,y,x+span,y)
        if y>top+2:
            tone = J if y<mid-1 else E
            if distance == 0:
                q.r(T,x-span,y,x+span,y)
            else:
                q.r(tone,x-span+1,y,x+span-1,y)
                if distance <= 2 and span>1:
                    q.r(U,x-span+1,y,x+span-1,y)
    pupil = 1
    q.r(I,x-pupil,top+2,x+pupil,mid+1)
    q.r(I,x,mid+1,x,bottom-2)
    if light == 'heart':
        q.p(I,(x-3,mid),(x-2,mid-1),(x,mid),(x+2,mid-1),
            (x+3,mid),(x,mid+3))
    q.p(O,*[(a,b+top) for a,b in LASH[kind]])
    if kind in ('round','high','wing','down'):
        q.l(O,(16,top),(18,top+2))
    if kind in ('soft','round','diamond'):
        q.l(BN,(14,top+4),(16,top+5))
    if kind in ('pearl','petal'):
        q.l(BN,(14,top+3),(17,top+4))
        q.l(O,(16,top+1),(18,top+3))
    if kind=='cat':
        q.l(O,(15,top),(17,top+2))
        q.l(BN,(13,top+3),(16,top+4))
    if kind=='arch':
        q.l(BN,(14,top+2),(17,top+3))
        q.l(O,(16,top),(19,top+2))
    # Highlights are mirrored back to maintain one light direction.
    u = x + (2 if side else -2)
    v = x + (-2 if side else 2)
    sy = top+4 if kind in ('fox','sleep','down','high','round','pearl','petal','cat') else top+3
    if light == 'mini':
        q.r(W,u-1,sy,u,sy+1)
        q.r(T,v,mid+1,v,mid+1)
        q.r(W,v,mid+2,v,mid+2)
    elif light in ('gold','star'):
        q.star(Y if light=='gold' else W,x,mid+1,2)
        q.r(W,u,sy,u+1,sy)
        q.r(I,x,mid-1,x,mid-1)
    elif light=='sparkle':
        q.star(W,u,sy,2)
        q.r(T,v,sy-1,v,sy-1)
        q.r(T,x,mid+2,x,mid+2)
        q.r(W,v-1,mid+3,v,mid+3)
    elif light=='heart':
        q.p(T,(x-2,mid),(x-1,mid-1),(x,mid),(x+1,mid-1),
            (x+2,mid),(x,mid+2))
        q.r(W,u,sy-1,u+1,sy)
        q.r(W,v,mid+2,v,mid+2)
    elif light=='slit':
        q.r(W,u,sy-1,u+1,sy)
        q.r(T,v,mid,v,mid+1)
    elif light=='surprised':
        q.r(W,u,sy,u+1,sy+1)
        q.r(W,u-1,sy,u-1,sy)
        q.r(T,v,mid+1,v,mid+1)
    elif light=='petal':
        q.r(W,u-1,sy,u+1,sy+1)
        q.r(W,u,sy-1,u,sy+2)
        q.r(T,v,mid+1,v,mid+2)
    else:
        q.r(W,u-1,sy,u,sy+1)
        q.r(W,u,sy,u+1,sy)
        if light in ('gloss','up'):
            q.r(W,u,sy-1,u+1,sy)
            q.r(T,u,mid+2,u,mid+2)
        if light == 'diamond':
            q.l(T,(x-1,mid+1),(x,mid),(x+1,mid+1),(x,mid+2),(x-1,mid+1))
    q.r(W,v,bottom-3,v,bottom-2 if r>=4 else bottom-3)
    if r>=4 and light not in ('mini','slit','narrow'):
        q.r(T,u,bottom-2,u,bottom-2)


def eyes(k):
    q = Ink()
    for side in q.reflect():
        if k==26:
            q.l(O,(15,37),(18,35),(23,35),(26,37),w=2)
            q.l(O,(15,36),(16,37),(18,36))
            q.l(BN,(16,35),(17,36))
        elif k==25 and not side:
            q.l(O,(15,37),(18,36),(22,36),(26,38),w=2)
            q.l(O,(14,35),(17,37))
        elif k==14:
            q.l(O,(15,35),(19,37),(23,37),(26,35),w=2)
            q.l(O,(15,37),(17,36))
        elif k==9 or (k==10 and side):
            q.l(O,(15,38),(17,36),(20,35),(23,35),(26,38),w=2)
            q.l(BN,(14,36),(16,37),(17,37))
            q.l(BN,(16,35),(18,36))
        elif k==7 and side:
            q.l(O,(15,37),(18,35),(23,35),(26,37),w=2)
            q.l(O,(14,35),(17,36))
        else:
            _gaze(q, side, EYES[k])
    return inset(q())
