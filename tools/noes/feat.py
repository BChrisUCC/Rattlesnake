"""The features of a sentence. engine/serve/src/noes.rt finds the same ones."""
import re
MASK=(1<<32)-1
def fnv(s,seed=2166136261):
    h=seed
    for b in s.encode(): h=((h^b)*16777619)&MASK
    return h
def plain(t):
    out=[]
    for c in t:
        c={'\u2019':"'",'\u2018':"'",'`':"'",'\u201c':'"','\u201d':'"'}.get(c,c)
        if c in '*#_>': continue
        if c.isspace():
            if out and out[-1]!=' ': out.append(' ')
        else: out.append(c.lower())
    return ''.join(out)
def words(p):
    """Runs of letters, digits and apostrophes within a word; any other sign by itself."""
    out=[];now=''
    for i,c in enumerate(p):
        if c.isalnum() or c=="'" and now and i+1<len(p) and p[i+1].isalnum(): now+=c
        else:
            if now: out.append(now); now=''
            if c!=' ': out.append(c)
    if now: out.append(now)
    return out
NS,NC=1<<14,1<<12
def f_context(w,tag):
    f=[]
    for i,x in enumerate(w): f.append(tag+'1 '+x); f.append(tag+'2 '+(w[i-1] if i else '^')+' '+x)
    return [fnv(x)&(NC-1) for x in f]
def dense(w,q,quotes_open,place,whole,index):
    """A few numbers: overlap with the request, within quotes, place, length."""
    qs=set(q); long=[x for x in w if len(x)>3]
    return [sum(x in qs for x in long)/max(1,len(long)), 1.0 if quotes_open else 0.0, 1.0 if '"' in w or '«' in w or '„' in w else 0.0, 1.0 if place==0 else 0.0, 1.0 if place==2 else 0.0, 1.0 if whole else 0.0, min(len(w),48)/24, min(index,8)/8]

NOT={"can't","cannot","won't","not","don't","wouldn't","shouldn't","unable","nicht","kein","keine","keinen","keinem","keiner","no","non","pas","não","nem","не","нет"}
def f_places(w,whole=True):
    """The features of each word, and of the end if the sentence is whole. Besides the words in a row, each word with the one before the last, and with a "not" up to eight words back."""
    w=w[:48]+(['$'] if whole else []); out=[]; last=None
    for i,x in enumerate(w):
        f=['1 '+x,'2 '+(w[i-1] if i else '^')+' '+x,'3 '+(w[i-2] if i>1 else '^')+' '+(w[i-1] if i else '^')+' '+x,'s '+(w[i-2] if i>1 else '^')+' '+x]
        if len(x)>5: f+=['p '+x[:4],'e '+x[-4:]]
        if i<4: f.append(f'{i}@ {x}')
        if last is not None and i-last<=8: f.append('n '+x)
        if x in NOT: last=i
        out.append([fnv(y)&(NS-1) for y in f])
    return out
