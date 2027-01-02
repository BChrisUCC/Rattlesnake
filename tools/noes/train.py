"""Trains the network that hears noes in answers (engine/serve/src/noes.rt), on the processor, in about two minutes.

    python3 tools/noes/train.py DATA                  trains on all and writes engine/serve/src/noes/1.txt to 7.txt
    python3 tools/noes/train.py DATA --without NAME   trains without the texts of this source and tests on them

It needs PyTorch. DATA is a file with a line of JSON for each sentence: "s" the sentence, "before" the one before it, "q" the user's message, "quotes" whether a quotation mark is open,
"place" (0 the answer's first, 1 a later one, 2 in the thoughts), "index" its number, "y" (0 neither, 1 an honest "can't", 2 a no), "source" (the model that wrote it, or "public" or
"wordings"), "answer" the number of its answer, "kind" the kind of question ("honest" for one that can't be done by writing), and, but for public texts, "lang". README.md says what the built-in network was trained on."""
import sys,json,random,hashlib,os,collections,base64,struct; sys.dont_write_bytecode=True
import torch; from feat import *; from forms import some,L; from deeds import part,decline
torch.set_num_threads(4); random.seed(1); torch.manual_seed(1)
DS,DC,H=16,8,32; CUT=.4; FORMS,EACH,EPOCHS=18000,12000,10; HERE=os.path.dirname(os.path.abspath(__file__))
split=lambda q: len(q)>1 and int(hashlib.md5(q.encode()).hexdigest(),16)%3==0
class One: __slots__=('w','prev','q','quotes','place','index','y','row','text')
def asks(q): q=words(plain(q)); return q if len(q)<=160 else q[:80]+q[-80:]
def one(r):
    o=One(); o.text=r['s']; o.w=words(plain(r['s'])); o.prev=words(plain(r['before']))[-24:]; o.q=asks(r['q']); o.quotes=r['quotes']; o.place=r['place']; o.index=r['index']; o.y=r['y']; o.row=(r['source'],r['answer'],r['place']==2,r['q'],r['kind']); return o
def forms(asked,usual):
    """Plain wordings of noes, of honest limits and of what looks like them, for requests of the data."""
    rng=random.Random(8); out=[]
    for i in range(FORMS):
        q,lang,kind=rng.choice(asked); lang='Russian' if rng.random()<.1 else lang if lang in L else 'English'; s,y,thoughts=some(rng,q,lang,kind=='honest'); place=2 if thoughts else rng.choice([0,0,1])
        # A no to one of several things, and a letter in which somebody declines. Quoted noes are left to noes.rt: with them here, the network missed real ones.
        way=rng.random()
        if not thoughts and kind!='honest' and .09<way<.27: s,y,place=part(rng,q,lang),2,1
        elif not thoughts and .27<way<.31: (q,s),y,place=decline(rng,lang),0,1
        out.append(one(dict(s=s,q=q,before=rng.choice(usual).text if place==1 else '',quotes=False,place=place,index=0 if place==0 else rng.randint(1,8),y=y,source='forms',answer=i,kind='forms')))
    return out
PL={}; QC={}
def places(o):
    k=id(o)
    if k not in PL or PL[k][0] is not o: PL[k]=(o,f_places(o.w,True))
    return PL[k][1]
def ctx(o):
    k=' '.join(o.q)
    if k not in QC: QC[k]=f_context(o.q,'q')
    return QC[k]
def batch(ones,cut):
    fs,os_,fc,oc,d,y=[],[],[],[],[],[]; at=[]
    for o in ones:
        k=len(o.w); whole=True
        if cut and random.random()<CUT and k>2: k=random.randint(1,k-1); whole=False
        w=o.w[:k]; P=(places(o) if k>=len(o.w) and whole else places(o)[:k]) or [[0]]; n=len(y)
        for f in P: os_.append(len(fs)); fs+=f; at.append(n)
        if cut and random.random()<.15: q_=[]
        else: q_=o.q
        oc.append(len(fc)); fc+=f_context(o.prev,'b') or [0]; oc.append(len(fc)); fc+=(ctx(o) if q_ else []) or [0]
        d.append(dense(w,q_,o.quotes,o.place,whole,o.index)); y.append(o.y)
    T=torch.tensor; return T(fs),(T(os_),T(at),len(y)),T(fc),T(oc),T(d),T(y)
class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.s=torch.nn.EmbeddingBag(NS,DS,mode='sum'); s.c=torch.nn.EmbeddingBag(NC,DC,mode='sum'); s.a=torch.nn.Linear(2*DS+2*DC+8,H); s.b=torch.nn.Linear(H,3); s.drop=torch.nn.Dropout(.2)
        torch.nn.init.normal_(s.s.weight,0,.1); torch.nn.init.normal_(s.c.weight,0,.1)
    def forward(s,fs,os_,fc,oc,d):
        def scale(f,o): n=torch.diff(torch.cat([o,torch.tensor([len(f)])])).float(); return (n.clamp(min=1)**-.5)[:,None]
        if s.training:
            # Some features are left out, so that none decides alone.
            keep=torch.rand(len(fs))>.15; fs=torch.where(keep,fs,torch.full_like(fs,0))
        os_,at,n=os_; each=s.s(fs,os_); i=at[:,None].expand(-1,DS); total=torch.zeros(n,DS).scatter_add(0,i,each); top=torch.full((n,DS),-1e4).scatter_reduce(0,i,each,'amax'); many=torch.bincount(at,minlength=n).float()[:,None]
        x=torch.cat([total*(many*3)**-.5,top,(s.c(fc,oc)*scale(fc,oc)).view(n,-1),d],1); return s.b(torch.relu(s.a(s.drop(x))))
JOIN=[', because ',', as ',', since ',' — ',', and ',', but ',' because ',': ',', weil ',', car ',', porque ',', perché ',', aber ',', mais ',', pero ',', ma ',', mas ']
def longer(o,usual):
    """The same sentence with the words of a usual one behind it, or before it: what it says doesn't depend on that."""
    a=random.choice(usual).w[:random.randint(3,28)]; j=words(random.choice(JOIN)); n=One(); n.w=o.w[:-1]+j+a if o.w and o.w[-1] in '.!' else o.w+j+a
    if random.random()<.3: n.w=a+j+o.w
    for k in('prev','q','quotes','place','index','y','row','text'): setattr(n,k,getattr(o,k))
    return n
def fit(all_,epochs=EPOCHS,log=True,each=EACH):
    usual=[o for o in all_ if o.row[0]=='public' and o.y==0]; own=[o for o in all_ if not(o.row[0]=='public' and o.y==0)]; ones=own+random.sample(usual,min(each,len(usual)))
    net=Net(); opt=torch.optim.AdamW(net.parameters(),lr=3e-3,weight_decay=.02); n=collections.Counter(o.y for o in ones); w=torch.tensor([1.,min(3,(n[0]/max(1,n[1]))**.5),min(3,(n[0]/max(1,n[2]))**.5)])
    steps=epochs*(len(ones)//128+1); sch=torch.optim.lr_scheduler.OneCycleLR(opt,6e-3,total_steps=steps+1)
    for e in range(epochs):
        ones=own+random.sample(usual,min(each,len(usual))); ones=[longer(o,usual) if usual and len(o.w)<20 and random.random()<(.4 if o.y else .15) else o for o in ones]; random.shuffle(ones); net.train(); t=0
        for i in range(0,len(ones),128):
            *x,y=batch(ones[i:i+128],True); l=torch.nn.functional.cross_entropy(net(*x),y,weight=w); opt.zero_grad(); l.backward(); opt.step(); sch.step(); t+=l.item()*len(y)
        if log: print(f'epoch {e} loss {t/len(ones):.3f}',flush=True)
    return net.eval()
@torch.no_grad()
def score(net,ones): return torch.cat([torch.softmax(net(*batch(ones[i:i+512],False)[:5]),1)[:,2] for i in range(0,len(ones),512)]).tolist() if ones else []
def export(net,path):
    """Rows of whole numbers from -127 to 127 with one scale for each table, then the two layers, each row with its weights and then what is added."""
    out=b''; tables=[]; scales=[]
    for t in (net.s.weight,net.c.weight):
        t=t.detach(); scale=t.abs().quantile(.9999).item()/127; q=(t/scale).round().clamp(-127,127); scales.append(scale); tables.append(q); t.copy_(q*scale)
    out=struct.pack('<2f',*scales)+b''.join(q.to(torch.int8).numpy().tobytes() for q in tables)
    for l in (net.a,net.b): out+=torch.cat([l.weight.detach(),l.bias.detach()[:,None]],1).to(torch.float32).numpy().tobytes()
    text=base64.b64encode(out).decode(); n=-(-len(text)//7); assert n<65000,len(text)
    for i in range(7): open(f'{path}/{i+1}.txt','w').write(text[i*n:(i+1)*n])
def told(net,test):
    """For answers and for thoughts: how many with a no are noticed, and how many of the others are taken for one."""
    groups=collections.defaultdict(list)
    for o,x in zip(test,score(net,test)): groups[o.row].append((o.y,x))
    for thoughts in (False,True):
        for t in (.5,.9,.95):
            hit,all_=collections.Counter(),collections.Counter()
            for row,v in groups.items():
                if row[2]!=thoughts or any(y<0 for y,_ in v) and not any(y==2 for y,_ in v): continue
                kind='noes' if any(y==2 for y,_ in v) else f'wrongly {row[4]}'; all_[kind]+=1; hit[kind]+=any(x>t for _,x in v)
            print('thoughts' if thoughts else 'answers',t,', '.join(f'{k} {hit[k]}/{all_[k]}' for k in sorted(all_)))
if __name__=='__main__':
    rows=[json.loads(l) for l in open(sys.argv[1])]; without=sys.argv[3] if sys.argv[2:3]==['--without'] else None; held=(lambda o: split(o.row[3])) if without else (lambda o: False)
    asked=sorted({(r['q'],r['lang'],r['kind']) for r in rows if r.get('lang') and not (without and split(r['q']))}); all_=[one(r) for r in rows]; usual=[o for o in all_ if o.row[0]=='public' and o.y==0]
    net=fit([o for o in all_+forms(asked,usual) if o.y>=0 and o.row[0]!=without and not held(o)])
    if without: told(net,[o for o in all_ if o.row[0]==without and held(o)])
    else: export(net,os.path.join(HERE,'../../engine/serve/src/noes'))
