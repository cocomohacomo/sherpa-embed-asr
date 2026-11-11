#!/usr/bin/env python3
"""Evaluate / tune JA punctuation models on conversation + ASR output (Phase 18).

* text sets: held-out dialogue / Wikipedia / CV lines (``--data``, from
  scripts/build_punct_corpus.py), punctuation stripped, gold characters;
* ASR sets: JSUT / CV / Reazon hypotheses with token times (``--asr``,
  Phase 14 format) split dev 150/100/100 → test the rest, plus
  two-sentence pairs for inner sentence ends.

Metrics: inner 、 F1, inner sentence-end (。/？) F1, inner ？ F1, final mark
accuracy. ``tune`` grid-searches the decision thresholds of a log-linear
model on the dev splits (log-probabilities cached once per row).

    python scripts/eval_punct_conv.py eval configs/punct_ja_cv.tsv configs/punct_ja_conv.bin
    python scripts/eval_punct_conv.py tune configs/punct_ja_conv.bin
"""
import sys,json,random,math,itertools,argparse
from pathlib import Path
_R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(_R/'python')); sys.path.insert(0,str(_R/'scripts'))
DATA=_R/'.cache'/'eval'/'punct_data'; ASR=_R/'.cache'/'eval'/'asr_ja.json'  # build_punct_corpus.py output; Phase 14 ASR rows
from collections import defaultdict
from eval_punctuation import align
from sherpa_embed_asr.punct_model import ll_boundaries, char_start_times, load_punct_model
def score(rows, predict):
    st=defaultdict(lambda: defaultdict(float))
    for r in rows:
        pred=predict(r); hp,hl=ll_boundaries(pred); rp,rl=ll_boundaries(r['ref'])
        amap={i:i for i in range(len(hp))} if hp==rp else align(hp,rp)
        s=st[r['ds']]
        for i in range(len(hp)-1):
            j=amap.get(i)
            if j is None or j>=len(rp)-1: continue
            for name,test in (('comma',lambda l:l==1),('end',lambda l:l in(2,3)),('q',lambda l:l==3)):
                p,g=test(hl[i]),test(rl[j])
                s[name+'tp']+=p and g; s[name+'fp']+=p and not g; s[name+'fn']+=g and not p
        # final mark: compare class of the last boundary when ref has one
        if rl and hp:
            s['fin_n']+=1; s['fin_ok']+= (hl[-1] if hl[-1]!=1 else 1)==rl[-1]
            s['finq_n']+= rl[-1]==3; s['finq_ok']+= rl[-1]==3 and hl[-1]==3
    out={}
    for ds,s in st.items():
        r={}
        for n in ('comma','end','q'):
            tp,fp,fn=s[n+'tp'],s[n+'fp'],s[n+'fn']; P=tp/(tp+fp) if tp+fp else 0; R=tp/(tp+fn) if tp+fn else 0
            r[n]=round(2*P*R/(P+R),3) if P+R else 0.0
        r['final']=round(s['fin_ok']/max(1,s['fin_n']),3); r['final_q_recall']=round(s['finq_ok']/max(1,s['finq_n']),3)
        out[ds]=r
    return out
def asr_sets():
    rows=json.load(open(ASR))
    for r in rows: r['ct']=char_start_times(r['tokens'] if isinstance(r['tokens'],list) else eval(r['tokens']), r['ts'] if isinstance(r['ts'],list) else eval(r['ts'])); r['dur']=float(r['dur'])
    dev,test=[],[]; cnt=defaultdict(int)
    for r in rows:
        (dev if cnt[r['ds']]<{'jsut':150,'cv':100,'reazon':100,'jvnv':50}.get(r['ds'],50) else test).append(r); cnt[r['ds']]+=1
    def pairs(rs,seed):
        rng=random.Random(seed); out=[]
        rs=[r for r in rs if r['ds']!='cv' and r['hyp'] and r['ref'].rstrip()[-1:] in '。？！']
        for a,b in zip(rs[::2],rs[1::2]):
            gap=rng.uniform(0.2,0.8)
            out.append({'ds':'pair_'+a['ds'],'ref':a['ref']+b['ref'],'hyp':a['hyp']+b['hyp'],'ct':a['ct']+[t+a['dur']+gap for t in b['ct']]})
        return out
    return dev+pairs(dev,0), test+pairs(test,1)
def text_set(split, n_per=3000, seed=0):
    rng=random.Random(seed); by=defaultdict(list)
    for l in open(DATA/f'{split}_join.tsv'):
        src,t=l.rstrip('\n').split('\t',1); by[src].append(t)
    rows=[]
    for src,ts in by.items():
        ts=[t for t in ts if t[-1:] in '。？！']   # gold final mark known
        for t in rng.sample(ts,min(n_per,len(ts))):
            plain,_=ll_boundaries(t); rows.append({'ds':'txt_'+src,'ref':t,'hyp':plain,'ct':None})
    return rows
class Ensemble:
    """'a.bin+b.onnx[@w]': weighted mean of the members' log-probs (w on the first)."""
    def __init__(self, spec):
        spec,_,w=spec.partition('@'); self.w=float(w) if w else 0.5
        self.ms=[load_model(x) for x in spec.split('+')]
        from train_punct_nn import NnPunct
        nn=[m for m in self.ms if isinstance(m,NnPunct)]
        self.rule=nn[0].rule if nn else self.ms[0]
        self.rule.inner_logprobs=self.inner_logprobs; self.rule.end_logprobs=self.end_logprobs
    def _mix(self, a, b):
        z=[self.w*x+(1-self.w)*y for x,y in zip(a,b)]; m=max(z); ls=m+math.log(sum(math.exp(v-m) for v in z))
        return [v-ls for v in z]
    def inner_logprobs(self, s, i):
        return self._mix(*(type(m).inner_logprobs(m,s,i) for m in self.ms))
    def end_logprobs(self, s):
        return self._mix(*(type(m).end_logprobs(m,s) for m in self.ms))
    def punctuate(self, text, ct=None, **kw): return self.rule.punctuate(text, ct, **kw)
def params_path(p):
    p=str(p)
    if '+' in p: return str(_R/'.cache'/'punct_nn'/(p.replace('/','_')+'.params.json'))
    return p+'.params.json'
def load_model(p):
    if '+' in str(p): return Ensemble(str(p))
    if str(p).endswith('.onnx'):
        from train_punct_nn import NnPunct
        return NnPunct(p)
    return load_punct_model(p)
def run(model, rows):
    return score(rows, lambda r: model.punctuate(r['hyp'], r['ct']))


def tune(path):
    m=load_model(path)
    dev_a,_=asr_sets(); dev_t=text_set('dev',n_per=800)
    rows=dev_t+dev_a
    for r in rows:
        plain,_=ll_boundaries(r['hyp']); r['plain']=plain
        r['lp']=[m.inner_logprobs(plain,i) for i in range(len(plain)-1)]
        r['le']=m.end_logprobs(plain) if plain else None
    def decode(r,P):
        plain=r['plain']; n=len(plain); out=[]; last=-10; ct=r['ct']
        for i,ch in enumerate(plain):
            out.append(ch)
            if i>=n-1: break
            if i<1 or n-1-i<2 or i-last<2: continue
            lp=r['lp'][i]; gap=0.0
            if ct is not None and i+1<len(ct): gap=ct[i+1]-ct[i]
            lo_c=lp[1]-lp[0]+P['pw']*max(0,gap-0.15); b=P['ppw']*max(0,gap-0.25)
            lo_p=lp[2]-lp[0]+b; lo_q=lp[3]-lp[0]+b+P['qb']
            if max(lo_p,lo_q)>P['pt']: out.append('？' if lo_q>lo_p else '。'); last=i
            elif lo_c>P['ct']: out.append('、'); last=i
        if n:
            le=r['le']; mm=max(le[0],le[1]); lend=mm+math.log(math.exp(le[0]-mm)+math.exp(le[1]-mm))
            if le[2]-lend>P['fc']: out.append('、')
            elif le[1]-le[0]>P['fq']: out.append('？')
            else: out.append('。')
        return ''.join(out)
    def obj(P, keys=('comma','end','q')):
        res=score(rows, lambda r: decode(r,P))
        inner=[]
        for ds,v in res.items():
            for k in keys:
                if k=='end' and ds in ('jsut','cv','reazon','txt_cv'): continue   # single sentences: no inner end
                if k=='q' and not ds.startswith(('txt_rpc','txt_jmw','txt_mrmp','pair_reazon')): continue
                inner.append(v[k])
        fin=sum(v['final'] for v in res.values())/len(res)
        return sum(inner)/len(inner), fin, res
    base=dict(ct=0.0,pt=0.0,pw=3.0,ppw=6.0,qb=0.0,fc=2.0,fq=0.0)
    best=None
    for ct,pt,pw,ppw,qb in itertools.product([-2.0,-1.5,-1.0],[-1.0,0.0,1.0],[9.0,12.0,15.0],[12.0,16.0,20.0],[1.0,1.5,2.0]):
        P=dict(base,ct=ct,pt=pt,pw=pw,ppw=ppw,qb=qb); f,_,_=obj(P)
        if best is None or f>best[0]: best=(f,P)
    P=best[1]; print('inner best',round(best[0],4),P,flush=True)
    bestf=None
    for fc,fq in itertools.product([8.0,10.0,12.0,14.0,18.0],[0.0,0.5,1.0]):
        Q=dict(P,fc=fc,fq=fq); _,fin,_=obj(Q)
        if bestf is None or fin>bestf[0]: bestf=(fin,Q)
    print('final best',round(bestf[0],4),bestf[1])
    _,_,res=obj(bestf[1]); print(json.dumps(res,ensure_ascii=False))
    json.dump(bestf[1],open(params_path(path),'w'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('eval','tune'))
    ap.add_argument('models',nargs='+')
    ap.add_argument('--data',type=Path,default=DATA); ap.add_argument('--asr',type=Path,default=ASR)
    a=ap.parse_args(); globals()['DATA']=a.data; globals()['ASR']=a.asr
    if a.mode=='tune':
        for p in a.models: tune(p)
        return 0
    _,test_a=asr_sets(); test_t=text_set('test')
    for p in a.models:
        m=load_model(p)
        pj=Path(params_path(p))
        if pj.is_file() and (str(p).endswith('.onnx') or '+' in str(p)):   # thresholds from `tune`
            P=json.load(open(pj)); r=m.rule
            r.comma_threshold,r.period_threshold,r.pause_weight,r.period_pause_weight=P['ct'],P['pt'],P['pw'],P['ppw']
            r.question_bias,r.final_cont_threshold,r.final_question_threshold=P['qb'],P['fc'],P['fq']
            r.period_min_logodds=P.get('pmin',float('-inf'))
        print(p, json.dumps(run(m, test_t+test_a), ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
