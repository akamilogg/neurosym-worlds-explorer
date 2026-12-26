"""Audit dictionaries, reconstruction, copy provenance and paired held-out costs."""
import numpy as np
from colony_world.tools.conceptlm_general_train import args,load,read,save
from colony_world.tools.conceptlm_general_budget import bounds
from colony_world.tools.conceptlm_general_dream import decode
from colony_world.tools.conceptlm_general_codec import COPY,ESC,STOP

def main():
    _,out=args()
    rows=read(out/'corpus.json')
    te=[j for j,r in enumerate(rows) if r['split']=='test']
    n=np.array([len(rows[j]['ids']) for j in te])
    w=np.random.default_rng(411).multinomial(len(te),np.full(len(te),1/len(te)),3000)
    boot={};report={}
    for name in 'ABCDEFGHIJ':
        score=read(out/f'{name}_score.json')
        d=load(out/f'{name}.pt');spec=d['spec']
        bits=spec['bits']
        if name in 'EFHI':
            # Additional raw source codes absent from the global singleton list.
            bits+=18*len(set(spec['raw'])-set(spec['symbols']))
        for panel in score['report'].values():
            panel['dictionary_included']=panel['bits']+bits/panel['tokens']
        save(out/f'{name}_score.json',score)
        copied=prompt=escaped=wrappers=0
        for r,stream in zip(rows,d['items']):
            units=[a[:3] for a in stream.tolist()]
            assert decode(spec,r['p'],units)==r['ids']
            assert (units[-1][0]==STOP)==r['complete']
            if r['split']!='test':continue
            lo,hi=bounds(r['p'])
            for k,at,size in units:
                escaped+=int(k==ESC)
                if k==COPY:
                    copied+=size
                    if at<len(r['p']):
                        prompt+=size
                        wrappers+=int(at<lo or at+size>hi)
        if name in 'IJ':assert wrappers==0
        cost=np.array([score['costs'][str(j)] for j in te])
        boot[name]=(w@cost)/(w@n)
        stats=dict(bits=float(cost.sum()/n.sum()),dictionary_bits=bits,including_dictionary=float((cost.sum()+bits)/n.sum()),
                   positions=score['report']['all']['positions'],copied=copied,from_prompt=prompt,
                   wrapper_refs=wrappers,escaped=escaped)
        stats['generation']={}
        for temp,run in read(out/f'{name}_free.json').items():
            bad=0
            for sample in run['rows']:
                r=next(r for r in rows if r['domain']==sample['domain'] and r['uid']==sample['uid'])
                lo,hi=bounds(r['p'])
                assert decode(spec,r['p'],sample['units'])==sample['ids']
                bad+=sum(k==COPY and at<len(r['p']) and (at<lo or at+size>hi) for k,at,size in sample['units'])
            stats['generation'][temp]=dict(run['metrics'],wrapper_refs=bad)
            if name in 'IJ':assert bad==0
        report[name]=stats
        print(name,round(stats['bits'],3),round(stats['including_dictionary'],3),copied,prompt,wrappers,
              [(m['ended'],m['wrapper_refs']) for m in stats['generation'].values()])
    for name,stats in report.items():
        stats['ci_saving_vs']={k:np.quantile(v-boot[name],[.025,.975]).tolist() for k,v in boot.items()}
    save(out/'audit.json',report)
if __name__=='__main__':main()
