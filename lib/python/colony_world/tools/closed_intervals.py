"""Aggregate first-event probabilities over autonomous concept windows."""
import torch
from colony_world.tools.closed_eval import run,decide
from colony_world.tools.closed_calibration import curve,calibrate,evaluate
from colony_world.tools.concept_codec import load
from colony_world.tools.vector_fit import args,save,read
from colony_world.tools.closed_fit import HORIZONS

def first(p,y,h):
    p=p[:,:h];y=y[:,:h]
    survival=p[:,:,0].cumprod(1)
    before=torch.nn.functional.pad(survival[:,:-1],(1,0),value=1)
    prob=torch.cat([survival[:, -1:],(p[:,:,1:]*before.unsqueeze(2)).sum(1)],1)
    label=y.gather(1,(y!=0).long().argmax(1)[:,None]).flatten()
    return prob,label

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=load(out/'rows.pt')
    result={}
    for width in [32,416]:
        val=rows[896:1024]; test=rows[1024:]
        vp,vy=curve(val,run(out,val,width))
        b=load(out/f'predictions_{width}.pt')
        p,y=curve(test,b)
        result[width]={}
        none=torch.tensor([not r['ops'] for r in test])
        for h in HORIZONS:
            cp,cy=first(vp,vy,h)
            pp,yy=first(p,y,h)
            report=evaluate(pp,yy,calibrate(cp,cy))
            event=yy>0
            report['majority']=float(yy[event].bincount().max()/event.sum())
            report['balanced_type']=float(torch.stack([(pp[yy==k,1:].argmax(1)+1==k).float().mean() for k in (1,2,3)]).mean())
            # Exact vector of operation labels; also compare ordered events without timing.
            vp_h=vp[:,:h].reshape(-1,4)
            gate=calibrate(vp_h,vy[:,:h].reshape(-1))
            issued=decide(p[:,:h].reshape(-1,4),gate).reshape(-1,h)
            exact=(issued==y[:,:h]).all(1)
            ordered=torch.tensor([[u for u in a if u]==[u for u in b if u]
                                  for a,b in zip(issued.tolist(),y[:,:h].tolist())])
            report['trajectory']=dict(gate=gate,positive=int(event.sum()),
                 exact_positive=float(exact[event].float().mean()),
                 ordered_positive=float(ordered[event].float().mean()),
                 quiet_negative=float(exact[~event].float().mean()))
            result[width][h]=report
        mask=none[b['q']]
        threshold=read(out/'closed.json')[str(width)]['threshold']
        flagged=(1-b['op'][mask,0,0])>threshold
        result[width]['negative']=dict(questions=int(none.sum()),cuts=int(mask.sum()),fp=int(flagged.sum()),
                                       affected=len(b['q'][mask][flagged].unique()))
    save(out/'intervals.json',result)
if __name__=='__main__':main()
