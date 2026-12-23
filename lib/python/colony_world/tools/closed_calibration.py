"""Recalibrate on validation only, separate class identity from timing."""
import torch
from colony_world.tools.closed_eval import run,get_labels,threshold,decide,metrics
from colony_world.tools.concept_codec import load
from colony_world.tools.vector_fit import args,save
from colony_world.tools.closed_fit import HORIZONS

def curve(rows,a):
    length=torch.tensor([len(r['op']) for r in rows])[a['q']]-a['i']
    keep=(length>=32).nonzero().flatten()
    y=get_labels(rows)
    return a['op'][keep],y[keep[:,None]+torch.arange(32)]

def calibrate(p,y):
    idx=p[:,0].argsort()
    probs=(1-p[idx,0])
    correct=(p[idx,1:].argmax(1)+1==y[idx]).float()
    f=2*correct.cumsum(0)/(torch.arange(1,len(idx)+1)+(y>0).sum())
    return float(probs[f.argmax()])-1e-7

def evaluate(p,y,t):
    true=y>0
    hits=p[:,1:].argmax(1)+1==y
    order=p[:,0].argsort()
    ranked=true[order].float()
    ap=(ranked*ranked.cumsum(0)/torch.arange(1,len(y)+1)).sum()/ranked.sum()
    return dict(threshold=t,ap=float(ap),prior=float(true.float().mean()),events=int(true.sum()),
        known=float(hits[true].float().mean()),prob_event=float((1-p[true,0]).mean()),
        metrics=metrics(y,decide(p,t)))

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=load(out/'rows.pt')
    result={}
    for width in (32,416):
        val=rows[896:1024];test=rows[1024:]
        vp,vy=curve(val,run(out,val,width))
        p,y=curve(test,load(out/f'predictions_{width}.pt'))
        result[width]={}
        for h in HORIZONS:
            j=h-1
            t=calibrate(vp[:,j],vy[:,j])
            item=evaluate(p[:,j],y[:,j],t)
            result[width][h]=item
            print(width,h,round(item['ap'],3),round(item['metrics']['recall'],3))
    save(out/'calibration.json',result)
if __name__=='__main__':main()
