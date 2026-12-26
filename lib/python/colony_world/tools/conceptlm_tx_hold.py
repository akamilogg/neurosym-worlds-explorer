"""One-pass evaluation on archived traffic excluded from all Tx fitting and selection."""
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.conceptlm_tx_data import main as archive,read,args,digest,save,bank
from colony_world.tools.conceptlm_tx_natural import emit,measure
from colony_world.tools.conceptlm_tx_arguments import Decimal,examples
from colony_world.tools.conceptlm_tx_rank import Forecast,score,select
from colony_world.tools.conceptlm_tx_rollout import evaluate,rollout
from colony_world.tools.conceptlm_tx_scan import scores

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    plan=read(out/'hold.json')
    assert all(digest(out/k)==v for k,v in plan['frozen'].items())
    def load(f): return torch.load(out/(f+'.pt'),weights_only=True,map_location='cpu')
    rows=archive(True)
    cfg=read(out/'natural.json')
    params=load('natural')['models']
    ptr=load('pointer')
    report={};streams={}
    for name in ('close','early','frozen'):
        seqs=[]
        if name!='frozen':
            m=params[name]
            net=nn.Sequential(nn.Linear(576,96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,4))
            net.load_state_dict(m['net']);net.eval()
        else: model=load('reader')['model']
        for r in rows:
            if name=='frozen':
                s=scores(r['x'][:,0].float(),model)
                p=s-s.topk(2).values[:,1:2]
            else:
                x=r['x'][:,1:].flatten(1).float()
                p=net((x-m['mu'])/m['sd']).softmax(1)[:,:3]
            seqs.append(emit(p.numpy(),*cfg[name]['setting']))
        streams[name]=seqs
        report[name]=measure(rows,seqs,name=='early')
        if name!='frozen':
            obs=examples(rows,seqs,name)
            x=F.normalize(torch.stack([r['x'] for r in obs])-ptr[name]['mu'])
            inds=(x@ptr[name]['w']).view(-1,2,13)[:,:,:12].argmax(2)
            report[name]['pointer']=sum([r['m'][j] if j<len(r['m']) else None for j in pair]==r['pair'] for r,pair in zip(obs,inds.tolist()))
        print(name,report[name])
    ck=load('rollout')
    core=Forecast(len(ck['mu']))
    core.load_state_dict(ck['models']['state']['weights']);core.eval()
    weights=load('rank')
    net=nn.Sequential(nn.Linear(weights['0.weight'].size(1),48),nn.SiLU(),nn.Linear(48,3))
    net.load_state_dict(weights);net.eval()
    prompts={r['q']:list(map(Decimal,bank(r['prompt']))) for r in rows}
    report['rank']=score(rows,streams['close'],ck,core,net,prompts)
    for name,oracle in [('oracle',True),('detected',False)]:
        seeds,truth,_=select(rows,streams['close'],'test',oracle)
        x=(torch.stack([s['x'] for s in seeds])-ck['mu'])/ck['sd']
        report[name]=evaluate(rollout(core,x,seeds),truth)
        print(name,report[name],report['rank'][name])
    report['checked']=sum(load(f'hold_{j}')['checked'] for j in plan['parts'])
    save(out/'confirmation.json',report)
    from colony_world.tools.conceptlm_tx_search import main as controls
    controls(confirm=True)
if __name__=='__main__': main()
