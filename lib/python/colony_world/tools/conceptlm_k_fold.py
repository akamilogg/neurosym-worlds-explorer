"""Diagnostic only: materialize the trained additive table, then verify every per-answer cost."""
import torch
from colony_world.tools.conceptlm_general_train import args,load,read,save,digest,questions,prepare,evaluate
from colony_world.tools.conceptlm_general_model import General

def fold(state):
    result={k:v for k,v in state.items() if k not in ('roles','family.weight')}
    result['literal.weight']=state['literal.weight']+state['family.weight'][state['roles']]
    return result

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    mem=questions(out,rows)
    data=load(out/'T.pt')
    ref=load(out/'Q.pt')
    assert all(torch.equal(a,b) for a,b in zip(data['items'],ref['items'],strict=True))
    assert data['spec']['roles'] is None
    packed=prepare(rows,data)
    result={}
    for seed in [103,211,307]:
        tag='Q' if seed==103 else f'Q_seed{seed}'
        ck=load(out/f'{tag}_net.pt')
        assert ck['codec']==digest(out/'Q.pt')
        model=General(None,True)
        model.load_state_dict(fold(ck['net']))
        report,costs=evaluate(model.cuda(),rows,data,mem,packed,'test')
        old=read(out/f'{tag}_score.json')['costs']
        diff=max(abs(v-old[str(i)]) for i,v in costs.items())
        print(tag,len(costs),diff,report['all'])
        assert diff<1e-4 and len(costs)==len(old)
        result[tag]=dict(max_difference_bits=diff,report=report)
        torch.save(dict(net=model.cpu().state_dict(),codec=digest(out/'T.pt'),epoch=ck['epoch'],
                        trained_as=tag),out/f'{tag}_folded_net.pt')
    save(out/'plain_folded.json',result)
if __name__=='__main__':main()
