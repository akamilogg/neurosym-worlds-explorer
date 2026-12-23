"""Descriptive differences paired by question, not by overlapping windows."""
import torch
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_capacity_summary import resampler


def load(path):
    return torch.load(str(path),weights_only=True,map_location='cpu')


def pool(data,starts=False):
    return {k:torch.stack([z[k].float() for z in data.values()]).mean((0,1) if starts else 0)
            for k in next(iter(data.values()))}


def summarize(data,steps):
    ci = resampler(128)
    def row(scores):
        return dict(mse=float(scores[:,0].mean()),sensor=float(scores[:,1].mean()),
                    kv=float(scores[:,2].mean()))
    output = {}
    for key,matrix in data.items():
        scores = {'avg':row(matrix.mean(1))}
        for j in steps:
            scores[str(j)] = row(matrix[:,j-1])
        output[key] = scores
    return output


def contrasts(data,pairs,steps):
    ci = resampler(128)
    table = {}
    for ref,variant in pairs:
        diff = (data[ref][:,:,0]-data[variant][:,:,0]).numpy()
        table[variant+'_vs_'+ref] = {str(j):ci(diff[:,j-1]) for j in steps}
        table[variant+'_vs_'+ref]['avg'] = ci(diff.mean(1))
    return table


def main():
    torch.set_num_threads(2)
    _,out = args()
    assert read(out/'feedback.json')['uid']==read(out/'draft_eval.json')['uid']
    steps = read(out/'draft_eval.json')['steps']
    feedback = pool(load(out/'feedback.pt'))
    raw = load(out/'draft_eval.pt')
    draft = pool(raw,True)
    torch.testing.assert_close(feedback['free'],draft['old'],atol=2e-5,rtol=1e-4)
    accuracies = {k:float(v.mean()) for k,v in draft.items() if v.ndim==1}
    for k,v in draft.items():
        if v.ndim==2:
            accuracies[k] = [float(v[:,t-1].mean()) for t in steps]
    for k in ('token','both','loop','memory'):
        match = torch.stack([x[k+'_issued'] for x in raw.values()]).float()
        accuracies[k+'_exact_prefix'] = float(match.cumprod(-1).sum(-1).mean())
    decision = {}
    for k in ('token','both'):
        hit = torch.stack([x[k+'_issued'][:,:,1] for x in raw.values()])
        free = torch.stack([x[k][:,:,1,0] for x in raw.values()])
        oracle = torch.stack([x[k+'_oracle'][:,:,1,0] for x in raw.values()])
        torch.testing.assert_close(free[hit],oracle[hit])
        decision[k] = {label:dict(n=int(mask.sum()),free=float(free[mask].mean()),
                                  oracle=float(oracle[mask].mean()))
                       for label,mask in [('hit',hit),('miss',~hit)]}
    draft = {k:v for k,v in draft.items() if v.ndim==3}
    pairs = [('state','token'),('token','loop'),('token','memory'),('memory','both'),
             ('loop','both'),('memory_swap','memory'),('both_swap','both'),
             ('both','both_oracle'),('token','token_oracle')]
    pairs += [('old',k) for k in ('state','token','loop','memory','both')]
    tests = [('free',k) for k in feedback if k!='free']
    tests += [('all','reset1'),('inject8','reset8')]
    results = dict(steps=steps,feedback=summarize(feedback,steps),draft=summarize(draft,steps),
        second_decision=decision,accuracies=accuracies,corrections=contrasts(feedback,tests,steps),ablation=contrasts(draft,pairs,steps))
    save(out/'summary.json',results)
    print(accuracies)


if __name__=='__main__':
    main()
