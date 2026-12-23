"""Evaluate forecasts without injecting real states after the starting boundary."""
import torch
from colony_world.tools.vector_fit import args,read,save,digest,inputs
from colony_world.v3.temporal_state import SequenceBank,TemporalState
from colony_world.v3.vector_sequence import VectorSequence


def forecast(net,x,prompt,pos,tau,age,steps):
    if isinstance(net,VectorSequence):
        return net(x,prompt,pos,tau,age,steps)
    # Legacy model trained on 15-position segments. Feed back at segment ends.
    parts = []
    for j in range(0,steps,15):
        z,_ = net(x,prompt,pos+j,tau,age+j,min(steps-j,15))
        parts.append(z)
        x = z[:,-1]*net.scale+net.mean
    return torch.cat(parts,1)


def metrics(pred,target,base):
    # All rows at one time, centered separately across questions.
    a,b = [x-x.mean(0) for x in (pred,target)]
    if torch.equal(pred,pred[:1].expand_as(pred)):
        a.zero_()
    mse = (pred-target).square().mean()
    denom = (base-target).square().mean()
    dot = (a*b).sum()
    return dict(mse=float(mse),skill=float(1-mse/denom.clamp_min(1e-12)),
                spread=float(a.norm()/b.norm().clamp_min(1e-12)),
                corr=float(dot/(a.norm()*b.norm())) if a.norm()>0 and b.norm()>0 else None,
                per_row=(pred-target).square().mean(-1).tolist())


@torch.no_grad()
def evaluate(train,test,nets):
    result = {}
    ref = nets['progressive']
    d = ref.res//2
    for start in [0,32,64,96]:
        for regime in ['greedy','sample']:
            def select(bank):
                return torch.where((bank.temp==0 if regime=='greedy' else bank.temp>0)
                                   & (bank.length>=start+32))[0]
            ids,learn = select(test),select(train)
            if min(len(ids),len(learn))<2:
                continue
            def batch(bank,rows):
                return bank.batch(rows,torch.full_like(rows,start-1),32)
            b = batch(test,ids)
            expected = ref.normalize(b['target'])
            avg = ref.normalize(batch(train,learn)['target']).mean(0,keepdim=True)
            preds = {name:forecast(net,*inputs(b),32) for name,net in nets.items()}
            preds['position'] = avg.expand_as(expected)
            preds['persist'] = ref.normalize(b['x'])[:,None].expand_as(expected)
            preds['mean'] = torch.zeros_like(expected)
            # Conditional one-step control, never fed to the autonomous trajectories.
            for name,net in nets.items():
                states = torch.cat([b['x'][:,None],b['target'][:,:-1]],1)
                ticks = torch.arange(32,device=ids.device)
                one = forecast(net,states.flatten(0,1),b['prompt'].repeat_interleave(32,0),
                     (b['pos'][:,None]+ticks).flatten(),b['tau'].repeat_interleave(32),
                     (b['age'][:,None]+ticks).flatten(),1)
                preds[name+'_reset'] = one.view_as(expected)
            group = dict(uid=[test.uid[i] for i in ids.tolist()],n_train=len(learn),fields={})
            for field,s in [('layer26',slice(0,d)),('output',slice(d,2*d)),('kv',slice(2*d,None))]:
                stats = {}
                for t in (1,2,4,8,16,32):
                    y,baseline = expected[:,t-1,s],preds['position'][:,t-1,s]
                    stats[t] = {name:metrics(z[:,t-1,s],y,baseline) for name,z in preds.items()}
                group['fields'][field] = stats
            result[f'{regime}_{start}'] = group
    return result


def main():
    root,out = args()
    assert read(out/'plan.json')['traffic']==digest(root/'manifest.json')
    nets = {}
    for name in ['natural','teacher','progressive']:
        old = name=='natural'
        folder = root/'predictor/natural' if old else out
        path = folder/('selected.pt' if old else name+'.pt')
        if digest(path)!=read(folder/('finished.json' if old else name+'.json'))['hash']:
            raise ValueError('model changed')
        d = torch.load(path,weights_only=True,map_location='cuda')
        net = (TemporalState if old else VectorSequence)(**d['config']).cuda()
        net.load_state_dict(d['state'])
        nets[name] = net.eval()
        assert torch.equal(net.mean,nets['natural'].mean) and torch.equal(net.scale,nets['natural'].scale)
    train = SequenceBank(root,'train','cuda')
    seen = set(train.uid)
    for split in ('dev','diagnostic'):
        test = SequenceBank(root,split,'cuda')
        assert not seen.intersection(test.uid)
        seen.update(test.uid)
        assert test.uid==[q['uid'] for q in read(root/'panels.json')[split] for _ in range(5)]
        stats = evaluate(train,test,nets)
        save(out/(split+'.json'),stats)
        print(split)
        for t,models in stats['greedy_32']['fields']['output'].items():
            print(t,{k:round(v['mse'],3) for k,v in models.items()})
        del test


if __name__=='__main__':
    main()
