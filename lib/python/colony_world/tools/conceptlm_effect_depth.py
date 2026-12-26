"""Read the code at the closing delimiter, then predict the deeper residual on that position."""
import torch
import torch.nn.functional as F
import numpy as np
from colony_world.tools.conceptlm_effect_transfer import args,load,save,ridge

def main():
    torch.set_num_threads(4)
    _,out=args()
    ref=out.parent/'effects01'
    t=load(ref);s=load(out)
    models=torch.load(ref/'codes.pt',map_location='cpu',weights_only=True)['models']
    n=len(models['paired']['z'])
    y=torch.tensor([r['k'] for r in s['rows']])
    raw=torch.cat([t['x'][:n],s['x']]).float()
    result={}
    for layer in (0,1):
        a=raw[:,2,layer]
        x=F.normalize(a-a[:n].mean(0))
        end=raw[:,2,2]
        diff=end-end[:n].mean(0)
        # Compare to direct ridge at identical depth. Fit residuals on training data only.
        pred=x@ridge(x[:n],diff[:n])
        error=diff-pred
        baseline=error[n:].square().sum(1)
        result[str(layer)]={}
        # Diagnose shrinkage and sample-size confounding at the same evaluation points.
        norms=diff[n:].square().sum()
        controls={'mean':float(1-norms/baseline.sum())}
        for reg in (.3,1.,3.,10.,30.,100.,300.):
            estimate=x[n:]@ridge(x[:n],diff[:n],reg)
            controls[str(reg)]=float(1-(diff[n:]-estimate).square().sum()/baseline.sum())
        result[str(layer)]['controls']=controls
        print('controls',controls)
        cache={}
        extra=dict(models)
        for seed in (103,211,317):
            g=torch.Generator().manual_seed(seed)
            extra['random'+str(seed)]=dict(z=torch.arange(n)[torch.randperm(n,generator=g)]%3,perm=torch.arange(3))
        for name,model in extra.items():
            z=model['z']
            fit=z>=0
            key=int(fit.sum())
            if key not in cache:
                a=x[:n][fit]
                cache[key]=torch.linalg.solve(a@a.T+.1*torch.eye(len(a)),a@x[n:].T).T
            assignment=(cache[key]@F.one_hot(z[fit],3).float()).argmax(1)
            correct=model['perm'][assignment]==y
            centers=torch.stack([diff[:n][z==k].mean(0) for k in range(3)])
            center_err=(diff[n:]-centers[assignment]).square().sum()
            correction=torch.stack([error[:n][z==k].mean(0) for k in range(3)])
            mse=(error[n:]-correction[assignment]).square().sum(1)
            # Conditional transition, separate linear map per latent operation.
            conditional=torch.empty_like(error[n:])
            for k in range(3):
                select=z==k
                inp=x[:n][select]
                tar=diff[:n][select]
                wmat=torch.linalg.solve(inp@inp.T+.1*torch.eye(len(inp)),tar)
                conditional[assignment==k]=(x[n:][assignment==k]@inp.T)@wmat
            cond_err=(diff[n:]-conditional).square().sum(1)
            rng=np.random.default_rng(411)
            w=rng.multinomial(96,np.full(96,1/96),3000)
            gain=1-w@mse.view(96,-1).sum(1).numpy()/(w@baseline.view(96,-1).sum(1).numpy())
            cg=1-w@cond_err.view(96,-1).sum(1).numpy()/(w@baseline.view(96,-1).sum(1).numpy())
            r=dict(acc=float(correct.float().mean()),reduction=float(1-mse.sum()/baseline.sum()),
                   centroid_vs_mean=float(1-center_err/norms),
                   conditional=float(1-cond_err.sum()/baseline.sum()),conditional_ci=np.quantile(cg,[.025,.975]).tolist(),
                   ci=np.quantile(gain,[.025,.975]).tolist(),two=float(correct[:1008].float().mean()),
                   three=float(correct[1008:].float().mean()))
            result[str(layer)][name]=r
            print(layer,name,round(r['acc'],4),round(r['reduction'],5),round(r['conditional'],5))
    save(out/'depth.json',result)
if __name__=='__main__': main()
