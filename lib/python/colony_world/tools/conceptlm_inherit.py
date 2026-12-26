"""Step 4 (1a): start the piece table from Qwen's own states.

For every piece code, the mean of Qwen's residual (blocks 13 and 26, normalized, fixed random projection
to 128 each, from general01/teacher, train rows only) at the last token of the piece. PCA of the 256-d
means to the model width, rescaled to the std of the random initialization (.14). Codes never seen in
the teacher rows keep their random initialization. Same table for input and output, as in the model.
"""
from pathlib import Path
import torch
from colony_world.tools.vector_fit import read
from colony_world.tools.conceptlm_general_train import load
from colony_world.tools.conceptlm_general_codec import COPY,STOP,ESC

GEN=Path('runs/spiral-graph/state_traffic_01/predictor/general01')

def piece_means(rows,items,spec,min_count=3):
    plan=read(GEN/'teacher/plan.json')
    idx=plan['indices']
    slots=set(spec.get('slots',()))
    total=torch.zeros(6144,256,dtype=torch.float64);count=torch.zeros(6144)
    for j in range(0,len(idx),64):
        d=load(GEN/f'teacher/{j}.pt')
        for i,x in zip(d['indices'],d['x']):
            p=len(rows[i]['p']);u=items[i].tolist()
            x=x.reshape(len(x),-1).double()
            for (code,_,_,a),(_,_,_,b) in zip(u,u[1:]):
                if code in (COPY,STOP,ESC) or code in slots or code<3: continue
                total[code]+=x[b-p];count[code]+=1
    seen=count>=min_count
    return total[seen]/count[seen,None],seen

def init_from_host(net,rows,data,std=.14):
    mean,seen=piece_means(rows,data['items'],data['spec'])
    centered=mean-mean.mean(0)
    u,s,v=torch.linalg.svd(centered,full_matrices=False)
    d=net.literal.weight.size(1)
    z=centered@v[:d].T
    z=z/z.std()*std
    with torch.no_grad():
        net.literal.weight[seen.to(net.literal.weight.device)]=z.float().to(net.literal.weight.device)
    print('inherited rows',int(seen.sum()),'variance kept',float((s[:d]**2).sum()/(s**2).sum()),flush=True)
