"""T: Q's exact streams with only independent, tied input/output embeddings."""
from colony_world.tools.conceptlm_general_train import args,load
from colony_world.tools.conceptlm_k_fit import write

def main():
    _,out=args()
    q=load(out/'Q.pt')
    enc=load(out/'Q_encoder.pt')
    assert enc['spec']==q['spec']
    spec=dict(q['spec'],roles=None)
    spec['bits']=sum(8+18*len(spec['spans'].get(u,[u])) for u in spec['symbols'])
    assert spec['bits']+10*len(spec['symbols'])==q['spec']['bits']
    write(out,'T',dict(enc,spec=spec),q['items'])
    print('streams',len(q['items']),'dictionary',spec['bits'])
if __name__=='__main__':main()
