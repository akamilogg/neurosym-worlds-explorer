"""Verify serialized audit results in a clean CPU process without vLLM overrides."""
import argparse
import json
from pathlib import Path
import torch

from colony_world.tools.vector_vllm_audit import BASE,compare


def load(p):
    return torch.load(str(p),mmap=True,weights_only=True,map_location='cpu')


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def counts(trace):
    stats = {}
    for test,rows in trace['tests'].items():
        stats[test] = dict(total=len(rows),tokens=sum(r['common']==97 for r in rows.values()),
            same_prefix_states=sum(all(r[k]['different']==0 for k in ('layer26','output','kv'))
                                   for r in rows.values()))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--previous',required=True)
    args = parser.parse_args()
    if not all(name.isidentifier() for name in vars(args).values()):
        raise ValueError('bad run')
    out = BASE.parent/args.name
    old = BASE.parent/args.previous
    reports = [read(out/(m+'.json')) for m in ['invariant','default']]
    for key in ['code','uid','gpu','version','weights','torch']:
        assert reports[0][key]==reports[1][key]
    a = load(out/'invariant.pt')
    b = load(old/'invariant.pt')
    for key in ('weights','gpu','version','torch'):
        assert read(old/'invariant.json')[key]==reports[0][key]
    ref = load(BASE.parent/'capacity01/forks.pt')
    assert reports[0]['uid']==ref['uid'][:16]
    matched = [i for i,t in enumerate(a['tokens']) if t[:96]==ref['prefix'][i].tolist()]
    summary = {r['mode']:counts(r) for r in reports}
    summary['across_processes'] = dict(tokens=a['tokens']==b['tokens'],
        states=torch.equal(a['states'].view(torch.int16),b['states'].view(torch.int16)))
    summary['old_engine'] = dict(matched_prefix96=len(matched),n=len(a['tokens']))
    if matched:
        diff = compare(a['states'][matched,-8:].flatten(0,1),ref['history'][matched].flatten(0,1))
        summary['old_engine']['same_prefix_last8'] = diff
    print(summary)
    (out/'comparison.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    torch.set_num_threads(3)
    main()
