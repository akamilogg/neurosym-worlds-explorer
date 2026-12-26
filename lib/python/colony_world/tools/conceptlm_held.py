"""Final readout using the frozen validation weights."""
from colony_world.tools.conceptlm_score import run,args
if __name__=='__main__':
    _,out=args()
    run(out,True)
