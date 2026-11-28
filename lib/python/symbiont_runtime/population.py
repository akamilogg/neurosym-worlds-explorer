"""GPU candidate batches with a shared Qwen checkpoint and private states."""
from contextlib import ExitStack
import torch
from transformers import StaticCache
from . import fused
from .swarm import FactorSwarm


class BatchCache(StaticCache):
    """Positions advance monotonically into zeroed slots; completed rows stay zero there."""
    def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
        mask=self.active[:,None,None,None]
        return super().update(torch.where(mask,key_states,0.),torch.where(mask,value_states,0.),
                              layer_idx,cache_kwargs)


class BatchSites:
    def __init__(self,binding,rows,internal_steps=None):
        if internal_steps is not None and (type(internal_steps) is not int or internal_steps not in (1,2,4)):
            raise ValueError('internal_steps must be None (delayed), 1, 2, or 4')
        self.internal_steps=internal_steps
        self.binding=binding
        w=binding.base
        self.state=tuple(w.new_zeros(shape) for shape in
                         [(rows,w.numel()),(rows,w.numel(),4),(rows,w.numel(),8)])
        self.outputs=tuple(t.clone() for t in self.state)
        self.invalid=torch.zeros(rows,device=w.device,dtype=torch.int32)
        self.aa=binding.A.T@binding.A
        self.bb=binding.B@binding.B.T

    def reset(self,code=None):
        for src,dst in zip(self.state,self.outputs):
            src.zero_()
            dst.zero_()
        if code is not None:
            self.state[2].copy_(code)
        self.invalid.zero_()

    def factors(self,d):
        b=self.binding
        db,da=d.split([b.B.numel(),b.A.numel()],dim=1)
        return db.reshape(-1,*b.B.shape),da.reshape(-1,*b.A.shape)

    def step(self,x,y,weights,ids,phase,active,control):
        b=self.binding
        x=x[:,0].float()
        h0=x@b.B.T
        for _ in range(self.internal_steps or 1):
            h,corrected=self.readout(x,y,h0)
            self.advance(x,h,corrected,weights,ids,phase,active,control)
        if self.internal_steps is not None:
            _,corrected=self.readout(x,y,h0)
        return corrected

    def readout(self,x,y,h0):
        b=self.binding
        db,da=self.factors(self.state[0])
        h=h0+(db@x.unsqueeze(2)).squeeze(2)
        correction=(da*h[:,None]+b.A*(h-h0)[:,None]).sum(2)
        return h,y+correction[:,None].to(y.dtype)

    def advance(self,x,h,y,weights,ids,phase,active,control):
        b=self.binding
        r,i=b.B.shape
        j=b.A.size(0)
        s=self.state[1]
        sb,sa=s[:,:,:2].split([r*i,j*r],dim=1)
        sb=sb.reshape(-1,r,i,2)
        sa=sa.reshape(-1,j,r,2)
        sums=(sb.sum(1),sb.sum(2)+sa.sum(1),sa.sum(2))
        def normalized(t):
            return (t/t.square().mean(1,keepdim=True).sqrt().clamp_min(1e-6)).clamp(-5,5).contiguous()
        xyz=tuple(normalized(t) for t in (x,h,y[:,0].float()))
        fused.proposals(weights,ids,b,xyz,sums,self.state,phase,active,self.outputs,self.invalid,control)
        nd,ns,nc=self.outputs
        db,da=self.factors(nd)
        p=da.transpose(1,2)@da
        t=db@db.transpose(1,2)
        cross=(da.transpose(1,2)@b.A)*(db@b.B.T).transpose(1,2)
        linear=(p*self.bb+2*cross+self.aa*t).sum((1,2))
        quad=(p*t).sum((1,2))
        a2=da.square().sum((1,2))
        b2=db.square().sum((1,2))
        ok=(torch.isfinite(linear+quad)&(linear>=-1e-5*((a2+self.aa.trace())*(b2+self.bb.trace())).clamp_min(1e-12))
            &(quad>=-1e-5*(a2*b2).clamp_min(1e-12))&torch.isfinite(ns).all((1,2)))
        self.invalid.bitwise_or_((active & ~ok).int())
        size=linear.clamp_min(0).sqrt()+quad.clamp_min(0).sqrt()
        scale=torch.where(size<=b.bound,1.,b.bound/size.clamp_min(1e-30))
        keep=active & (self.invalid==0)
        for old,new in zip(self.state,(nd*scale[:,None],ns,nc)):
            old.copy_(torch.where(keep.reshape((-1,)+(1,)*(old.ndim-1)),new,old))


class Rollout:
    """One graph for fixed prefix/generation capacities, reused across genomes and cases."""
    def __init__(self,model,rank,layers,seed,rows,prefix,steps,stop,control="active",*,layer_indices=None,internal_steps=None):
        if min(prefix,rows,steps,rank,layers)<1 or layers>len(model.model.layers):
            raise ValueError("Invalid rollout dimensions")
        self.model=model.eval().requires_grad_(False)
        self.device=model.device
        self.rows,self.prefix,self.steps=rows,prefix,steps
        self.stop=tuple(stop)
        self.control=control
        self.modules=[]
        self.sites=[]
        indices=list(range(len(model.model.layers)-layers,len(model.model.layers))) if layer_indices is None else list(layer_indices)
        if len(indices)!=layers or indices!=sorted(set(indices)) or min(indices)<0 or max(indices)>=len(model.model.layers):
            raise ValueError("Expected distinct ascending layer indices matching the layer count")
        for index in indices:
            mod=model.model.layers[index].self_attn.o_proj
            binding=FactorSwarm(mod.weight,rank,index,index/max(1,len(model.model.layers)-1),seed,None)
            self.modules.append(mod)
            self.sites.append(BatchSites(binding,rows,internal_steps))
        dev=self.device
        self.ids=torch.arange(rows,device=dev)
        self.weights=fused.pack(torch.zeros(rows,2288,device=dev))
        self.prompt=torch.zeros(prefix,device=dev,dtype=torch.long)
        self.length=torch.ones(1,device=dev,dtype=torch.long)
        self.pos=torch.zeros(1,device=dev,dtype=torch.long)
        self.last=torch.zeros(rows,device=dev,dtype=torch.long)
        self.alive=torch.ones(rows,device=dev,dtype=torch.bool)
        self.bad=torch.zeros_like(self.alive)
        self.output=torch.zeros(rows,steps,device=dev,dtype=torch.long)
        self.cache=BatchCache(config=model.config,batch_size=rows,max_cache_len=prefix+steps,
                               device=dev,dtype=model.dtype)
        self.cache.active=self.alive
        self.graph=None

    def reset(self,codes):
        self.cache.reset()
        self.pos.zero_()
        self.output.fill_(-1)
        self.last.zero_()
        self.alive.fill_(True)
        self.bad.zero_()
        for n,s in enumerate(self.sites):
            s.reset(None if codes is None else codes[n])

    def forward_token(self,token,prompt_phase):
        phase=torch.where(prompt_phase,-1.,1.).expand(self.rows).contiguous()
        with ExitStack() as stack:
            for mod,sites in zip(self.modules,self.sites):
                def hook(module,inputs,out,sites=sites):
                    return sites.step(inputs[0],out,self.weights,self.ids,phase,self.alive,self.control)
                stack.callback(mod.register_forward_hook(hook).remove)
            logits=self.model(input_ids=token[:,None],past_key_values=self.cache,use_cache=True,
                              cache_position=self.pos).logits[:,0]
        self.bad.logical_or_(self.alive & ~torch.isfinite(logits).all(1))
        for sites in self.sites:
            self.bad.logical_or_(sites.invalid!=0)
        return logits

    def tick(self):
        prompt_phase=self.pos<self.length
        token=torch.where(prompt_phase,self.prompt.index_select(0,self.pos.clamp_max(self.prefix-1)),self.last)
        logits=self.forward_token(token,prompt_phase)
        next_id=logits.argmax(1)
        col=self.pos-self.length+1
        writing=self.alive & (col>=0) & (col<self.steps)
        column=col.clamp(0,self.steps-1)
        self.output.index_copy_(1,column,torch.where(writing[:,None],next_id[:,None],
                                                     self.output.index_select(1,column)))
        stopped=torch.zeros_like(self.alive)
        for eos in self.stop:
            stopped.logical_or_(next_id==eos)
        self.last.copy_(next_id)
        self.alive.logical_and_(~(writing & stopped) & ~self.bad & (col<self.steps-1))
        self.pos.add_(1)

    @torch.inference_mode()
    def run(self,genomes,prompt,codes=None,support=False,*,response_steps=None):
        steps=self.steps if response_steps is None else response_steps
        if not 1<=steps<=self.steps:
            raise ValueError("Invalid response length")
        if not 0<len(prompt)<=self.prefix or genomes.shape!=(self.rows,2288):
            raise ValueError("Rollout shape mismatch")
        for target,source in zip(self.weights,fused.pack(genomes)):
            target.copy_(source)
        self.prompt[:len(prompt)].copy_(prompt)
        self.length.fill_(len(prompt))
        self.reset(codes)
        if self.graph is None:
            stream=torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.tick()
            torch.cuda.current_stream().wait_stream(stream)
            self.reset(codes)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.tick()
            self.reset(codes)
        for _ in range(len(prompt)+(0 if support else steps-1)):
            self.graph.replay()
        return self.output.clone(),self.bad.clone(),[s.state[2].clone() for s in self.sites] if support else None
