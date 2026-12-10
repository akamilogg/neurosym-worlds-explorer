"""The live colony stack on an HF host through colony_serving's fused Triton kernel, behind the hook interface.

Drop-in for MultiColonySinglePassHook where only generation / teacher-forced scoring is needed (Day sampling and
margins): arm(start=tensor) / disarm() / close(), `has_recurrence` for exact KV-cached margins. The stack members are
exported to temporary `.colony` bundles, registered in a ColonyRegistry as one named stack with the same budget
(`shared` / `sqrt` / `independent`, stack_cap_max) and served with the per-layer fused kernel (fused.py; eager
runtime as fallback). Equivalence: StackedColonyOp == MultiColonySinglePassHook (test_09, < 1e-5) and fused ==
eager (test_21). Not for Trace/Sleep (they need the hook's recorded internals) nor for gradients.
"""
import itertools
import tempfile
from pathlib import Path

import torch

_COUNTER = itertools.count()


class FusedStackHook:
    def __init__(self, model, stack_members, beta, layers=None, stack_budget="shared", stack_cap_max=2.5):
        from colony_serving import ColonyRegistry, export_colony_bundle
        from colony_serving.fused import get_fused
        from colony_serving.vllm_plugin import infer_host_dimensions, patch_model_for_colonies
        if layers is not None and list(layers) != list(range(model.config.num_hidden_layers)):
            raise ValueError("FusedStackHook needs the colony on every layer (layers=None)")
        self.model = model
        dev = next(model.parameters()).device
        L, H, d = infer_host_dimensions(model)
        self._tmp = tempfile.TemporaryDirectory(prefix="fused_stack_")
        self.reg = ColonyRegistry(dev, host_L=L, host_H=H, host_d_model=d)
        names = []
        for k, m in enumerate(stack_members):
            cid = f"m{k}"
            bdir = export_colony_bundle(
                Path(self._tmp.name) / f"{cid}.colony", cid, colony=m["colony"], world_j=int(m["world_j"]),
                mu_x=m["mu_x"], sd_x=m["sd_x"], pca_bases=m.get("pca_bases"), f_scale=float(m["f_scale"]),
                beta=float(beta), dtype=torch.float32,
            )
            self.reg.register(bdir)
            names.append((cid, float(m["f_scale"])))
        self.sid = "day_stack"
        self.reg.register_stack(self.sid, names, stack_budget=stack_budget, stack_cap_max=stack_cap_max)
        op = self.reg.get_op(self.sid)
        self.fused = get_fused(op) is not None
        self.has_recurrence = any(bool(getattr(o, "top_down", False)) and float(getattr(o, "step_decay", 0.0)) > 0
                                  for o, _ in op.members)
        patch_model_for_colonies(model)
        self._prev, self._rids = None, []

    def arm(self, start=0, **_):
        from colony_serving.vllm_plugin import _THREAD_CTX, ColonyExecutionContext, DenseBatchPlan
        if not isinstance(start, torch.Tensor):
            raise ValueError("FusedStackHook.arm needs a per-row start tensor")
        st = [int(x) for x in start.tolist()]
        n = next(_COUNTER)
        self._rids = [f"d{n}_{i}" for i in range(len(st))]
        for r in self._rids:
            self.reg.alloc_request(r, self.sid)
        plan = DenseBatchPlan(colony_ids=[self.sid] * len(st), req_ids=self._rids, f_scales=[1.0] * len(st),
                              start_per_row=st)
        self._prev = getattr(_THREAD_CTX, "current", None)
        _THREAD_CTX.current = ColonyExecutionContext(registry=self.reg, dense_plan=plan)

    def disarm(self):
        from colony_serving.vllm_plugin import _THREAD_CTX
        _THREAD_CTX.current = self._prev
        self._prev = None
        for r in self._rids:
            self.reg.free_request(r)
        self._rids = []

    def close(self):
        from colony_serving.vllm_plugin import unpatch_model_for_colonies
        if self._rids:
            self.disarm()
        unpatch_model_for_colonies(self.model)
        self._tmp.cleanup()
