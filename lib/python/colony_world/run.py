"""Running a colony world without its host (SPEC-MUNDO-COLONIAS §4.2, CO1): with no host there is nothing for the CPU
to do between ticks, so on CUDA a block of ticks is one CUDA Graph and the loop only replays it."""
import torch


class Ticker:
    """Advances a ColonyWorld by blocks of `block` ticks, each block one captured graph on CUDA (eagerly elsewhere)."""

    def __init__(self, world, block=50, capture=None):
        self.world, self.block = world, block
        self.capture = world.dev.type == "cuda" if capture is None else capture
        self.graph = None
        self.version = None

    def _capture(self):
        """One graph for `block` ticks. Warming it up runs a tick, so the world is put back as it was."""
        w = self.world
        before = w.state()
        stream = torch.cuda.Stream(device=w.dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            w.advance()
        torch.cuda.current_stream().wait_stream(stream)
        w.restore(before)
        self.version = getattr(w, "graph_version", 0)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for _ in range(self.block):
                w.advance()
        w.restore(before)

    @torch.inference_mode()
    def run(self, ticks):
        """`ticks` more ticks: whole blocks replayed, the rest one by one."""
        w = self.world
        if not self.capture:
            for _ in range(ticks):
                w.advance()
            return
        if self.graph is not None and self.version != getattr(w, "graph_version", 0):
            self.graph = None  # the world changed what a tick does since the capture (ColonyWorld.graph_version)
        if self.graph is None and ticks >= self.block:
            self._capture()
        for _ in range(ticks // self.block):
            self.graph.replay()
        for _ in range(ticks % self.block):
            w.advance()
