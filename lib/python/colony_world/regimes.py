"""The two calibrated regimes of SPEC-MUNDO-COLONIAS §7 (CO2, 28/11/2026, §14.4; recalibrated 29/11/2026, §14.12).

Calibrated with colony_world.calibrate on Qwen2.5-0.5B's graph (24 layers, k=8, seed 11: sources at layers 2 and 8,
6 hops apart both ways) by references with fixed behaviour only - no evolved population was looked at. The two share
everything but what moving costs:
- relays: crossing the 6 hops costs 1.81 stores; the stayer dies 35% before the end of its off half; the hand chain -
  a ring of 12 along the two directed ways, each giving to the next - keeps its weakest member at 38% of a store;
- crossing: crossing costs 0.25 stores, so a traveller with a full store arrives and follows the sources; the stayer
  and the chain as in relays.
The first calibration (transfer_loss 0.1) let the chain give back along the way there through three edges the graph
does not have; with a legal chain no fraction given keeps it alive at that loss: only 0.02 does (§14.12).
"""
from .calibrate import FIXED
from .world import ColonyPhysics

BASE = FIXED | dict(flux=0.2, resource_decay=0.02, storage=0.5, transfer_loss=0.02)
RELAYS = BASE | dict(move_cost=0.15)
CROSSING = BASE | dict(move_cost=0.02)
# what the calibration fixed only for its references, not for a life (a population lives, reproduces and learns)
FOR_REFERENCES_ONLY = ("capacity", "initial", "species", "learn_every", "signal_cost", "rep_threshold",
                       "cross_threshold")


def physics(regime, **overrides):
    """The physics of a regime for a life: the calibrated parameters, with the references' own settings left to the
    life's defaults unless given. Reproducing must fit in the store: by default an individual reproduces above 80% of a
    full store and crosses above 70%, and founders start with a full store (the same reserves for every group, §6)."""
    chosen = {"relays": RELAYS, "crossing": CROSSING}[regime]
    calibrated = {k: v for k, v in chosen.items() if k not in FOR_REFERENCES_ONLY}
    S = calibrated["storage"]
    life = dict(rep_threshold=0.8 * S, cross_threshold=0.7 * S, energy0=S)
    return ColonyPhysics(**(calibrated | life | overrides))
