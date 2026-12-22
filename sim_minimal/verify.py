"""
Check sim_minimal (reference and fast step) is bit-identical to sim_2d_exp's
default mode.

    python -m sim_minimal.verify [steps]
"""

import sys
import numpy as np

from sim_2d_exp.params import params
from sim_2d_exp.simulation import Simulation
from sim_minimal import sim, fast


def main(steps=2000):
    ref = Simulation()                      # full sim, default params
    pos, prefs = sim.init(params['seed'])
    assert np.array_equal(ref.pos, pos) and np.array_equal(ref.prefs, prefs), "init differs"
    pos_fast = pos.copy()

    for s in range(1, steps + 1):
        ref.step()
        pos = sim.step(pos, prefs)
        pos_fast = fast.step(pos_fast, prefs)
        for name, p in (("sim.step", pos), ("fast.step", pos_fast)):
            if not (np.array_equal(ref.pos, p) and np.array_equal(ref.prefs, prefs)):
                print(f"MISMATCH ({name}) at step {s}: "
                      f"max |pos diff| = {np.abs(ref.pos - p).max():.3e}")
                return 1
    print(f"OK: sim.step and fast.step bit-identical to sim_2d_exp for {steps} steps")
    return 0


if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000))
