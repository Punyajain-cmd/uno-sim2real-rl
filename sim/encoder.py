"""Single, direction-blind optical encoder (rising edges on a slotted disc)."""
import math


class SingleEncoder:
    def __init__(self, slots: int = 20):
        self.slots = int(slots)
        self.reset(None)

    def reset(self, rng=None):
        self.phase = float(rng.uniform(0.0, 1.0)) if rng is not None else 0.0
        self.revs = 0.0       # accumulated |revolutions| (direction unknown to the sensor)
        self.ticks = 0

    def advance(self, rpm_signed: float, dt: float) -> int:
        """Advance by dt at wheel speed rpm (sign ignored). Returns ticks counted in dt."""
        self.revs += abs(rpm_signed) * dt / 60.0
        new_ticks = int(math.floor(self.revs * self.slots + self.phase))
        d = new_ticks - self.ticks
        self.ticks = new_ticks
        return d


def ticks_to_rpm(dticks: float, dt_s: float, slots: int = 20) -> float:
    """rpm = dticks*60000/(slots*dt_ms), as in the logging firmware."""
    return dticks * 60.0 / (slots * dt_s)
