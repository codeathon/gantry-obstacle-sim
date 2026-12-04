"""Sphero as a stand-in ferret: driver (real over BLE, or simulated), calibration from the
overhead camera, and a ferret behaviour emulator driven by config/ferret_profile.json.

Why its own package: the chase stack (src/chase) must stay hardware- and sim-free; this is
test equipment that plays the animal against it.
"""

from sphero.protocol import NOMINAL_CAPS, SpheroCaps, SpheroDriver, caps_for

__all__ = ["NOMINAL_CAPS", "SpheroCaps", "SpheroDriver", "caps_for"]
