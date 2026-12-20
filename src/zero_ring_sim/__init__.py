"""zero_ring_sim: Official companion simulation library for ZERO-POINT (《零点》).

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

Modules
-------
vehicle_dynamics :
    Planar 3-DOF + 4-wheel rotational nonlinear vehicle model with combined-slip
    Pacejka friction-circle limits and Zero-Ring 1.0 (1000 Hz) fault-tolerant
    inboard electric torque-vectoring allocation.
cup37_control :
    Volume IV Cup #37 thin-wall paper cup 5-finger sEMG bionic hand admittance /
    impedance force-control closed-loop simulator with water slosh & buckling limits.
plotting :
    Publication-grade dark-theme (#0D1117 / titanium silver / #FF5A1F) figures.
"""

from .cup37_control import (
    Cup37Parameters,
    Cup37Result,
    run_cup37_benchmark,
    simulate_cup37,
)
from .vehicle_dynamics import (
    BoundaryState,
    ScenarioConfig,
    SimulationResult,
    VehicleParams,
    ZeroRingControllerParams,
    make_finland_140kph_scenario,
    make_jiading_160kph_scenario,
    simulate_vehicle,
)

__all__ = [
    "BoundaryState",
    "Cup37Parameters",
    "Cup37Result",
    "ScenarioConfig",
    "SimulationResult",
    "VehicleParams",
    "ZeroRingControllerParams",
    "make_finland_140kph_scenario",
    "make_jiading_160kph_scenario",
    "run_cup37_benchmark",
    "simulate_cup37",
    "simulate_vehicle",
]

__version__ = "1.0.0"
