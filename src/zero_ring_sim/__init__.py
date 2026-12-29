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
jeddah_storm :
    Seeded crosswind, torque degradation and dead reckoning.
operating_envelope :
    Paired numerical experiments on a speed / grip / wind grid.
signal_forensics :
    Su Ran's Ch. 84 causal phase-lag false-brake rejection & Ch. 89 Kumtag blind
    black-ice vs. shifting-sand suspension-fusion forensics.
benchmark :
    Zero-Ring Open Control Benchmark v1.0 with Professor Xu / Academician Zhou
    physical disqualification (DQ) gates.
plotting :
    Publication-grade dark-theme (#0D1117 / titanium silver / #FF5A1F) figures.
"""

from ._backend import HAS_RUST_CORE
from .benchmark import (
    BENCHMARK_VERSION,
    BUILTIN_CONTROLLERS,
    BenchmarkEntry,
    CupTaskResult,
    VehicleTaskResult,
    benchmark_payload,
    evaluate_controller,
    format_benchmark_table,
    load_benchmark_hooks,
    run_benchmark_suite,
)
from .controller_template import (
    allocate_wheel_torques,
    load_controller_from_file,
    simulate_with_custom_controller,
)
from .cup37_control import (
    Cup37Parameters,
    Cup37Result,
    Cup37SignalProbe,
    run_cup37_signal_probe,
    run_cup37_benchmark,
    simulate_cup37,
)
from .jeddah_storm import (
    NavigationResult,
    navigation_sensitivity,
    StormResult,
    simulate_jeddah,
    simulate_navigation,
    simulate_storm_batch,
)
from .operating_envelope import EnvelopeResult, Region, scan_operating_envelope
from .signal_forensics import (
    BlindSurfaceTrace,
    ClassifierEval,
    DisagreementGateRun,
    ExpansionJointParams,
    ExpansionJointResult,
    JointTrialTrace,
    KumtagBlindParams,
    KumtagBlindResult,
    SuRanForensicsSuite,
    run_expansion_joint_forensics,
    run_kumtag_blind_forensics,
    run_suran_signal_forensics,
)
from .telemetry import (
    ZPTEL_SCHEMA,
    build_storm_telemetry,
    build_vehicle_telemetry,
    save_telemetry,
    validate_telemetry_payload,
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
    "BENCHMARK_VERSION",
    "BUILTIN_CONTROLLERS",
    "BenchmarkEntry",
    "BlindSurfaceTrace",
    "BoundaryState",
    "ClassifierEval",
    "Cup37Parameters",
    "Cup37Result",
    "Cup37SignalProbe",
    "CupTaskResult",
    "DisagreementGateRun",
    "EnvelopeResult",
    "ExpansionJointParams",
    "ExpansionJointResult",
    "HAS_RUST_CORE",
    "JointTrialTrace",
    "KumtagBlindParams",
    "KumtagBlindResult",
    "NavigationResult",
    "Region",
    "ScenarioConfig",
    "SimulationResult",
    "StormResult",
    "SuRanForensicsSuite",
    "VehicleParams",
    "VehicleTaskResult",
    "ZPTEL_SCHEMA",
    "ZeroRingControllerParams",
    "allocate_wheel_torques",
    "benchmark_payload",
    "build_storm_telemetry",
    "build_vehicle_telemetry",
    "evaluate_controller",
    "format_benchmark_table",
    "load_benchmark_hooks",
    "load_controller_from_file",
    "make_finland_140kph_scenario",
    "make_jiading_160kph_scenario",
    "navigation_sensitivity",
    "run_benchmark_suite",
    "run_cup37_benchmark",
    "run_cup37_signal_probe",
    "run_expansion_joint_forensics",
    "run_kumtag_blind_forensics",
    "run_suran_signal_forensics",
    "save_telemetry",
    "scan_operating_envelope",
    "simulate_cup37",
    "simulate_jeddah",
    "simulate_navigation",
    "simulate_storm_batch",
    "simulate_vehicle",
    "simulate_with_custom_controller",
    "validate_telemetry_payload",
]

__version__ = "4.1.0"
