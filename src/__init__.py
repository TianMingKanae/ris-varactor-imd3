"""Passive Varactor-RIS Bias-Dependent IMD3 & Nonlinear Beamforming Package."""
from .circuit import (
    PRESETS,
    VaractorCellSpec,
    HBLookupTable,
    HBTwoToneResult,
    linear_transfer,
    volterra_imd3_kernel,
    solve_hb_two_tone,
    build_hb_lut,
    solve_hb_ofdm_symbol,
)
from .channel import (
    RISScenario,
    make_self_imd3_scenario,
    make_blocker_coexistence_scenario,
    make_victim_nulling_scenario,
    thermal_noise_watts,
)
from .solvers import (
    ArrayEvalResult,
    evaluate_exact_hb,
    solve_linear_phase,
    solve_amplitude_aware_linear,
    solve_bias_backoff_heuristic,
    solve_common_phase_opt,
    solve_volterra_spatial_nulling,
    solve_hb_lut_nonlinear_opt,
)
