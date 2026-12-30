"""Fixed FTF chip parameters for the published benchmark scenes.

Copied from source commit 303074e166d1a563addfab4fd94717d958a7dd56.
These values do not follow later experiment or lab-template changes. This file
performs no I/O and imports no lab definitions. Model cutoffs are not reduced.
The tool overrides only FTF retained_levels from 16 to 32, keeping local 4x4x4.
At the specified CZ working point, the conditional-phase comparison needed at
least 25 joint states to reach 0.5 degrees; 32 leaves margin. This does not show
convergence for arbitrary CZ pulses or the full native/local model.
"""

from pydantic import JsonValue

FTF_MODEL: dict[str, JsonValue] = {
    "format": "zcu.ftf",
    "version": 2,
    "chip": {
        "f1": {
            "ej_ghz": 6.27,
            "ec_ghz": 1.41,
            "el_ghz": 0.8,
            "q_cap": 1000000.0,
            "q_ind": 100000000.0,
            "xqp": 2e-07,
            "aphi": 2e-06,
        },
        "coupler": {
            "ejmax_ghz": 16.4,
            "ec_ghz": 0.32,
            "asymmetry": 0.58536585,
            "ng": 0.0,
            "q_cap": 1000000.0,
            "aphi": 2e-06,
        },
        "f2": {
            "ej_ghz": 5.71,
            "ec_ghz": 1.3,
            "el_ghz": 0.59,
            "q_cap": 1000000.0,
            "q_ind": 100000000.0,
            "xqp": 2e-07,
            "aphi": 2e-06,
        },
        "g_f1_coupler_ghz": 0.157,
        "g_f2_coupler_ghz": 0.156,
        "g_f1_f2_ghz": 0.055,
        "temperature_k": 0.05,
    },
    "dc_bias": {
        "offset_phi0": {"f1": 0.48, "coupler": 0.2, "f2": 0.49},
        "sources": {
            "f1_bias": {
                "unit": "A",
                "limits": [-0.02, 0.02],
                "initial": 0.0,
                "ramp_step": 1e-06,
                "flux_per_unit": {"f1": 128.2, "coupler": 2, "f2": -1},
            },
            "coupler_bias": {
                "unit": "A",
                "limits": [-0.02, 0.02],
                "initial": 0.0,
                "ramp_step": 1e-06,
                "flux_per_unit": {"f1": 1.5, "coupler": 125.0, "f2": -1.5},
            },
            "f2_bias": {
                "unit": "A",
                "limits": [-0.02, 0.02],
                "initial": 0.0,
                "ramp_step": 1e-06,
                "flux_per_unit": {"f1": -1, "coupler": 2, "f2": 122.0},
            },
        },
    },
    "drive_lines": {
        "f1_charge": {
            "gen_ch": 2,
            "operator": "charge",
            "charge_drive_ghz_per_gain": {
                "f1": {"real": 0.1, "imag": 0.0},
                "coupler": {"real": 0.01, "imag": 0.0},
                "f2": {"real": 0.0, "imag": 0.0},
            },
        },
        "f2_charge": {
            "gen_ch": 3,
            "operator": "charge",
            "charge_drive_ghz_per_gain": {
                "f1": {"real": 0.0, "imag": 0.0},
                "coupler": {"real": 0.01, "imag": 0.0},
                "f2": {"real": 0.1, "imag": 0.0},
            },
        },
    },
    "readout": {
        "drive": {"gen_ch": 0, "input_per_gain": 10.0},
        "resonators": {
            "r1": {
                "frequency_ghz": 7.19,
                "charge_coefficients_ghz": {"f1": 0.03, "coupler": 0.005, "f2": 0.0},
                "kappa_external_mhz": 1.0,
                "kappa_internal_mhz": 0.1,
                "mismatch_phase_rad": 0.2,
                "thermal_occupation": 0.0,
            },
            "r2": {
                "frequency_ghz": 7.08,
                "charge_coefficients_ghz": {"f1": 0.0, "coupler": 0.005, "f2": 0.03},
                "kappa_external_mhz": 1.0,
                "kappa_internal_mhz": 0.1,
                "mismatch_phase_rad": -0.15,
                "thermal_occupation": 0.0,
            },
        },
        "adc": {
            "ro_ch": 0,
            "gain": 100.0,
            "phase_deg": 0.0,
            "time_of_flight_ns": 400.0,
            "background": {
                "ripple_depth": 0.088,
                "ripple_period_mhz": 68.0,
                "ripple_phase_deg": 0.0,
                "slope_db_per_ghz": -4.0,
                "pivot_ghz": 7.0,
                "extra_ripples": [
                    {"depth": 0.066, "period_mhz": 44.0, "phase_deg": 25.0},
                    {"depth": 0.044, "period_mhz": 308.0, "phase_deg": -40.0},
                    {"depth": 0.043, "period_mhz": 52.6, "phase_deg": 113.0},
                ],
                "roughness": {"amplitude": 0.02, "correlation_mhz": 50.0, "seed": 82},
                "band_edges": {"low": {"corner_ghz": 3.7, "rolloff_db_per_ghz": 100.0}},
            },
            "offset_adc": [0.0, 0.0],
            "noise_psd_adc2_ns": 1.0,
        },
    },
    "numerics": {
        "projection_weight_floor": 1e-09,
        "truncation": {
            "f1": {"native_cutoff": 24, "levels": 4},
            "coupler": {"charge_cutoff": 8, "levels": 4},
            "f2": {"native_cutoff": 24, "levels": 4},
            "retained_levels": 32,
        },
        "solver": {
            "rtol": 1e-08,
            "atol": 1e-10,
            "max_step_ns": 0.1,
            "bath_segment_ns": 2.0,
        },
        "seed": 123,
        "time_scale": 1.0,
    },
}
