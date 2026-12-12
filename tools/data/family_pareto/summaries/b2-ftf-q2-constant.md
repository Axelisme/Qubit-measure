**Readers:** framework-dev. Read one scenario's measured outcomes and provenance.

# b2-ftf-q2-constant

Provenance: {"dirty":false,"exclusive":true,"head":"9265320aa0c5d5f3abd903366216bbd97bb2bc65","started_at_utc":"2026-12-12T07:02:45.867985+00:00","tree":"f096b862e8d2aff05ec6b1d32a5037e905a3be28"}

Measured pinned families: t4, adiabatic_map, flux_dop853, slow_envelope, dyson, single_tone_rwa, floquet_period, t6, single_tone_gate, shaped_sambe, gate_cache, period_table, common_frame, multitone_gate, multitone_rwa, floquet, dop853.

Manifest: `11265157a9f7af181daac292c3d691e4354650996e6377aadf235d82b8ca01c0`. Physical: `d6f14838637354ddf4328dee3b316810c8407eb9c3e71fdfe8ecc8fa4325d5d0`. Oracle: `a95deed69cb9f9b25847bc675e044cd1188df0649107ed54e82416640a0f4317`.

Times describe this table only; differences between runs do not establish faster/slower families.

| Policy | Status | Final density error | Attribution | Whitelist | Companions | Refusal or timeout detail |
| --- | --- | ---: | --- | --- | --- | --- |
| t4 | not_candidate | None | target | ('t4',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | not_candidate | None | target | ('adiabatic_map',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | not_candidate | None | target | ('flux_dop853',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | not_candidate | None | target | ('slow_envelope',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| dyson | guard_or_precondition | None | target | ('dyson',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; dyson: requires a constant fixed-flux tone, r <= 0.1 |
| single_tone_rwa | guard_or_precondition | None | target | ('single_tone_rwa',) | () | accuracy guard failed (single_tone_rwa: 1) |
| floquet_period | over_limit | 0.005686046486005519 | target | ('floquet_period',) | () | — |
| t6 | qualified | 0.000144801125920635 | target | ('t6',) | () | — |
| single_tone_gate | not_candidate | None | target | ('single_tone_gate',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | not_candidate | None | target | ('shaped_sambe',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | not_candidate | None | target | ('gate_cache',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| period_table | not_candidate | None | target | ('period_table',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| common_frame | not_candidate | None | target | ('common_frame',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_gate | not_candidate | None | target | ('multitone_gate',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_rwa | not_candidate | None | target | ('multitone_rwa',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| floquet | not_candidate | None | target | ('floquet',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | not_candidate | None | target | ('dop853',) | () | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |

| Policy | Mode | Wall median s | Process CPU median s | Samples | Unmeasured reason |
| --- | --- | ---: | ---: | ---: | --- |
| t4 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| t4 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| t4 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| dyson | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; dyson: requires a constant fixed-flux tone, r <= 0.1 |
| dyson | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; dyson: requires a constant fixed-flux tone, r <= 0.1 |
| dyson | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; dyson: requires a constant fixed-flux tone, r <= 0.1 |
| single_tone_rwa | first_evolve | None | None | 0 | accuracy guard failed (single_tone_rwa: 1) |
| single_tone_rwa | warm_clear_history | None | None | 0 | accuracy guard failed (single_tone_rwa: 1) |
| single_tone_rwa | warm_retain_history | None | None | 0 | accuracy guard failed (single_tone_rwa: 1) |
| floquet_period | first_evolve | 0.03434527000013077 | 0.03434213399999919 | 5 | — |
| floquet_period | warm_clear_history | 0.03401349000000664 | 0.034007853000002086 | 5 | — |
| floquet_period | warm_retain_history | 0.034557339000002685 | 0.03454194299999713 | 5 | — |
| t6 | first_evolve | 0.8115533739999137 | 0.8112615830000003 | 5 | — |
| t6 | warm_clear_history | 0.8095827929998904 | 0.8094318690000009 | 5 | — |
| t6 | warm_retain_history | 0.8072791330000655 | 0.8072232779999986 | 5 | — |
| single_tone_gate | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_gate | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_gate | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| period_table | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| period_table | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| period_table | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| common_frame | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| common_frame | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| common_frame | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_gate | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_gate | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_gate | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_rwa | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_rwa | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| multitone_rwa | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| floquet | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain plateau: points [0], segments [0]; no permitted family supports this input domain |
