**Readers:** framework-dev. Read one scenario's measured outcomes and provenance.

# feature_integer_shaped_overlap

Provenance: {"dirty":false,"exclusive":true,"head":"9265320aa0c5d5f3abd903366216bbd97bb2bc65","started_at_utc":"2026-12-12T06:57:18.025208+00:00","tree":"f096b862e8d2aff05ec6b1d32a5037e905a3be28"}

Measured pinned families: t4, adiabatic_map, flux_dop853, slow_envelope, dyson, single_tone_rwa, floquet_period, t6, single_tone_gate, shaped_sambe, gate_cache, period_table, common_frame, multitone_gate, multitone_rwa, floquet, dop853.

Manifest: `2de34dec524c242c14305b2a1e1697ce256de730210d09e767da4e0937dedb3e`. Physical: `8db1543c8f0ad738fca92260f3cd6b52ff5e2f968bd16ac35f7387b6df2cea91`. Oracle: `302e6b6f8e60b5e0b66aac1e74673222bd3a78fa01743b8dceba98041a6a2038`.

Times describe this table only; differences between runs do not establish faster/slower families.

| Policy | Status | Final density error | Attribution | Whitelist | Companions | Refusal or timeout detail |
| --- | --- | ---: | --- | --- | --- | --- |
| t4 | not_candidate | None | target | ('t4',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | not_candidate | None | target | ('adiabatic_map',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | not_candidate | None | target | ('flux_dop853',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | not_candidate | None | target | ('slow_envelope',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dyson | not_candidate | None | target | ('dyson',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_rwa | not_candidate | None | target | ('single_tone_rwa',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet_period | not_candidate | None | target | ('floquet_period',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| t6 | not_candidate | None | target | ('t6',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_gate | not_candidate | None | target | ('single_tone_gate',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | not_candidate | None | target | ('shaped_sambe',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | not_candidate | None | target | ('gate_cache',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| period_table | not_candidate | None | target | ('period_table',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| common_frame | guard_or_precondition | None | target | ('common_frame',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; common_frame: requires a nonzero SW denominator at fixed flux |
| multitone_gate | over_limit | 0.015475895964655838 | target | ('multitone_gate',) | () | — |
| multitone_rwa | guard_or_precondition | None | target | ('multitone_rwa',) | () | accuracy guard failed (multitone_rwa: 1) |
| floquet | not_candidate | None | target | ('floquet',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | qualified | 0.00016926464932633413 | target | ('dop853',) | () | — |

| Policy | Mode | Wall median s | Process CPU median s | Samples | Unmeasured reason |
| --- | --- | ---: | ---: | ---: | --- |
| t4 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| t4 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| t4 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| adiabatic_map | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| flux_dop853 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| slow_envelope | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dyson | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dyson | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dyson | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_rwa | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_rwa | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_rwa | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet_period | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet_period | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet_period | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| t6 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| t6 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| t6 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_gate | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_gate | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| single_tone_gate | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| shaped_sambe | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| gate_cache | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| period_table | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| period_table | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| period_table | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| common_frame | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; common_frame: requires a nonzero SW denominator at fixed flux |
| common_frame | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; common_frame: requires a nonzero SW denominator at fixed flux |
| common_frame | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; common_frame: requires a nonzero SW denominator at fixed flux |
| multitone_gate | first_evolve | 90.878421226 | 88.95259608399999 | 1 | — |
| multitone_gate | warm_clear_history | None | None | 0 | slow family not measured |
| multitone_gate | warm_retain_history | 83.15634559299997 | 79.135858403 | 1 | — |
| multitone_rwa | first_evolve | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| multitone_rwa | warm_clear_history | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| multitone_rwa | warm_retain_history | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| floquet | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | first_evolve | 0.46026125299999876 | 0.45981245899999834 | 5 | — |
| dop853 | warm_clear_history | 0.4621881130001384 | 0.4617201649999991 | 5 | — |
| dop853 | warm_retain_history | 0.47492607499998485 | 0.4740379589999968 | 5 | — |
