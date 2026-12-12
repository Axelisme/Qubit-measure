**Readers:** framework-dev. Read one scenario's measured outcomes and provenance.

# feature_single_plateau_biased

Provenance: {"dirty":false,"exclusive":true,"head":"9265320aa0c5d5f3abd903366216bbd97bb2bc65","started_at_utc":"2026-12-12T06:49:00.932413+00:00","tree":"f096b862e8d2aff05ec6b1d32a5037e905a3be28"}

Measured pinned families: t4, adiabatic_map, flux_dop853, slow_envelope, dyson, single_tone_rwa, floquet_period, t6, single_tone_gate, shaped_sambe, gate_cache, period_table, common_frame, multitone_gate, multitone_rwa, floquet, dop853.

Manifest: `33448e8d4fe8425e54362de4d8811d86bcaff35a86939c6f2e59c52db1709301`. Physical: `536ba5e51da86d5a2b71fc7d100e1d1a5584362fc98a7476b892e912f70c0c53`. Oracle: `b0d0d8f547e7b5b23239d267516233e422b044dbb2230bbe821d52120f33e60f`.

Times describe this table only; differences between runs do not establish faster/slower families.

| Policy | Status | Final density error | Attribution | Whitelist | Companions | Refusal or timeout detail |
| --- | --- | ---: | --- | --- | --- | --- |
| t4 | not_candidate | None | target | ('t4',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| adiabatic_map | not_candidate | None | target | ('adiabatic_map',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| flux_dop853 | not_candidate | None | target | ('flux_dop853',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| slow_envelope | not_candidate | None | target | ('slow_envelope',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| dyson | guard_or_precondition | None | target | ('dyson',) | () | accuracy guard failed (dyson: 4) |
| single_tone_rwa | qualified | 3.644396334523403e-05 | target | ('single_tone_rwa',) | () | — |
| floquet_period | qualified | 1.9024786077626032e-06 | target | ('floquet_period',) | () | — |
| t6 | qualified | 7.070869040692141e-05 | target | ('t6',) | () | — |
| single_tone_gate | not_candidate | None | target | ('single_tone_gate',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| shaped_sambe | not_candidate | None | target | ('shaped_sambe',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| gate_cache | not_candidate | None | target | ('gate_cache',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| period_table | not_candidate | None | target | ('period_table',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| common_frame | not_candidate | None | target | ('common_frame',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_gate | not_candidate | None | target | ('multitone_gate',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_rwa | not_candidate | None | target | ('multitone_rwa',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| floquet | not_candidate | None | target | ('floquet',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| dop853 | not_candidate | None | target | ('dop853',) | () | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |

| Policy | Mode | Wall median s | Process CPU median s | Samples | Unmeasured reason |
| --- | --- | ---: | ---: | ---: | --- |
| t4 | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| t4 | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| t4 | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| adiabatic_map | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| adiabatic_map | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| adiabatic_map | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| flux_dop853 | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| flux_dop853 | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| flux_dop853 | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| slow_envelope | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| slow_envelope | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| slow_envelope | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| dyson | first_evolve | None | None | 0 | accuracy guard failed (dyson: 4) |
| dyson | warm_clear_history | None | None | 0 | accuracy guard failed (dyson: 4) |
| dyson | warm_retain_history | None | None | 0 | accuracy guard failed (dyson: 4) |
| single_tone_rwa | first_evolve | 0.014721200999929351 | 0.014590617999999722 | 5 | — |
| single_tone_rwa | warm_clear_history | 0.015331051000089246 | 0.014797688999998115 | 5 | — |
| single_tone_rwa | warm_retain_history | 0.015515879999952631 | 0.0151344189999989 | 5 | — |
| floquet_period | first_evolve | 0.16766319900000326 | 0.16504910100000103 | 5 | — |
| floquet_period | warm_clear_history | 0.17849418899993452 | 0.17393270500000568 | 5 | — |
| floquet_period | warm_retain_history | 0.17725092000000586 | 0.17307783900000118 | 5 | — |
| t6 | first_evolve | 1.199816204000058 | 1.182476641000001 | 5 | — |
| t6 | warm_clear_history | 1.2094297669999605 | 1.193764797 | 5 | — |
| t6 | warm_retain_history | 1.188735781000105 | 1.1755686119999993 | 5 | — |
| single_tone_gate | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| single_tone_gate | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| single_tone_gate | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| shaped_sambe | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| shaped_sambe | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| shaped_sambe | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| gate_cache | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| gate_cache | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| gate_cache | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| period_table | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| period_table | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| period_table | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| common_frame | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| common_frame | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| common_frame | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_gate | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_gate | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_gate | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_rwa | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_rwa | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| multitone_rwa | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| floquet | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| floquet | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| floquet | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| dop853 | first_evolve | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| dop853 | warm_clear_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
| dop853 | warm_retain_history | None | None | 0 | no valid kernel for segment 1; domain plateau: points [0, 1], segments [1, 3]; no permitted family supports this input domain |
