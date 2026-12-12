**Readers:** framework-dev. Read one scenario's measured outcomes and provenance.

# feature_integer_constant_pair

Provenance: {"dirty":false,"exclusive":true,"head":"9265320aa0c5d5f3abd903366216bbd97bb2bc65","started_at_utc":"2026-12-12T07:18:43.720092+00:00","tree":"f096b862e8d2aff05ec6b1d32a5037e905a3be28"}

Measured pinned families: t4, adiabatic_map, flux_dop853, slow_envelope, dyson, single_tone_rwa, floquet_period, t6, single_tone_gate, shaped_sambe, gate_cache, period_table, common_frame, multitone_gate, multitone_rwa, floquet, dop853.

Manifest: `47a716a463a9b34e56845d00f49cd5a3bde86b37ed217d0761916255f024f371`. Physical: `109f95a78212c5462e1171c24baf8bed92cfd1a291f8a6792a76dc6adb34d87b`. Oracle: `314760fe6621cc36a644a18a1302f3efa247c61aef6b9fc1204d6f769b120575`.

Times describe this table only; differences between runs do not establish faster/slower families.

| Policy | Status | Final density error | Attribution | Whitelist | Companions | Refusal or timeout detail |
| --- | --- | ---: | --- | --- | --- | --- |
| t4 | not_candidate | None | target | ('t4',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| adiabatic_map | not_candidate | None | target | ('adiabatic_map',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| flux_dop853 | not_candidate | None | target | ('flux_dop853',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| slow_envelope | not_candidate | None | target | ('slow_envelope',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| dyson | not_candidate | None | target | ('dyson',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_rwa | not_candidate | None | target | ('single_tone_rwa',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| floquet_period | not_candidate | None | target | ('floquet_period',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| t6 | not_candidate | None | target | ('t6',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_gate | not_candidate | None | target | ('single_tone_gate',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| shaped_sambe | not_candidate | None | target | ('shaped_sambe',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| gate_cache | not_candidate | None | target | ('gate_cache',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| period_table | not_candidate | None | target | ('period_table',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| common_frame | guard_or_precondition | None | target | ('common_frame',) | () | accuracy guard failed (common_frame: 2) |
| multitone_gate | not_candidate | None | target | ('multitone_gate',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| multitone_rwa | guard_or_precondition | None | target | ('multitone_rwa',) | () | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; multitone_rwa: requires two tones at fixed flux, |carriers| >= 0.05 GHz and distinct ports for constant tones |
| floquet | timeout | None | target | ('floquet',) | () | evolve 1 exceeded 300 s |
| dop853 | qualified | 4.793809731081512e-06 | target | ('dop853',) | () | — |

| Policy | Mode | Wall median s | Process CPU median s | Samples | Unmeasured reason |
| --- | --- | ---: | ---: | ---: | --- |
| t4 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| t4 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| t4 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| adiabatic_map | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| adiabatic_map | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| adiabatic_map | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| flux_dop853 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| flux_dop853 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| flux_dop853 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| slow_envelope | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| slow_envelope | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| slow_envelope | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| dyson | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| dyson | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| dyson | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_rwa | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_rwa | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_rwa | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| floquet_period | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| floquet_period | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| floquet_period | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| t6 | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| t6 | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| t6 | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_gate | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_gate | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| single_tone_gate | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| shaped_sambe | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| shaped_sambe | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| shaped_sambe | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| gate_cache | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| gate_cache | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| gate_cache | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| period_table | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| period_table | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| period_table | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| common_frame | first_evolve | None | None | 0 | accuracy guard failed (common_frame: 2) |
| common_frame | warm_clear_history | None | None | 0 | accuracy guard failed (common_frame: 2) |
| common_frame | warm_retain_history | None | None | 0 | accuracy guard failed (common_frame: 2) |
| multitone_gate | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| multitone_gate | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| multitone_gate | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; no permitted family supports this input domain |
| multitone_rwa | first_evolve | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; multitone_rwa: requires two tones at fixed flux, |carriers| >= 0.05 GHz and distinct ports for constant tones |
| multitone_rwa | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; multitone_rwa: requires two tones at fixed flux, |carriers| >= 0.05 GHz and distinct ports for constant tones |
| multitone_rwa | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain two: points [0], segments [0, 1]; multitone_rwa: requires two tones at fixed flux, |carriers| >= 0.05 GHz and distinct ports for constant tones |
| floquet | first_evolve | None | None | 0 | evolve 1 exceeded 300 s |
| floquet | warm_clear_history | None | None | 0 | evolve 1 exceeded 300 s |
| floquet | warm_retain_history | None | None | 0 | evolve 1 exceeded 300 s |
| dop853 | first_evolve | 8.45562866399996 | 8.454059311000002 | 5 | — |
| dop853 | warm_clear_history | 8.500989036000192 | 8.499793233000005 | 5 | — |
| dop853 | warm_retain_history | 8.454971294000188 | 8.453593167000008 | 5 | — |
