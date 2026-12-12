**Readers:** framework-dev. Read one scenario's measured outcomes and provenance.

# b2-ftf-overlap-sampled

Provenance: {"dirty":false,"exclusive":true,"head":"9265320aa0c5d5f3abd903366216bbd97bb2bc65","started_at_utc":"2026-12-12T07:04:41.804470+00:00","tree":"f096b862e8d2aff05ec6b1d32a5037e905a3be28"}

Measured pinned families: t4, adiabatic_map, flux_dop853, slow_envelope, dyson, single_tone_rwa, floquet_period, t6, single_tone_gate, shaped_sambe, gate_cache, period_table, common_frame, multitone_gate, multitone_rwa, floquet, dop853.

Manifest: `84e6c223ec5068939beb288f67cc26aa864bbbeb5c9720860dba7a554516dda4`. Physical: `87bcb3ae2a108b4f13aedb7df10b17356361bf8c685c74dfd754532991b833c6`. Oracle: `1ad13b07496eb93a9fa76dd827cbc37d02e9f251898a5d71cebb48132800dd7c`.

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
| common_frame | guard_or_precondition | None | target | ('common_frame',) | () | accuracy guard failed (common_frame: 1) |
| multitone_gate | over_limit | 0.003885560056928151 | target | ('multitone_gate',) | () | — |
| multitone_rwa | guard_or_precondition | None | target | ('multitone_rwa',) | () | accuracy guard failed (multitone_rwa: 1) |
| floquet | not_candidate | None | target | ('floquet',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | qualified | 6.162807259091352e-05 | target | ('dop853',) | () | — |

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
| common_frame | first_evolve | None | None | 0 | accuracy guard failed (common_frame: 1) |
| common_frame | warm_clear_history | None | None | 0 | accuracy guard failed (common_frame: 1) |
| common_frame | warm_retain_history | None | None | 0 | accuracy guard failed (common_frame: 1) |
| multitone_gate | first_evolve | 124.97836203999987 | 124.94721860199999 | 1 | — |
| multitone_gate | warm_clear_history | None | None | 0 | slow family not measured |
| multitone_gate | warm_retain_history | 120.78134503499996 | 120.74944721 | 1 | — |
| multitone_rwa | first_evolve | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| multitone_rwa | warm_clear_history | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| multitone_rwa | warm_retain_history | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| floquet | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | first_evolve | 1.0703676210000594 | 1.0697720790000007 | 5 | — |
| dop853 | warm_clear_history | 1.066867321000018 | 1.0667850760000004 | 5 | — |
| dop853 | warm_retain_history | 1.0699672409998584 | 1.0696395969999983 | 5 | — |
