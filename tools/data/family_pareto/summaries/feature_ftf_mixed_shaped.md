**Readers:** framework-dev. Read one scenario's measured outcomes and provenance.

# feature_ftf_mixed_shaped

Provenance: {"dirty":false,"exclusive":true,"head":"9265320aa0c5d5f3abd903366216bbd97bb2bc65","started_at_utc":"2026-12-12T07:27:48.806063+00:00","tree":"f096b862e8d2aff05ec6b1d32a5037e905a3be28"}

Measured pinned families: t4, adiabatic_map, flux_dop853, slow_envelope, dyson, single_tone_rwa, floquet_period, t6, single_tone_gate, shaped_sambe, gate_cache, period_table, common_frame, multitone_gate, multitone_rwa, floquet, dop853.

Manifest: `96dd951706fbf24a26a35ba7d50c9186fc18c03170a46ff61dafd4a909b9c22d`. Physical: `053c2568896bc5e132b0437bb5897b25af077f3a64571f10fed27de08c551523`. Oracle: `41062752cc7cfe536a81d5ab72648d56dd4ee0fd2808daf0a668841c6e206e24`.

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
| multitone_gate | qualified | 2.2752363808855988e-05 | target | ('multitone_gate',) | () | — |
| multitone_rwa | guard_or_precondition | None | target | ('multitone_rwa',) | () | accuracy guard failed (multitone_rwa: 1) |
| floquet | not_candidate | None | target | ('floquet',) | () | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | qualified | 8.630318849447982e-05 | target | ('dop853',) | () | — |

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
| multitone_gate | first_evolve | 49.64032421100001 | 49.63498391300001 | 5 | — |
| multitone_gate | warm_clear_history | 49.567629035999744 | 49.56286216900003 | 5 | — |
| multitone_gate | warm_retain_history | 49.5266957040003 | 49.519041044999994 | 5 | — |
| multitone_rwa | first_evolve | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| multitone_rwa | warm_clear_history | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| multitone_rwa | warm_retain_history | None | None | 0 | accuracy guard failed (multitone_rwa: 1) |
| floquet | first_evolve | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_clear_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| floquet | warm_retain_history | None | None | 0 | no valid kernel for segment 0; domain multiple: points [0], segments [0]; no permitted family supports this input domain |
| dop853 | first_evolve | 0.4963532510000732 | 0.49614867399999696 | 5 | — |
| dop853 | warm_clear_history | 0.4886189710000508 | 0.48836758599999897 | 5 | — |
| dop853 | warm_retain_history | 0.48866611999983434 | 0.48852900600000027 | 5 | — |
