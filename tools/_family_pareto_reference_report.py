"""Reference-check JSON serialization internal to family_pareto."""

from dataclasses import asdict

from tools.family_pareto_inputs import canonical_json
from tools.family_pareto_reference import PreparedReference
from tools.git_provenance import TestedState


def render(
    prepared: list[PreparedReference],
    identities: tuple[dict[str, str], ...],
    state: TestedState,
) -> str:
    """Render the cache check after all selected references have loaded."""
    return (
        canonical_json(
            {
                "records": identities,
                "tested_state": asdict(state),
                "inputs": [
                    {
                        **identity,
                        "key": entry.key,
                        "convergence_error": entry.reference.convergence_error,
                        "wall_seconds": entry.wall_seconds,
                        "cpu_seconds": entry.cpu_seconds,
                    }
                    for entry, identity in zip(prepared, identities, strict=True)
                ],
                "reference_total_wall_seconds": sum(
                    entry.wall_seconds for entry in prepared
                ),
                "reference_total_cpu_seconds": sum(
                    entry.cpu_seconds for entry in prepared
                ),
            }
        )
        + "\n"
    )
