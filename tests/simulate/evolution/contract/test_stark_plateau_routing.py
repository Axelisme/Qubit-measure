"""Public routing contract for a short scan of the Stark plateau scene."""

from contextlib import closing
from pathlib import Path

from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Engine,
    read_frozen_index,
    read_physical_input,
    read_scene_records,
)


def test_two_point_stark_plateau_does_not_build_unused_floquet_frame() -> None:
    data = Path(__file__).resolve().parents[4] / "tools/data/family_pareto"
    entries = read_frozen_index(data / "frozen-real.index.json")
    (entry,) = (
        row for row in entries if row.name == "feature_floquet_integer_stark_plateau"
    )
    (record,) = read_scene_records(data / "scenes/v1-physical-v3", (entry,))
    case = read_physical_input(record.physical)
    batch = case.batch.select_points([0, 16])

    with closing(case.source), closing(Engine(1, backend="cpu")) as engine:
        result = routing.evolve(engine, case.source, (batch,), telemetry=True)

    assert result.paths.segments_by_kernel == {"dop853": 2}
    floquet = result.paths.routing.get("floquet")
    assert (0 if floquet is None else floquet.prepare_builds) == 0
