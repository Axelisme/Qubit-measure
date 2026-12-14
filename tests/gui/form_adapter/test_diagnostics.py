"""Form diagnostics preserve validation paths and enclosing model-list identity."""

from typing import Annotated

from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.gui.form import FormEnv, FormErrors
from zcu_tools.gui.form_adapter import Form


class _Item(ConfigBase):
    name: str
    mapping: dict[str, list[int]]


class _Cfg(ConfigBase):
    mapping: dict[str, list[int]]
    items: Annotated[list[_Item], FieldMeta(element_label="name")]


def test_diagnostics_keep_errors_inside_whole_leaves_with_nearest_element_identity() -> (
    None
):
    env = FormEnv()
    form = Form(_Cfg, {"items": [{"name": "first"}, {"name": "second"}]})
    input = form.default_input(env)
    root = ("mapping", "a.b", 3)
    nested = ("items", 1, "mapping", "a.b", 3)
    errors = FormErrors({root: "Root value invalid", nested: "Nested value invalid"})

    rows = {row.path: row for row in form.diagnostics(input, env, errors)}

    assert (rows[root].message, rows[root].name, rows[root].index) == (
        "Root value invalid",
        None,
        None,
    )
    assert (rows[nested].message, rows[nested].name, rows[nested].index) == (
        "Nested value invalid",
        "second",
        1,
    )
