"""The in-process Measure wire projection observes only published Form input."""

from pydantic import field_validator
from qtpy.QtWidgets import QApplication, QLineEdit
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.gui.app.measure.remote.form_observation import observe_draft
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource, TabFormSources
from zcu_tools.gui.form import FormEnv
from zcu_tools.gui.form_adapter import Form
from zcu_tools.gui.widgets.form import FormEditor, FormHostCommands

from tests.gui.widgets.form._text_input import commit_text


class RepsCfg(ConfigBase):
    reps: int = 12

    @field_validator("reps")
    @classmethod
    def reserve_thirteen(cls, value: int) -> int:
        if value == 13:
            raise ValueError("13 is reserved in the synthetic core")
        return value


def test_cfg_observation_keeps_accepted_input_and_not_editor_local_text(
    qapp: QApplication,
) -> None:
    resource = TabFormResource(
        lambda _ctx: Form(RepsCfg, {}),
        capture=lambda _aliases: TabFormSources(FormEnv()),
        mutation_allowed=lambda: True,
    )
    editor = FormEditor(
        resource.editor_state,
        resource.env,
        commands=FormHostCommands(
            write=resource.write,
            select=resource.select,
            run_command=resource.run_command,
        ),
    )
    try:
        reps = editor.findChild(QLineEdit, "form.input.reps")
        assert isinstance(reps, QLineEdit)
        resource.write({("reps",): 13})
        accepted = observe_draft(resource, ())
        assert accepted["input"] == {"reps": 13}
        assert accepted["errors"] == [
            {
                "path": ["reps"],
                "message": "Value error, 13 is reserved in the synthetic core",
            }
        ]

        commit_text(reps, "-")
        assert editor.local_parse_errors() is not None
        assert observe_draft(resource, ()) == accepted

        commit_text(reps, "12")
        repaired = observe_draft(resource, ())
        assert repaired["input"] == {"reps": 12}
        assert repaired["errors"] == []
    finally:
        editor.detach()
        editor.deleteLater()
        resource.revoke()
        qapp.processEvents()
