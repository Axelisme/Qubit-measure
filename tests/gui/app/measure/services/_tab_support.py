"""Tab service setup for tests that supply their own state."""

from unittest.mock import MagicMock

from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.services.tab import TabService
from zcu_tools.gui.app.measure.state import State

from tests.gui.app.measure._form_fakes import form_resources, form_sources


def make_tab_service(state: State) -> TabService:
    """Build a fresh service with an empty registry for tests without writeback drafts."""
    return TabService(
        state,
        Registry(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=MagicMock(),
    )
