"""The cfg/comment envelope stored in Labber's root comment."""

import json
from datetime import datetime

from pydantic import TypeAdapter

from .container_models import JsonObject

_CFG_JSON = TypeAdapter(JsonObject)
_TEXT = TypeAdapter(str | None)


def encode_labber_comment(
    values: JsonObject,
    comment: str | None = None,
    *,
    snapshot: JsonObject | None = None,
    measured_at: datetime | None = None,
) -> str:
    """Encode the root comment with cfg values and a local formatting timestamp.

    values supplies the cfg object; snapshot optionally carries the producer's
    point and roles. Both are validated as JSON-shaped objects without
    interpreting their keys. comment adds optional user text. None omits either
    optional field. Invalid object shapes, non-finite numbers anywhere in
    values or snapshot, and non-string comments raise ValueError. timestamp
    is the local encoding time (YYYY-MM-DD HH:MM:SS), not the Run start or
    completion time.
    """
    cfg = _CFG_JSON.validate_python(values, strict=True)
    comment = _TEXT.validate_python(comment, strict=True)
    envelope: JsonObject = {"cfg": cfg}
    if snapshot is not None:
        envelope["snapshot"] = _CFG_JSON.validate_python(snapshot, strict=True)
    if comment is not None:
        envelope["comment"] = comment
    moment = datetime.now() if measured_at is None else measured_at.astimezone()
    envelope["timestamp"] = moment.strftime("%Y-%m-%d %H:%M:%S")
    return json.dumps(envelope, indent=2, allow_nan=False)
