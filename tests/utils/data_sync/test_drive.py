import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from threading import Condition, Thread
from traceback import format_exception
from urllib.parse import parse_qs, urlsplit

import pytest
from zcu_tools.utils.data_sync import cli, drive
from zcu_tools.utils.data_sync.drive import (
    CloudItem,
    DriveClient,
    DriveError,
    DriveRelocation,
    DriveWriteResult,
    InvalidPageToken,
    SkippedCloudItem,
)

from ._support import invoke, write_file

_CLIENT_ID = "synthetic-client-id"
_CLIENT_SECRET = "synthetic%client&secret"
_REFRESH_TOKEN = "synthetic/refresh+token"
_STORED_ACCESS = "synthetic-stored-access"
_ACCESS_TOKEN = "synthetic-new-access"
_FOLDER = "application/vnd.google-apps.folder"
_SHORTCUT = "application/vnd.google-apps.shortcut"
_CONFIG = {
    "type": "drive",
    "client_id": _CLIENT_ID,
    "client_secret": _CLIENT_SECRET,
    "token": json.dumps(
        {"access_token": _STORED_ACCESS, "refresh_token": _REFRESH_TOKEN}
    ),
}


@dataclass(frozen=True)
class _Request:
    method: str
    path: str
    authorization: str | None
    body: bytes


@dataclass
class _DriveStub:
    url: str
    requests: list[_Request] = field(default_factory=list)
    responses: Queue[tuple[int, object]] = field(default_factory=Queue)
    list_files: Callable[[str], list[dict[str, object]]] | None = None
    delays: list[float] = field(default_factory=list)
    patch: Callable[[_Request], tuple[int, object]] | None = None
    redirect_to: str | None = None

    def client(self, config_path: Path, root: str = "lab:") -> DriveClient:
        return DriveClient(
            config_path,
            root,
            token_url=self.url + "/token",
            api_url=self.url + "/drive/v3",
            wait=self.delays.append,
        )


class _Server(ThreadingHTTPServer):
    request_queue_size = (
        32  # The stub must accept a full batch of simultaneous PATCHes.
    )


@pytest.fixture
def drive_stub(monkeypatch: pytest.MonkeyPatch) -> Iterator[_DriveStub]:
    # Never send loopback traffic to a proxy inherited from the environment.
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def respond(self) -> None:
            request = _Request(
                self.command,
                self.path,
                self.headers.get("Authorization"),
                self.rfile.read(int(self.headers.get("Content-Length", "0"))),
            )
            stub.requests.append(request)
            url = urlsplit(request.path)
            if request.method == "PATCH" and stub.patch is not None:
                status, payload = stub.patch(request)
            elif url.path == "/drive/v3/files" and stub.list_files is not None:
                status, payload = 200, {"files": stub.list_files(url.query)}
            elif stub.responses.empty():
                status, payload = 500, {"error": "unexpected request"}
            else:
                status, payload = stub.responses.get_nowait()
            body = json.dumps(payload).encode()
            self.send_response_only(status)
            if status == 302 and stub.redirect_to is not None:
                self.send_header("Location", stub.redirect_to)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET = do_PATCH = respond

    with _Server(("127.0.0.1", 0), Handler) as server:
        stub = _DriveStub(f"http://127.0.0.1:{server.server_port}")
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield stub
        finally:
            server.shutdown()
            worker.join()


def _write_config(path: Path, options: dict[str, str]) -> None:
    lines = [f"{key} = {value}" for key, value in options.items()]
    path.write_text("\n".join(["[lab]", *lines, ""]), encoding="utf-8")


@pytest.mark.parametrize(
    "overrides",
    [
        {"type": "alias"},
        {"client_id": ""},
        {"client_secret": ""},
        {"team_drive": "synthetic-team-drive"},
        {"token": json.dumps({"access_token": _STORED_ACCESS})},
    ],
)
def test_unsupported_config_fails_before_any_request(
    tmp_path: Path, drive_stub: _DriveStub, overrides: dict[str, str]
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG | overrides)

    with pytest.raises(DriveError, match=r"docs/data-sync\.md"):
        drive_stub.client(config)

    assert drive_stub.requests == []


@pytest.mark.usefixtures("isolated_user_state")
@pytest.mark.parametrize(
    "encoding", ["RCLONE_DRIVE_ENCODING", "RCLONE_LOCAL_ENCODING", "remote"]
)
def test_bisync_refuses_custom_encoding_before_changes_or_requests(
    encoding: str,
    local_pair: tuple[Path, Path, Path],
    drive_stub: _DriveStub,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    account = checkout.parent / "account" / "rclone.conf"
    if encoding == "remote":
        _write_config(account, _CONFIG | {"encoding": "InvalidUtf8"})
    else:
        _write_config(account, _CONFIG)
        monkeypatch.setenv(encoding, "InvalidUtf8")
    config = account.read_bytes()
    write_file(local, "pending", b"no changes")

    # CLI flags cannot route Drive HTTP to loopback; keep the real credential checks.
    monkeypatch.setattr(cli, "open_drive", drive_stub.client)
    assert invoke(checkout, "bisync", "--all") == 1
    assert "encoding" in capfd.readouterr().err.lower()
    assert drive_stub.requests == []
    assert account.read_bytes() == config
    assert not (cloud / "pending").exists()
    assert not (checkout.parent / "cache").exists()


def _queue_token(stub: _DriveStub) -> None:
    stub.responses.put((200, {"access_token": _ACCESS_TOKEN, "expires_in": 3600}))


def test_drains_user_changes_to_the_terminal_token(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    drive_stub.responses.put((200, {"startPageToken": "19"}))
    folder = {"id": "folder", "parents": ["target-root"], "mimeType": _FOLDER}
    drive_stub.responses.put(
        (
            200,
            {
                "nextPageToken": "part / 2",
                "changes": [{"fileId": "folder", "file": folder | {"name": "old"}}],
            },
        )
    )
    drive_stub.responses.put(
        (
            200,
            {
                "newStartPageToken": "24",
                "changes": [
                    {"fileId": "folder", "file": folder | {"name": "new"}},
                    {"fileId": "lost", "removed": True},
                    {"fileId": "trashed", "file": {"trashed": True}},
                    {"fileId": "no-parent", "file": {"id": "no-parent"}},
                    {"changeType": "drive", "driveId": "unrelated"},
                    {
                        "fileId": "shortcut",
                        "file": {
                            "id": "shortcut",
                            "name": "link",
                            "parents": ["target-root"],
                            "mimeType": _SHORTCUT,
                        },
                    },
                ],
            },
        )
    )
    client = drive_stub.client(config)

    changes = client.list_changes(client.start_page_token())

    assert changes.next_token == "24"
    assert changes.items == {
        "folder": CloudItem("folder", "new", "target-root", True, None, None, None),
        "lost": None,
        "trashed": None,
        "no-parent": None,
        "shortcut": SkippedCloudItem("shortcut", "link", "target-root", _SHORTCUT),
    }
    start, *pages = [urlsplit(request.path) for request in drive_stub.requests[1:]]
    assert start.path == "/drive/v3/changes/startPageToken"
    assert "driveId" not in parse_qs(start.query)
    assert [parse_qs(page.query)["pageToken"] for page in pages] == [
        ["19"],
        ["part / 2"],
    ]
    for page in pages:
        assert page.path == "/drive/v3/changes"
        query = parse_qs(page.query)
        assert "driveId" not in query
        assert {
            key: query[key]
            for key in (
                "includeItemsFromAllDrives",
                "supportsAllDrives",
                "restrictToMyDrive",
                "spaces",
            )
        } == {
            "includeItemsFromAllDrives": ["true"],
            "supportsAllDrives": ["true"],
            "restrictToMyDrive": ["false"],
            "spaces": ["drive"],
        }


@pytest.mark.parametrize(
    ("status", "rejected"), [(400, True), (410, True), (403, False)]
)
def test_only_a_rejected_changes_token_requests_a_rebuild(
    tmp_path: Path, drive_stub: _DriveStub, status: int, *, rejected: bool
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    drive_stub.responses.put((200, {"changes": [], "nextPageToken": "later"}))
    drive_stub.responses.put((status, {"error": {"message": "secret cursor"}}))

    with pytest.raises(DriveError) as error:
        drive_stub.client(config).list_changes("first")

    assert isinstance(error.value, InvalidPageToken) == rejected
    assert ("page token" in str(error.value)) == rejected
    assert "secret cursor" not in str(error.value)


def test_refreshes_in_memory_and_resolves_relative_folder(
    tmp_path: Path, drive_stub: _DriveStub, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG | {"team_drive": "", "root_folder_id": "anchor"})
    original = config.read_bytes()
    _queue_token(drive_stub)
    drive_stub.responses.put(
        (200, {"files": [{"id": "configured-root", "mimeType": _FOLDER}]})
    )
    drive_stub.responses.put((200, {"files": [{"id": "subfolder"}]}))
    client = drive_stub.client(config, "lab:raw's")
    assert client.resolve_folder("run") == "subfolder"

    auth, root_lookup, run_lookup = drive_stub.requests
    assert (auth.method, auth.path, auth.authorization) == ("POST", "/token", None)
    assert parse_qs(auth.body.decode()) == {
        "grant_type": ["refresh_token"],
        "client_id": [_CLIENT_ID],
        "client_secret": [_CLIENT_SECRET],
        "refresh_token": [_REFRESH_TOKEN],
    }
    for request, expected in [
        (root_lookup, ("'anchor' in parents", r"name = 'raw\'s'")),
        (run_lookup, ("'configured-root' in parents", "name = 'run'")),
    ]:
        url = urlsplit(request.path)
        assert (request.method, url.path) == ("GET", "/drive/v3/files")
        assert request.authorization == "Bearer " + _ACCESS_TOKEN
        (query,) = parse_qs(url.query)["q"]
        assert all(part in query for part in (*expected, "trashed = false"))
        assert "mimeType = 'application/vnd.google-apps.folder'" in query

    assert config.read_bytes() == original
    assert capsys.readouterr() == ("", "")


def test_refreshes_a_cached_token_before_expiry(
    tmp_path: Path, drive_stub: _DriveStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    now = 0.0
    # Drive has no way to advance its client's clock; observe refreshes over HTTP.
    monkeypatch.setattr(drive, "monotonic", lambda: now)
    client = drive_stub.client(config)
    _queue_token(drive_stub)
    drive_stub.responses.put((200, {"startPageToken": "first"}))
    assert client.start_page_token() == "first"
    now = 3400.0
    drive_stub.responses.put((200, {"startPageToken": "cached"}))
    assert client.start_page_token() == "cached"
    assert drive_stub.requests[-1].authorization == f"Bearer {_ACCESS_TOKEN}"

    now = 3550.0
    drive_stub.responses.put((200, {"access_token": "fresh", "expires_in": 3600}))
    drive_stub.responses.put((200, {"startPageToken": "refreshed"}))
    assert client.start_page_token() == "refreshed"
    assert [request.method for request in drive_stub.requests] == [
        "POST",
        "GET",
        "GET",
        "POST",
        "GET",
    ]
    assert drive_stub.requests[-1].authorization == "Bearer fresh"


@pytest.mark.parametrize("retry_status", [200, 401])
def test_retries_unauthorized_drive_requests_only_once_with_a_fresh_token(
    tmp_path: Path, drive_stub: _DriveStub, retry_status: int
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    drive_stub.responses.put((401, {"error": "expired before advertised"}))
    drive_stub.responses.put((200, {"access_token": "fresh", "expires_in": 3600}))
    drive_stub.responses.put((retry_status, {"startPageToken": "new-cursor"}))
    client = drive_stub.client(config)

    if retry_status == 200:
        assert client.start_page_token() == "new-cursor"
    else:
        with pytest.raises(DriveError, match="HTTP 401"):
            client.start_page_token()
    auth, first, refresh, retry = drive_stub.requests
    assert auth == refresh
    assert (first.method, first.path, first.body) == (
        retry.method,
        retry.path,
        retry.body,
    )
    assert first.authorization == f"Bearer {_ACCESS_TOKEN}"
    assert retry.authorization == "Bearer fresh"


def test_missing_folder_returns_none_without_descending(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    drive_stub.responses.put((200, {"files": []}))

    assert drive_stub.client(config).resolve_folder("absent/child") is None
    _, lookup = drive_stub.requests
    assert "name = 'absent'" in parse_qs(urlsplit(lookup.path).query)["q"][0]


def test_ambiguous_folder_is_not_resolved_to_the_first_page(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    drive_stub.responses.put((200, {"files": [{"id": "first"}], "nextPageToken": "2"}))
    drive_stub.responses.put((200, {"files": [{"id": "second"}]}))

    with pytest.raises(DriveError, match="duplicate folder names"):
        drive_stub.client(config).resolve_folder("ambiguous")


def test_oauth_failure_excludes_credentials_even_when_the_response_echoes_them(
    tmp_path: Path, drive_stub: _DriveStub, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    original = config.read_bytes()
    credentials = (_CLIENT_ID, _CLIENT_SECRET, _REFRESH_TOKEN, _STORED_ACCESS)
    drive_stub.responses.put((400, {"error_description": " ".join(credentials)}))

    with pytest.raises(DriveError, match="HTTP 400") as failure:
        drive_stub.client(config).resolve_folder(None)

    for secret in credentials:
        assert secret not in "".join(format_exception(failure.value))
    assert config.read_bytes() == original
    assert capsys.readouterr() == ("", "")
    assert [req.path for req in drive_stub.requests] == ["/token"]


def _drive_item(
    file_id: str, name: str, parent: str, mime: str, **metadata: object
) -> dict[str, object]:
    return {
        "id": file_id,
        "name": name,
        "parents": [parent],
        "mimeType": mime,
        **metadata,
    }


def _drive_shortcut(
    file_id: str, name: str, parent: str, target_id: str, target_mime: str = _FOLDER
) -> dict[str, object]:
    return _drive_item(
        file_id,
        name,
        parent,
        _SHORTCUT,
        shortcutDetails={"targetId": target_id, "targetMimeType": target_mime},
    )


def _stub_path_items(stub: _DriveStub, *items: dict[str, object]) -> None:
    def matching_items(query_string: str) -> list[dict[str, object]]:
        params = parse_qs(query_string)
        query = params["q"][0]
        fields = params["fields"][0]
        return [
            {key: value for key, value in item.items() if key in fields}
            for item in items
            if isinstance(parents := item["parents"], list)
            and f"'{parents[0]}' in parents" in query
            and f"name = '{item['name']}'" in query
            and f"mimeType = '{item['mimeType']}'" in query
        ]

    stub.list_files = matching_items


@pytest.mark.parametrize(
    ("path", "folder_id"), [(None, "measurements"), ("run", "run-id")]
)
def test_resolves_configured_root_through_folder_shortcut(
    tmp_path: Path, drive_stub: _DriveStub, path: str | None, folder_id: str
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG | {"root_folder_id": "anchor"})
    _queue_token(drive_stub)
    _stub_path_items(
        drive_stub,
        _drive_shortcut("shortcut-id", "Shared", "anchor", "shared-folder"),
        _drive_shortcut(
            "doc-shortcut-id",
            "Shared",
            "anchor",
            "doc",
            "application/vnd.google-apps.document",
        ),
        _drive_item("measurements", "Measurements", "shared-folder", _FOLDER),
        _drive_item("run-id", "run", "measurements", _FOLDER),
    )

    client = drive_stub.client(config, "lab:Shared/Measurements")

    assert client.resolve_folder(path) == folder_id


def test_does_not_follow_folder_shortcut_in_path_below_cloud_root(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    _stub_path_items(
        drive_stub,
        _drive_item("cloud-root", "Measurements", "root", _FOLDER),
        _drive_item("group-id", "group", "cloud-root", _FOLDER),
        _drive_shortcut("shortcut-id", "run", "group-id", "outside-cloud-root"),
    )

    client = drive_stub.client(config, "lab:Measurements")

    assert client.resolve_folder("group/run") is None


def test_duplicate_folder_and_folder_shortcut_make_cloud_root_ambiguous(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    _stub_path_items(
        drive_stub,
        _drive_item("folder-id", "Shared", "root", _FOLDER),
        _drive_shortcut("shortcut-id", "Shared", "root", "shared-folder"),
    )

    with pytest.raises(DriveError, match="duplicate folder names"):
        drive_stub.client(config, "lab:Shared").resolve_folder(None)


def test_lists_paginated_tree_with_batched_parents_and_skips_native_items(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    left = _drive_item("left", "Left", "top", "application/vnd.google-apps.folder")
    right = _drive_item("right", "Right", "top", "application/vnd.google-apps.folder")
    content = _drive_item(
        "blob",
        "run.dat",
        "left",
        "application/octet-stream",
        size="4096",
        md5Checksum="d41d8cd98f00b204e9800998ecf8427e",
        modifiedTime="2026-12-13T20:00:00.123-04:00",
    )
    doc = _drive_item(
        "doc", "Google doc", "right", "application/vnd.google-apps.document"
    )
    shortcut = _drive_item(
        "link", "Shortcut", "right", "application/vnd.google-apps.shortcut"
    )
    for payload in [
        {"files": [left], "nextPageToken": "page+/2"},
        {"files": [right]},
        {"files": [content, doc, shortcut]},
    ]:
        drive_stub.responses.put((200, payload))

    listing = drive_stub.client(config).list_items("top")

    assert set(listing.items) == {
        CloudItem("left", "Left", "top", True, None, None, None),
        CloudItem("right", "Right", "top", True, None, None, None),
        CloudItem(
            "blob",
            "run.dat",
            "left",
            False,
            4096,
            "d41d8cd98f00b204e9800998ecf8427e",
            1797206400123,
        ),
    }
    assert set(listing.skipped) == {
        SkippedCloudItem(
            "doc", "Google doc", "right", "application/vnd.google-apps.document"
        ),
        SkippedCloudItem(
            "link", "Shortcut", "right", "application/vnd.google-apps.shortcut"
        ),
    }
    _, *requests = drive_stub.requests
    assert len(requests) == 3
    queries = [parse_qs(urlsplit(request.path).query) for request in requests]
    assert all("trashed = false" in query["q"][0] for query in queries)
    assert "'top' in parents" in queries[0]["q"][0]
    assert queries[1]["q"] == queries[0]["q"]
    assert queries[1]["pageToken"] == ["page+/2"]
    (batched,) = queries[2]["q"]
    assert "'left' in parents" in batched and "'right' in parents" in batched
    assert " or " in batched
    assert "pageToken" not in queries[2]


def test_relocates_and_trashes_by_id_with_independent_results(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)

    def patch(request: _Request) -> tuple[int, object]:
        url = urlsplit(request.path)
        item_id = url.path.rsplit("/", 1)[1]
        if item_id == "denied":
            return 403, {"error": {"message": _ACCESS_TOKEN}}
        body = json.loads(request.body)
        if "trashed" in body:
            return 200, {"id": item_id}
        return 200, _drive_item(
            item_id,
            body.get("name", "Original name"),
            parse_qs(url.query).get("addParents", ["old"])[0],
            _FOLDER,
            modifiedTime="2026-12-14T13:00:00.125Z",
        )

    drive_stub.patch = patch
    client = drive_stub.client(config)
    changes = [
        DriveRelocation("renamed", name="New name"),
        DriveRelocation("denied", name="Rejected name"),
        DriveRelocation(
            "moved", name="Moved and renamed", old_parent_id="old", new_parent_id="new"
        ),
        DriveRelocation("move-only", old_parent_id="old", new_parent_id="new"),
    ]

    results = client.relocate_many(changes)
    client.trash("discarded/child")

    assert results[1].item_id == "denied" and results[1].error is not None
    assert "HTTP 403" in results[1].error and _ACCESS_TOKEN not in results[1].error
    timestamp = 1_797_253_200_125
    assert tuple(result.item for result in results) == (
        CloudItem("renamed", "New name", "old", True, None, None, timestamp),
        None,
        CloudItem("moved", "Moved and renamed", "new", True, None, None, timestamp),
        CloudItem("move-only", "Original name", "new", True, None, None, timestamp),
    )
    auth, *patches = drive_stub.requests
    assert auth.path == "/token"
    assert len(patches) == 5
    assert all(
        req.method == "PATCH" and req.authorization == "Bearer " + _ACCESS_TOKEN
        for req in patches
    )
    by_path = {urlsplit(req.path).path: req for req in patches}
    base = "/drive/v3/files/"
    assert json.loads(by_path[base + "renamed"].body) == {"name": "New name"}
    assert json.loads(by_path[base + "denied"].body) == {"name": "Rejected name"}
    assert json.loads(by_path[base + "moved"].body) == {"name": "Moved and renamed"}
    assert json.loads(by_path[base + "move-only"].body) == {}
    for item_id in ("moved", "move-only"):
        query = parse_qs(urlsplit(by_path[base + item_id].path).query)
        assert query["addParents"] == ["new"] and query["removeParents"] == ["old"]
    assert json.loads(by_path[base + "discarded%2Fchild"].body) == {"trashed": True}


def test_relocations_run_with_a_bounded_parallel_batch(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    condition = Condition()
    active = peak = 0
    first_wave_closed = False

    def patch(request: _Request) -> tuple[int, object]:
        nonlocal active, peak, first_wave_closed
        with condition:
            active += 1
            peak = max(peak, active)
            if peak >= 16:
                first_wave_closed = True
                condition.notify_all()
            # The first 16 submitted writes signal arrival before receiving a
            # response. The watchdog releases all handlers if that cannot happen.
            entered_in_parallel = first_wave_closed or condition.wait_for(
                lambda: first_wave_closed, timeout=15
            )
            if not entered_in_parallel:
                first_wave_closed = True
                condition.notify_all()
            active -= 1
        item_id = urlsplit(request.path).path.rsplit("/", 1)[1]
        return 200, _drive_item(item_id, "New name", "parent", _FOLDER)

    drive_stub.patch = patch
    changes = [DriveRelocation(f"file-{index}", name="New name") for index in range(24)]
    results = drive_stub.client(config).relocate_many(changes)

    assert peak == 16
    assert results == tuple(
        DriveWriteResult(
            change.item_id,
            None,
            CloudItem(change.item_id, "New name", "parent", True, None, None, None),
        )
        for change in changes
    )
    assert [req.path for req in drive_stub.requests if req.method == "POST"] == [
        "/token"
    ]


def _error_payload(reason: str) -> dict[str, object]:
    return {"error": {"errors": [{"reason": reason}], "message": _ACCESS_TOKEN}}


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (403, "rateLimitExceeded"),
        (403, "userRateLimitExceeded"),
        (429, "ignored"),
        (500, "ignored"),
        (503, "ignored"),
    ],
)
def test_retries_transient_http_errors_on_the_same_request(
    tmp_path: Path, drive_stub: _DriveStub, status: int, reason: str
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    for _ in range(2):
        drive_stub.responses.put((status, _error_payload(reason)))
    drive_stub.responses.put((200, {"id": "live-folder"}))

    assert drive_stub.client(config).resolve_folder(None) == "live-folder"

    _, first, second, third = drive_stub.requests
    assert first == second == third
    a, b = drive_stub.delays
    assert a > 0 and b == 2 * a


def test_stops_after_five_retries_with_status_but_without_credentials(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    for _ in range(6):
        drive_stub.responses.put((503, _error_payload("backendError")))

    with pytest.raises(DriveError, match="HTTP 503") as failure:
        drive_stub.client(config).trash("file")

    assert len([req for req in drive_stub.requests if req.method == "PATCH"]) == 6
    assert len(drive_stub.delays) == 5
    assert _ACCESS_TOKEN not in str(failure.value)


@pytest.mark.parametrize("status", [400, 403, 404])
def test_permanent_http_failures_propagate_instead_of_becoming_missing(
    tmp_path: Path, drive_stub: _DriveStub, status: int
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    drive_stub.responses.put((status, _error_payload("forbidden")))

    with pytest.raises(DriveError, match=f"HTTP {status}"):
        drive_stub.client(config).resolve_folder("run")

    assert len(drive_stub.requests) == 2
    assert drive_stub.delays == []


def test_drive_redirect_is_reported_instead_of_followed(
    tmp_path: Path, drive_stub: _DriveStub
) -> None:
    config = tmp_path / "rclone.conf"
    _write_config(config, _CONFIG)
    _queue_token(drive_stub)
    drive_stub.redirect_to = drive_stub.url + "/unexpected"
    drive_stub.responses.put((302, {}))

    with pytest.raises(DriveError, match="HTTP 302"):
        drive_stub.client(config).resolve_folder(None)

    assert len(drive_stub.requests) == 2
    assert drive_stub.delays == []
