"""Read and edit Google Drive metadata for a configured data sync root."""

import configparser
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from itertools import batched
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from typing import Protocol
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .settings import validate_prefix, validate_remote_root

_GUIDE = "See the data sync guide (docs/data-sync.md)."
_NATIVE_MIME = "application/vnd.google-apps."
_FOLDER_MIME = _NATIVE_MIME + "folder"
_SHORTCUT_MIME = _NATIVE_MIME + "shortcut"
_ITEM_FIELDS = "id,name,parents,mimeType,size,md5Checksum,modifiedTime"
# Limit the length of the URL for files.list even when a directory has many children.
_PARENT_BATCH = 40
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_RETRIES = 5
_TOKEN_REFRESH_MARGIN = 60
_RATE_LIMIT_REASONS = ("rateLimitExceeded", "userRateLimitExceeded")


@dataclass(frozen=True)
class CloudItem:
    """A live Google Drive file or folder, with its original name and stable ID."""

    id: str  # Drive item ID; unchanged by relocation.
    name: str  # Original Drive name, which need not be a valid local path segment.
    parent_id: str  # Drive ID of the single containing folder.
    is_dir: bool  # True for a Drive folder, False for a file.
    size: int | None  # Size in bytes if supplied by Drive, otherwise None.
    md5: str | None  # Content MD5 hex digest if supplied by Drive, otherwise None.
    mtime_ms: int | None  # Milliseconds since the Unix epoch, or None if not supplied.


@dataclass(frozen=True)
class SkippedCloudItem:
    """A native Google document or shortcut excluded from content sync."""

    id: str  # Drive item ID.
    name: str  # Original Drive name.
    parent_id: str  # Drive ID of the single containing folder.
    mime_type: str  # Original Drive MIME type indicating why the item was skipped.


@dataclass(frozen=True)
class CloudListing:
    """Descendants of a selected folder, excluding the folder itself."""

    items: tuple[CloudItem, ...]  # Live files and folders, in no prescribed order.
    skipped: tuple[SkippedCloudItem, ...]  # Live native Google documents and shortcuts.


@dataclass(frozen=True)
class DriveChanges:
    """Latest state of each changed item in a drained, account-wide feed."""

    items: Mapping[
        str, CloudItem | SkippedCloudItem | None
    ]  # By ID; None means no live parented item.
    next_token: str  # Resume from this opaque token only after applying all items.


@dataclass(frozen=True)
class DriveRelocation:
    """Set a name, move to a different folder, or do both in one request.

    For a move, supply both parent IDs so the PATCH can remove the old parent
    and add the new one. Omit both for rename-only operations.
    """

    item_id: str  # ID of the file or folder to change.
    name: str | None = None  # New Drive name; None leaves the name unchanged.
    old_parent_id: str | None = None  # Current parent ID when moving.
    new_parent_id: str | None = None  # Destination folder ID when moving.


@dataclass(frozen=True)
class DriveWriteResult:
    """Outcome of one relocation; failures do not cancel the rest of the batch."""

    item_id: str  # Drive ID of the requested item.
    error: str | None  # Sanitized error message, or None when the request succeeded.
    item: CloudItem | None = None  # Updated Drive metadata on success; None on failure.


class DriveAccess(Protocol):
    """Metadata boundary for one configured Drive root; see DriveClient for operations."""

    def resolve_folder(self, prefix: str | None) -> str | None: ...
    def start_page_token(self) -> str: ...
    def list_changes(self, page_token: str) -> DriveChanges: ...
    def list_items(self, folder_id: str) -> CloudListing: ...
    def list_children(self, folder_ids: set[str]) -> CloudListing: ...
    def create_folder(self, parent_id: str, name: str) -> CloudItem: ...
    def relocate_many(
        self, changes: Iterable[DriveRelocation]
    ) -> tuple[DriveWriteResult, ...]: ...
    def trash(self, item_id: str) -> None: ...


class DriveError(RuntimeError):
    """Drive configuration, transport or metadata failure; does not expose credentials."""


class InvalidPageToken(DriveError):
    """Drive rejected a Changes page token; rebuild the index from a fresh token."""


class _DriveHTTPError(DriveError):
    def __init__(self, status: int) -> None:
        super().__init__(f"Drive request failed (HTTP {status}).")
        self.status = status


def _read_remote(config_path: Path, remote_name: str) -> configparser.SectionProxy:
    """Read an eligible user Drive remote without surfacing config contents."""
    config = configparser.ConfigParser(interpolation=None, default_section="")
    try:
        with config_path.open(encoding="utf-8") as stream:
            config.read_file(stream)
        section = config[remote_name]
    except (OSError, ValueError, configparser.Error, KeyError):
        raise DriveError(
            f"Cannot read the configured rclone remote. {_GUIDE}"
        ) from None

    if section.get("type") != "drive":
        raise DriveError(f"The rclone remote must be of type drive. {_GUIDE}")
    if section.get("team_drive"):
        raise DriveError(f"Shared Drive remotes are not supported. {_GUIDE}")
    if "encoding" in section:
        raise DriveError(
            f"Remove the Drive remote's encoding option before bisync. {_GUIDE}"
        )
    if not (section.get("client_id") and section.get("client_secret")):
        raise DriveError(f"The Drive remote needs its own OAuth client. {_GUIDE}")
    return section


def _refresh_grant(section: configparser.SectionProxy) -> bytes:
    """Make the form body for the refresh grant or raise a sanitized DriveError."""
    try:
        token: object = json.loads(section["token"])
    except (ValueError, KeyError):
        raise DriveError(f"Cannot read the Drive OAuth token. {_GUIDE}") from None
    if not isinstance(token, dict) or not (
        isinstance(refresh := token.get("refresh_token"), str) and refresh.strip()
    ):
        raise DriveError(f"The Drive remote needs an OAuth refresh token. {_GUIDE}")
    return urlencode(
        {
            "grant_type": "refresh_token",
            "client_id": section["client_id"],
            "client_secret": section["client_secret"],
            "refresh_token": refresh,
        }
    ).encode()


class _NoRedirect(HTTPRedirectHandler):
    """Keep credentialed requests on their configured endpoint."""

    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        return None


def _rate_limited(error: HTTPError) -> bool:
    """Check a 403 body for the documented Drive rate limit reasons."""
    try:
        body: object = json.load(error)
    except (OSError, HTTPException, ValueError):
        return False  # Keep the original HTTP status if there is no usable reason.
    details = body.get("error") if isinstance(body, dict) else None
    errors = details.get("errors") if isinstance(details, dict) else None
    return isinstance(errors, list) and any(
        isinstance(entry, dict) and entry.get("reason") in _RATE_LIMIT_REASONS
        for entry in errors
    )


def _retryable(error: HTTPError) -> bool:
    return (
        error.code == 429
        or 500 <= error.code <= 599
        or (error.code == 403 and _rate_limited(error))
    )


def _request_json(request: Request, wait: Callable[[float], None]) -> dict[str, object]:
    """Read a JSON response, retry transient HTTP statuses and hide sensitive data."""
    http = build_opener(_NoRedirect())
    retries = 0
    while True:
        try:
            with http.open(request, timeout=30) as response:
                value: object = json.load(response)
        except HTTPError as error:
            with error:
                if retries >= _MAX_RETRIES or not _retryable(error):
                    raise _DriveHTTPError(error.code) from None
            wait(0.5 * 2**retries)
            retries += 1
        except (OSError, HTTPException):
            raise DriveError(
                "Could not reach Google Drive or its OAuth endpoint."
            ) from None
        except ValueError:
            raise DriveError("Drive returned invalid JSON.") from None
        else:
            if not isinstance(value, dict):
                raise DriveError("Drive returned a non-object JSON response.")
            return value


def _text(row: dict[str, object], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise DriveError(f"Drive response is missing a valid {field}.")
    return value


def _root_folder_target(row: dict[str, object]) -> str | None:
    """Read the folder ID from a folder or a shortcut to a folder."""
    if _text(row, "mimeType") == _FOLDER_MIME:
        return _text(row, "id")
    details = row.get("shortcutDetails")
    if not isinstance(details, dict):
        raise DriveError("Drive response is missing valid shortcutDetails.")
    if _text(details, "targetMimeType") != _FOLDER_MIME:
        return None
    return _text(details, "targetId")


def _literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _modified_ms(row: dict[str, object]) -> int | None:
    if "modifiedTime" not in row:
        return None
    try:
        instant = datetime.fromisoformat(_text(row, "modifiedTime"))
    except ValueError:
        raise DriveError("Drive returned an invalid modification time.") from None
    if instant.tzinfo is None:
        raise DriveError("Drive modification time must include a timezone.")
    return (instant - _EPOCH) // timedelta(milliseconds=1)


def _size_bytes(row: dict[str, object]) -> int | None:
    if "size" not in row:
        return None
    try:
        return int(_text(row, "size"))
    except ValueError:
        raise DriveError("Drive returned an invalid file size.") from None


def _decode_item(row: dict[str, object]) -> CloudItem | SkippedCloudItem:
    """Translate the fields of a files.list item, or raise DriveError."""
    item_id = _text(row, "id")
    name = _text(row, "name")
    mime = _text(row, "mimeType")
    parents = row.get("parents")
    if (
        not isinstance(parents, list)
        or len(parents) != 1
        or not (isinstance(parent_id := parents[0], str) and parent_id)
    ):
        raise DriveError("Drive item must have a single parent folder ID.")
    if mime.startswith(_NATIVE_MIME) and mime != _FOLDER_MIME:
        return SkippedCloudItem(item_id, name, parent_id, mime)
    return CloudItem(
        id=item_id,
        name=name,
        parent_id=parent_id,
        is_dir=mime == _FOLDER_MIME,
        size=_size_bytes(row),
        md5=_text(row, "md5Checksum") if "md5Checksum" in row else None,
        mtime_ms=_modified_ms(row),
    )


def _decode_change(row: dict[str, object]) -> CloudItem | SkippedCloudItem | None:
    """Read live file metadata; removed, trashed and parentless items have no entry."""
    if row.get("removed") is True:
        return None
    file = row.get("file")
    if not isinstance(file, dict):
        raise DriveError("Drive change is missing file metadata.")
    if file.get("trashed") is True or file.get("parents") in (None, []):
        return None
    item = _decode_item(file)
    if item.id != row.get("fileId"):
        raise DriveError("Drive change has inconsistent file IDs.")
    return item


class DriveClient:
    """Access a configured Google Drive root without modifying rclone.conf."""

    def __init__(
        self,
        config_path: Path,
        remote_root: str,
        *,
        token_url: str = "https://oauth2.googleapis.com/token",
        api_url: str = "https://www.googleapis.com/drive/v3",
        wait: Callable[[float], None] = sleep,
    ) -> None:
        """Read the named remote in config_path, e.g. for "lab:measurements".

        Raise DriveError before any HTTP request for unusable config, OAuth
        credentials, or rclone encoding overrides. token_url and api_url override
        the Google endpoints.
        wait receives the delay in seconds before a retry (defaults to sleeping).
        """
        for variable in ("RCLONE_DRIVE_ENCODING", "RCLONE_LOCAL_ENCODING"):
            if variable in os.environ:
                raise DriveError(f"Unset {variable} before bisync. {_GUIDE}")
        try:
            name, _, self._root_path = validate_remote_root(remote_root).partition(":")
        except ValueError:
            raise DriveError(f"Expected a named rclone remote. {_GUIDE}") from None
        section = _read_remote(config_path, name)
        self._grant = _refresh_grant(section)
        self._base_id = section.get("root_folder_id") or "root"
        self._token_url = token_url
        self._api_url = api_url.rstrip("/")
        self._wait = wait
        self._token_lock = Lock()
        self._token = ""
        self._refresh_at = 0.0

    def _access_token(self, *, rejected: str | None = None) -> str:
        """Share a fresh in-memory token that is not the one rejected by Drive."""
        with self._token_lock:
            now = monotonic()
            if self._token and self._token != rejected and now < self._refresh_at:
                return self._token
            request = Request(
                self._token_url,
                data=self._grant,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            body = _request_json(request, self._wait)
            token = _text(body, "access_token")
            lifetime = body.get("expires_in")
            if type(lifetime) is not int or lifetime <= 0:
                raise DriveError("Drive OAuth response is missing a valid expires_in.")
            self._token = token
            self._refresh_at = now + lifetime - min(_TOKEN_REFRESH_MARGIN, lifetime / 2)
            return token

    def _api_request(
        self,
        path: str,
        params: dict[str, str],
        *,
        body: dict[str, object] | None = None,
        method: str = "GET",
    ) -> dict[str, object]:
        """Read Drive JSON or write a resource with a JSON request body."""
        url = f"{self._api_url}/{path}?{urlencode(params)}"
        if body is None:
            request = Request(url)
        else:
            request = Request(
                url,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method=method,
            )
        token = self._access_token()
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            return _request_json(request, self._wait)
        except _DriveHTTPError as error:
            if error.status != 401:
                raise
        fresh = self._access_token(rejected=token)
        request.add_unredirected_header("Authorization", f"Bearer {fresh}")
        return _request_json(request, self._wait)

    def _file_pages(self, query: str, fields: str) -> Iterator[list[dict[str, object]]]:
        """Yield pages from files.list using a fixed filter and response field mask."""
        params = {
            "q": query,
            "fields": f"nextPageToken,files({fields})",
            "pageSize": "1000",
            "spaces": "drive",
        }
        while True:
            page = self._api_request("files", params)
            rows = page.get("files", [])
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) for row in rows
            ):
                raise DriveError("Drive returned an invalid file list.")
            yield rows
            if "nextPageToken" not in page:
                return
            params["pageToken"] = _text(page, "nextPageToken")

    def resolve_folder(self, prefix: str | None) -> str | None:
        """Resolve a validated relative directory, or the configured root for None.

        Follow folder shortcuts in the configured root, but match only real
        folders in prefix, which is relative to that root. Return the folder ID
        or None if a segment has no match. Raise ValueError for invalid prefix
        syntax and DriveError for ambiguity, unusable metadata or failed requests.
        """
        if prefix is not None:
            validate_prefix(prefix)
        root_parts = self._root_path.split("/") if self._root_path else []
        prefix_parts = prefix.split("/") if prefix else []
        folder_id = self._base_id
        if not root_parts and not prefix_parts:
            root = self._api_request(
                f"files/{quote(folder_id, safe='')}", {"fields": "id"}
            )
            return _text(root, "id")
        for index, name in enumerate(root_parts + prefix_parts):
            match = self._find_folder(
                folder_id, name, follow_shortcuts=index < len(root_parts)
            )
            if match is None:
                return None
            folder_id = match
        return folder_id

    def _find_folder(
        self, parent_id: str, name: str, *, follow_shortcuts: bool
    ) -> str | None:
        """Resolve a single name across all pages, rejecting duplicate matches."""
        mime_filter = f"mimeType = '{_FOLDER_MIME}'"
        fields = "id"
        if follow_shortcuts:
            mime_filter = f"({mime_filter} or mimeType = '{_SHORTCUT_MIME}')"
            fields = "id,mimeType,shortcutDetails(targetId,targetMimeType)"
        query = (
            f"{_literal(parent_id)} in parents and name = {_literal(name)} "
            f"and {mime_filter} and trashed = false"
        )
        matches: list[str] = []
        for page in self._file_pages(query, fields):
            for row in page:
                target = (
                    _root_folder_target(row) if follow_shortcuts else _text(row, "id")
                )
                if target is not None:
                    matches.append(target)
        if len(matches) > 1:
            raise DriveError("Drive folder path is ambiguous: duplicate folder names.")
        return matches[0] if matches else None

    def start_page_token(self) -> str:
        """Return the current account-wide Changes cursor, or raise DriveError."""
        row = self._api_request(
            "changes/startPageToken",
            {"supportsAllDrives": "true", "fields": "startPageToken"},
        )
        return _text(row, "startPageToken")

    def list_changes(self, page_token: str) -> DriveChanges:
        """Drain all account-wide pages since the given opaque token.

        Keep the last state for repeated file IDs. Include files with any
        parent, even outside My Drive; the caller determines root membership.
        Raise InvalidPageToken for a rejected cursor and DriveError for other
        request or metadata failures. Never return a partial batch.
        """
        params = {
            "pageToken": page_token,
            "pageSize": "1000",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
            "includeRemoved": "true",
            "restrictToMyDrive": "false",
            "spaces": "drive",
            "fields": f"nextPageToken,newStartPageToken,changes(changeType,fileId,removed,file({_ITEM_FIELDS},trashed))",
        }
        items: dict[str, CloudItem | SkippedCloudItem | None] = {}
        while True:
            try:
                page = self._api_request("changes", params)
            except _DriveHTTPError as error:
                # The opaque cursor is the only request parameter that varies.
                if error.status in (400, 410):
                    raise InvalidPageToken(
                        "Drive rejected the Changes page token."
                    ) from None
                raise
            rows = page.get("changes", [])
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) for row in rows
            ):
                raise DriveError("Drive returned an invalid change list.")
            for row in rows:
                if row.get("changeType") != "drive":
                    items[_text(row, "fileId")] = _decode_change(row)
            if "nextPageToken" not in page:
                return DriveChanges(items, _text(page, "newStartPageToken"))
            params["pageToken"] = _text(page, "nextPageToken")

    def list_items(self, folder_id: str) -> CloudListing:
        """Read every live descendant of an existing folder given its Drive ID.

        Return original names and a separate list of skipped Google documents
        and shortcuts. Raise DriveError on a failed request or unusable metadata.
        """
        items: list[CloudItem] = []
        skipped: list[SkippedCloudItem] = []
        frontier = {folder_id}
        while frontier:
            children = self.list_children(frontier)
            items.extend(children.items)
            skipped.extend(children.skipped)
            frontier = {item.id for item in children.items if item.is_dir}
        return CloudListing(tuple(items), tuple(skipped))

    def list_children(self, folder_ids: set[str]) -> CloudListing:
        """List only the live direct children of the given folder IDs, in batches.

        An empty set requires no requests. Return files and folders separately
        from skipped items. Raise DriveError for request or metadata failures.
        """
        items: list[CloudItem] = []
        skipped: list[SkippedCloudItem] = []
        for parents in batched(sorted(folder_ids), _PARENT_BATCH):
            terms = " or ".join(f"{_literal(parent)} in parents" for parent in parents)
            for page in self._file_pages(
                f"({terms}) and trashed = false", _ITEM_FIELDS
            ):
                for row in page:
                    item = _decode_item(row)
                    if isinstance(item, SkippedCloudItem):
                        skipped.append(item)
                    else:
                        items.append(item)
        return CloudListing(tuple(items), tuple(skipped))

    def create_folder(self, parent_id: str, name: str) -> CloudItem:
        """Create a missing folder with this literal name under parent_id.

        The caller checks destination occupancy first. Return the new folder's
        metadata. Raise DriveError on a failed request or malformed response.
        """
        ids = self._api_request(
            "files/generateIds", {"count": "1", "space": "drive"}
        ).get("ids")
        if not isinstance(ids, list) or len(ids) != 1 or not isinstance(ids[0], str):
            raise DriveError("Drive did not generate a folder ID.")
        item_id = ids[0]
        params = {"fields": _ITEM_FIELDS}
        # Retrying creation with a preallocated ID cannot create a duplicate.
        try:
            row = self._api_request(
                "files",
                params,
                method="POST",
                body={
                    "id": item_id,
                    "name": name,
                    "parents": [parent_id],
                    "mimeType": _FOLDER_MIME,
                },
            )
        except DriveError as error:
            try:
                row = self._api_request(f"files/{quote(item_id, safe='')}", params)
            except DriveError:
                raise error from None
        item = _decode_item(row)
        if not isinstance(item, CloudItem) or not item.is_dir:
            raise DriveError("Drive did not return the created folder.")
        return item

    def _relocate_one(self, change: DriveRelocation) -> DriveWriteResult:
        """Contain a single item's failure so the rest of the batch can proceed."""
        params = {"fields": _ITEM_FIELDS}
        if change.old_parent_id and change.new_parent_id:
            params["removeParents"] = change.old_parent_id
            params["addParents"] = change.new_parent_id
        elif change.old_parent_id is not None or change.new_parent_id is not None:
            return DriveWriteResult(change.item_id, "A move requires both parent IDs.")

        patch: dict[str, object] = {}
        if change.name is not None:
            patch["name"] = change.name
        elif "addParents" not in params:
            return DriveWriteResult(change.item_id, "Expected a new name or parent.")
        try:
            row = self._api_request(
                f"files/{quote(change.item_id, safe='')}",
                params,
                body=patch,
                method="PATCH",
            )
            item = _decode_item(row)
            if not isinstance(item, CloudItem) or item.id != change.item_id:
                raise DriveError("Drive did not return the relocated item.")
        except DriveError as error:
            return DriveWriteResult(change.item_id, str(error))
        return DriveWriteResult(change.item_id, None, item)

    def relocate_many(
        self, changes: Iterable[DriveRelocation]
    ) -> tuple[DriveWriteResult, ...]:
        """Apply relocations of distinct Drive items by ID.

        Run at most 16 requests concurrently. Return updated Drive metadata
        or an error for each change, in input order.
        """
        with ThreadPoolExecutor(max_workers=16) as pool:
            return tuple(pool.map(self._relocate_one, changes))

    def trash(self, item_id: str) -> None:
        """Set the given Drive item's trashed flag; raise DriveError on failure."""
        self._api_request(
            f"files/{quote(item_id, safe='')}",
            {"fields": "id"},
            body={"trashed": True},
            method="PATCH",
        )
