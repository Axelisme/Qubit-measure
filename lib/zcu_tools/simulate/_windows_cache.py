"""Win32 checks for the disposable numeric cache; no ACLs are changed here."""

import ctypes as ct
import sys
from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR
from functools import cache
from pathlib import Path

_OWNER_AND_DACL_SECURITY_INFORMATION = 0x5
_SE_FILE_OBJECT = 1
_ACL_SIZE_INFORMATION = 2
_ACCESS_ALLOWED_ACE = 0
_ACCESS_DENIED_ACE = 1
_TOKEN_QUERY = 0x8
_TOKEN_USER = 1
_FILE_PERSISTENT_ACLS = 0x8
_DRIVE_REMOVABLE = 2
_DRIVE_FIXED = 3
_SYSTEM_AND_ADMINISTRATORS = (22, 26)
_OWNER_RIGHTS = 71


class _AclSize(ct.Structure):
    _fields_ = [("count", DWORD), ("bytes_in_use", DWORD), ("bytes_free", DWORD)]


class _AllowedAce(ct.Structure):
    _fields_ = [
        ("kind", ct.c_ubyte),
        ("flags", ct.c_ubyte),
        ("size", ct.c_ushort),
        ("mask", DWORD),
        ("sid_start", DWORD),
    ]


@cache
def _libraries() -> tuple[ct.CDLL, ct.CDLL]:
    if sys.platform != "win32":
        raise RuntimeError("Windows ACL checks require Windows")
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    security = ct.WinDLL("advapi32", use_last_error=True)
    ptr = ct.c_void_p
    ptr_out = ct.POINTER(ptr)
    dword_out = ct.POINTER(DWORD)
    for function, result, arguments in (
        (kernel.GetCurrentProcess, HANDLE, ()),
        (kernel.CloseHandle, BOOL, (HANDLE,)),
        (kernel.LocalFree, ptr, (ptr,)),
        (kernel.GetDriveTypeW, ct.c_uint, (LPCWSTR,)),
        (
            kernel.GetVolumeInformationW,
            BOOL,
            (LPCWSTR, ptr, DWORD, ptr, ptr, dword_out, ptr, DWORD),
        ),
        (security.OpenProcessToken, BOOL, (HANDLE, DWORD, ptr_out)),
        (security.GetTokenInformation, BOOL, (HANDLE, ct.c_int, ptr, DWORD, dword_out)),
        (
            security.GetNamedSecurityInfoW,
            DWORD,
            (LPCWSTR, ct.c_int, DWORD, ptr_out, ptr_out, ptr_out, ptr_out, ptr_out),
        ),
        (security.GetAclInformation, BOOL, (ptr, ptr, DWORD, ct.c_int)),
        (security.GetAce, BOOL, (ptr, DWORD, ptr_out)),
        (security.EqualSid, BOOL, (ptr, ptr)),
        (security.IsWellKnownSid, BOOL, (ptr, ct.c_int)),
    ):
        function.restype = result
        function.argtypes = arguments
    return kernel, security


def require_local_acl_volume(root: Path) -> None:
    """Require an absolute Windows cache path on a local ACL-capable volume.

    Raise OSError if the volume cannot be verified or PermissionError if it is
    unsuitable. Call before creating anything under the root.
    """
    kernel, _ = _libraries()
    if kernel.GetDriveTypeW(root.anchor) not in (_DRIVE_FIXED, _DRIVE_REMOVABLE):
        raise PermissionError("cache root must be on a local Windows volume")
    flags = DWORD()
    if not kernel.GetVolumeInformationW(
        root.anchor, None, 0, None, None, ct.byref(flags), None, 0
    ):
        raise OSError("cannot verify Windows cache volume permissions")
    if not flags.value & _FILE_PERSISTENT_ACLS:
        raise PermissionError("cache volume must support persistent Windows ACLs")


def _current_user_sid() -> ct.Array[ct.c_char]:
    kernel, security = _libraries()
    token = HANDLE()
    if not security.OpenProcessToken(
        kernel.GetCurrentProcess(), _TOKEN_QUERY, ct.byref(token)
    ):
        raise PermissionError("cannot open current Windows access token")
    try:
        size = DWORD()
        # The first call supplies the buffer size in bytes, not the token data.
        security.GetTokenInformation(token, _TOKEN_USER, None, 0, ct.byref(size))
        buffer = ct.create_string_buffer(size.value)
        if not security.GetTokenInformation(
            token, _TOKEN_USER, buffer, len(buffer), ct.byref(size)
        ):
            raise PermissionError("cannot read current Windows user SID")
        return buffer
    finally:
        kernel.CloseHandle(token)


def _trusted(sid: ct.c_void_p, current_user: ct.c_void_p) -> bool:
    _, security = _libraries()
    return bool(security.EqualSid(sid, current_user)) or any(
        security.IsWellKnownSid(sid, kind) for kind in _SYSTEM_AND_ADMINISTRATORS
    )


def _check_dacl(acl: ct.c_void_p, current_user: ct.c_void_p) -> None:
    _, security = _libraries()
    size = _AclSize()
    if not acl or not security.GetAclInformation(
        acl, ct.byref(size), ct.sizeof(size), _ACL_SIZE_INFORMATION
    ):
        raise PermissionError("cache path has no verifiable Windows DACL")
    for index in range(size.count):
        entry = ct.c_void_p()
        if not security.GetAce(acl, index, ct.byref(entry)) or entry.value is None:
            raise PermissionError("cannot read Windows cache ACL entry")
        ace = _AllowedAce.from_address(entry.value)
        if ace.kind == _ACCESS_DENIED_ACE:
            continue
        if ace.kind != _ACCESS_ALLOWED_ACE or ace.size < ct.sizeof(_AllowedAce):
            raise PermissionError("cache path has an unsupported Windows ACL entry")
        sid = ct.c_void_p(entry.value + _AllowedAce.sid_start.offset)
        if not (
            _trusted(sid, current_user) or security.IsWellKnownSid(sid, _OWNER_RIGHTS)
        ):
            raise PermissionError("cache path grants access to other Windows accounts")


def require_private_acl(path: Path) -> None:
    """Check an existing Windows cache directory or file without changing its ACL.

    Only the current user, Administrators, SYSTEM and the verified owner's
    rights may have allow entries. Raise OSError for missing/unreadable ACLs or
    PermissionError for permissions outside this conservative policy.
    """
    kernel, security = _libraries()
    token_user = _current_user_sid()
    # TOKEN_USER starts with the SID pointer; its storage lives in token_user.
    current_user = ct.c_void_p.from_buffer(token_user)
    owner, acl, descriptor = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    status = security.GetNamedSecurityInfoW(
        str(path),
        _SE_FILE_OBJECT,
        _OWNER_AND_DACL_SECURITY_INFORMATION,
        ct.byref(owner),
        None,
        ct.byref(acl),
        None,
        ct.byref(descriptor),
    )
    if status in (2, 3):
        raise FileNotFoundError(f"cache path is missing: {path}")
    if status != 0:
        raise OSError(f"cannot read Windows cache permissions (status {status})")
    try:
        if not owner or not _trusted(owner, current_user):
            raise PermissionError("cache path has an untrusted Windows owner")
        _check_dacl(acl, current_user)
    finally:
        kernel.LocalFree(descriptor)
