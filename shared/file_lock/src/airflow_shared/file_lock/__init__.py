# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""
Whole-file advisory locks with the ``fcntl.flock`` interface, on POSIX and Windows.

On POSIX this re-exports ``fcntl.flock`` and its constants unchanged. On Windows it implements
the same calls with ``LockFileEx``/``UnlockFileEx``, so a lock held elsewhere raises
``BlockingIOError`` under ``LOCK_NB`` exactly as ``flock`` does.

Windows byte-range locks are mandatory: a locked range cannot be read or written through other
handles. The lock therefore covers a single byte far past any real data, so readers of the file
are unaffected. Unlike ``flock``, a Windows lock is not reentrant: taking a second lock on the same
handle blocks (or, with ``LOCK_NB``, fails) instead of converting the first one.
"""

from __future__ import annotations

import sys
from typing import IO

__all__ = ["LOCK_EX", "LOCK_NB", "LOCK_SH", "LOCK_UN", "flock"]

if sys.platform != "win32":
    from fcntl import LOCK_EX, LOCK_NB, LOCK_SH, LOCK_UN, flock
else:
    import ctypes
    import errno
    import msvcrt
    from ctypes import wintypes

    # Same values as fcntl on Linux, so code that combines them with ``|`` reads the same.
    LOCK_SH = 1
    LOCK_EX = 2
    LOCK_NB = 4
    LOCK_UN = 8

    _LOCKFILE_FAIL_IMMEDIATELY = 0x1
    _LOCKFILE_EXCLUSIVE_LOCK = 0x2
    _ERROR_LOCK_VIOLATION = 33
    _ERROR_NOT_LOCKED = 158
    # One byte at offset 2**63 - 1: past the end of any real file.
    _OFFSET_LOW = 0xFFFFFFFF
    _OFFSET_HIGH = 0x7FFFFFFF

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _LockFileEx = _kernel32.LockFileEx
    _LockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _LockFileEx.restype = wintypes.BOOL
    _UnlockFileEx = _kernel32.UnlockFileEx
    _UnlockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _UnlockFileEx.restype = wintypes.BOOL

    def flock(fd: int | IO, operation: int) -> None:
        """Apply or remove a whole-file lock, with the semantics of ``fcntl.flock``."""
        handle = msvcrt.get_osfhandle(fd if isinstance(fd, int) else fd.fileno())
        overlapped = _Overlapped(Offset=_OFFSET_LOW, OffsetHigh=_OFFSET_HIGH)

        if operation & LOCK_UN:
            if not _UnlockFileEx(handle, 0, 1, 0, ctypes.byref(overlapped)):
                error = ctypes.get_last_error()
                # flock(LOCK_UN) on a file that holds no lock is not an error.
                if error != _ERROR_NOT_LOCKED:
                    raise ctypes.WinError(error)
            return

        if operation & LOCK_EX:
            flags = _LOCKFILE_EXCLUSIVE_LOCK
        elif operation & LOCK_SH:
            flags = 0
        else:
            raise ValueError(f"flock operation must include LOCK_SH, LOCK_EX or LOCK_UN, got {operation}")
        if operation & LOCK_NB:
            flags |= _LOCKFILE_FAIL_IMMEDIATELY

        if not _LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
            error = ctypes.get_last_error()
            if error == _ERROR_LOCK_VIOLATION:
                raise BlockingIOError(errno.EWOULDBLOCK, "File is locked by another process")
            raise ctypes.WinError(error)
