"""Windows job objects: the counterpart of POSIX resource limits for the parsing sandbox.

Every process in the job gets the memory limit, the CPU-time limit covers the job as a whole, and closing the
job kills whatever still runs in it. Windows has no per-process file-size limit.
"""

from __future__ import annotations

import ctypes
import sys

assert sys.platform == "win32"
from ctypes import wintypes  # noqa: E402

_JOB_TIME, _ACTIVE_PROCESS, _PROCESS_MEMORY = 0x4, 0x8, 0x100
_DIE_ON_UNHANDLED_EXCEPTION, _KILL_ON_JOB_CLOSE = 0x400, 0x2000
_EXTENDED_LIMIT_INFORMATION = 9
MAX_PROCESSES = 8  # the parser, its OCR helper, and headroom


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateJobObjectW.restype = wintypes.HANDLE
_k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
_k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
_k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]


class Job:
    def __init__(self, memory_mb: int, cpu_s: int):
        self._handle = _k32.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = (_JOB_TIME | _ACTIVE_PROCESS | _PROCESS_MEMORY
                                                   | _DIE_ON_UNHANDLED_EXCEPTION | _KILL_ON_JOB_CLOSE)
        limits.BasicLimitInformation.PerJobUserTimeLimit = max(1, cpu_s) * 10_000_000  # in 100 ns; 0 is refused
        limits.BasicLimitInformation.ActiveProcessLimit = MAX_PROCESSES
        limits.ProcessMemoryLimit = memory_mb * 1024 * 1024
        if not _k32.SetInformationJobObject(self._handle, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits),
                                            ctypes.sizeof(limits)):
            err = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise err

    def add(self, process_handle: int) -> None:
        if not _k32.AssignProcessToJobObject(self._handle, process_handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self._handle:
            _k32.CloseHandle(self._handle)
            self._handle = None
