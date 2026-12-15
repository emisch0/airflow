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
from __future__ import annotations

import ctypes
import os
import sys
import threading

import structlog

from airflow.sdk.exceptions import AirflowTaskTimeout


class TimeoutPosix:
    """POSIX Timeout version: To be used in a ``with`` block and timeout its content."""

    def __init__(self, seconds=1, error_message="Timeout"):
        super().__init__()
        self.seconds = seconds
        self.error_message = error_message + ", PID: " + str(os.getpid())
        self.log = structlog.get_logger(logger_name="task")
        self._timeout_supported = False
        self._timed_out = False

    def handle_timeout(self, signum, frame):
        """
        Only raise here.

        The handler can run while the main thread holds the log output's lock, and logging would
        deadlock. ``__exit__`` logs instead.
        """
        self._timed_out = True
        raise AirflowTaskTimeout(self.error_message)

    def __enter__(self):
        import signal

        self._timed_out = False
        try:
            signal.signal(signal.SIGALRM, self.handle_timeout)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
            self._timeout_supported = True
        except (AttributeError, ValueError):
            self.log.warning(
                "TimeoutPosix requires signal.SIGALRM and the main thread. Proceeding without a timeout."
            )
        return self

    def __exit__(self, type_, value, traceback):
        if not self._timeout_supported:
            return
        import signal

        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            # The alarm can still land on the line above, after the block ended.
            if self._timed_out:
                self.log.error("Process timed out", pid=os.getpid())


class TimeoutWindows:
    """
    Timeout for platforms without ``SIGALRM``: To be used in a ``with`` block and timeout its content.

    A timer thread raises ``AirflowTaskTimeout`` asynchronously in the thread that entered the block.
    The exception is delivered between Python bytecodes, so a blocking call in C code (a socket read,
    a sleep in an extension) is only interrupted once it returns to Python.
    """

    def __init__(self, seconds=1, error_message="Timeout"):
        super().__init__()
        self.seconds = seconds
        self.error_message = error_message + ", PID: " + str(os.getpid())
        self.log = structlog.get_logger(logger_name="task")
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._thread_id = 0
        self._active = False
        self._timed_out = False

    def handle_timeout(self):
        error_message = self.error_message

        class _Timeout(AirflowTaskTimeout):
            # PyThreadState_SetAsyncExc instantiates the class without arguments.
            def __init__(self):
                super().__init__(error_message)

        _Timeout.__name__ = _Timeout.__qualname__ = AirflowTaskTimeout.__name__

        with self._lock:
            if not self._active:
                return
            self._timed_out = True
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(self._thread_id), ctypes.py_object(_Timeout)
            )

    def __enter__(self):
        self._timed_out = False
        self._thread_id = threading.get_ident()
        self._active = True
        self._timer = threading.Timer(self.seconds, self.handle_timeout)
        self._timer.daemon = True
        self._timer.start()
        return self

    def __exit__(self, type_, value, traceback):
        with self._lock:
            self._active = False
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._timed_out:
            self.log.error("Process timed out", pid=os.getpid())


timeout = TimeoutWindows if sys.platform == "win32" else TimeoutPosix
