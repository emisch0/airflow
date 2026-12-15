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

import signal
import sys
from argparse import Namespace
from unittest import mock

import pytest

from airflow.cli.commands import daemon_utils


def _args(daemon: bool) -> Namespace:
    return Namespace(daemon=daemon, pid=None, stdout=None, stderr=None, log_file=None)


def test_daemon_rejected_on_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    calls: list[None] = []

    with pytest.raises(SystemExit, match="--daemon is not supported on Windows"):
        daemon_utils.run_command_with_daemon_option(
            args=_args(daemon=True), process_name="scheduler", callback=lambda: calls.append(None)
        )

    assert calls == []


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        pytest.param((), "SIGQUIT", id="posix"),
        pytest.param(("SIGQUIT",), "SIGBREAK", id="windows"),
        pytest.param(("SIGQUIT", "SIGBREAK"), None, id="neither"),
    ],
)
@mock.patch.object(daemon_utils.signal, "signal", autospec=True)
def test_foreground_registers_stack_dump_signal(mock_signal, monkeypatch, missing, expected):
    for name in missing:
        monkeypatch.delattr(signal, name, raising=False)
    if expected == "SIGBREAK" and not hasattr(signal, "SIGBREAK"):
        monkeypatch.setattr(signal, "SIGBREAK", 21, raising=False)
    calls: list[None] = []

    daemon_utils.run_command_with_daemon_option(
        args=_args(daemon=False), process_name="scheduler", callback=lambda: calls.append(None)
    )

    assert calls == [None]
    registered = [call.args[0] for call in mock_signal.call_args_list]
    assert registered[:2] == [signal.SIGINT, signal.SIGTERM]
    if expected is None:
        assert len(registered) == 2
    else:
        assert registered[2] == getattr(signal, expected)
