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

import pytest

from airflow_shared.file_lock import LOCK_EX, LOCK_NB, LOCK_SH, LOCK_UN, flock


@pytest.fixture
def lock_path(tmp_path):
    path = tmp_path / "test.lock"
    path.write_text("payload")
    return path


# Each open() is a separate open file description (POSIX) or handle (Windows), so two opens
# in one process contend for the lock just as two processes would.


def test_exclusive_lock_blocks_second_exclusive(lock_path):
    with open(lock_path) as first, open(lock_path) as second:
        flock(first, LOCK_EX | LOCK_NB)
        with pytest.raises(BlockingIOError):
            flock(second, LOCK_EX | LOCK_NB)
        flock(first, LOCK_UN)
        flock(second, LOCK_EX | LOCK_NB)
        flock(second, LOCK_UN)


def test_shared_locks_coexist_and_block_exclusive(lock_path):
    with open(lock_path) as first, open(lock_path) as second, open(lock_path) as third:
        flock(first, LOCK_SH)
        flock(second, LOCK_SH | LOCK_NB)
        with pytest.raises(BlockingIOError):
            flock(third, LOCK_EX | LOCK_NB)
        flock(first, LOCK_UN)
        flock(second, LOCK_UN)
        flock(third, LOCK_EX | LOCK_NB)
        flock(third, LOCK_UN)


def test_lock_accepts_file_descriptor(lock_path):
    with open(lock_path) as first, open(lock_path) as second:
        flock(first.fileno(), LOCK_EX | LOCK_NB)
        with pytest.raises(BlockingIOError):
            flock(second.fileno(), LOCK_EX | LOCK_NB)
        flock(first.fileno(), LOCK_UN)


def test_unlock_without_lock_is_noop(lock_path):
    with open(lock_path) as f:
        flock(f, LOCK_UN)


def test_locked_file_stays_readable(lock_path):
    with open(lock_path) as holder:
        flock(holder, LOCK_EX)
        assert lock_path.read_text() == "payload"
        flock(holder, LOCK_UN)
