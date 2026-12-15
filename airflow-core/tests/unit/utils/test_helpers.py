#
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

import itertools
import re
import sys
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from airflow.jobs.base_job_runner import BaseJobRunner
from airflow.serialization.definitions.notset import NOTSET
from airflow.utils import helpers
from airflow.utils.helpers import (
    at_most_one,
    build_airflow_dagrun_url,
    exactly_one,
    merge_dicts,
    prune_dict,
    validate_key,
)

from tests_common.test_utils.db import clear_db_dags, clear_db_runs

if TYPE_CHECKING:
    from airflow.jobs.job import Job

CHUNK_SIZE_POSITIVE_INT = "Chunk size must be a positive integer"


@pytest.fixture
def clear_db():
    clear_db_runs()
    clear_db_dags()
    yield
    clear_db_runs()
    clear_db_dags()


class TestHelpers:
    def test_chunks(self):
        with pytest.raises(ValueError, match=CHUNK_SIZE_POSITIVE_INT):
            list(helpers.chunks([1, 2, 3], 0))

        with pytest.raises(ValueError, match=CHUNK_SIZE_POSITIVE_INT):
            list(helpers.chunks([1, 2, 3], -3))

        assert list(helpers.chunks([], 5)) == []
        assert list(helpers.chunks([1], 1)) == [[1]]
        assert list(helpers.chunks([1, 2, 3], 2)) == [[1, 2], [3]]

    def test_is_container(self):
        assert not helpers.is_container("a string is not a container")
        assert helpers.is_container(["a", "list", "is", "a", "container"])

        assert helpers.is_container(["test_list"])
        assert not helpers.is_container("test_str_not_iterable")
        # Pass an object that is not iter nor a string.
        assert not helpers.is_container(10)

    def test_convert_camel_to_snake(self):
        assert helpers.convert_camel_to_snake("LocalTaskJob") == "local_task_job"
        assert helpers.convert_camel_to_snake("somethingVeryRandom") == "something_very_random"

    def test_merge_dicts(self):
        """
        Test _merge method from JSONFormatter
        """
        dict1 = {"a": 1, "b": 2, "c": 3}
        dict2 = {"a": 1, "b": 3, "d": 42}
        merged = merge_dicts(dict1, dict2)
        assert merged == {"a": 1, "b": 3, "c": 3, "d": 42}

    def test_merge_dicts_recursive_overlap_l1(self):
        """
        Test merge_dicts with recursive dict; one level of nesting
        """
        dict1 = {"a": 1, "r": {"a": 1, "b": 2}}
        dict2 = {"a": 1, "r": {"c": 3, "b": 0}}
        merged = merge_dicts(dict1, dict2)
        assert merged == {"a": 1, "r": {"a": 1, "b": 0, "c": 3}}

    def test_merge_dicts_recursive_overlap_l2(self):
        """
        Test merge_dicts with recursive dict; two levels of nesting
        """
        dict1 = {"a": 1, "r": {"a": 1, "b": {"a": 1}}}
        dict2 = {"a": 1, "r": {"c": 3, "b": {"b": 1}}}
        merged = merge_dicts(dict1, dict2)
        assert merged == {"a": 1, "r": {"a": 1, "b": {"a": 1, "b": 1}, "c": 3}}

    def test_merge_dicts_recursive_right_only(self):
        """
        Test merge_dicts with recursive when dict1 doesn't have any nested dict
        """
        dict1 = {"a": 1}
        dict2 = {"a": 1, "r": {"c": 3, "b": 0}}
        merged = merge_dicts(dict1, dict2)
        assert merged == {"a": 1, "r": {"b": 0, "c": 3}}

    @pytest.mark.parametrize("existing", [1, "x", [1, 2], None])
    def test_merge_dicts_overwrites_non_dict_with_dict(self, existing):
        assert merge_dicts({"a": existing}, {"a": {"b": 2}}) == {"a": {"b": 2}}

    def test_build_airflow_dagrun_url(self):
        expected_url = "/dags/somedag/runs/abc123"
        assert build_airflow_dagrun_url(dag_id="somedag", run_id="abc123") == expected_url

    @pytest.mark.parametrize(
        ("key_id", "message", "exception"),
        [
            (3, "The key has to be a string and is <class 'int'>:3", TypeError),
            (None, "The key has to be a string and is <class 'NoneType'>:None", TypeError),
            ("simple_key", None, None),
            ("simple-key", None, None),
            ("group.simple_key", None, None),
            ("root.group.simple-key", None, None),
            (
                "key with space",
                "The key 'key with space' has to be made of alphanumeric "
                "characters, dashes, dots and underscores exclusively",
                ValueError,
            ),
            (
                "key_with_!",
                "The key 'key_with_!' has to be made of alphanumeric "
                "characters, dashes, dots and underscores exclusively",
                ValueError,
            ),
            (" " * 251, "The key has to be less than 250 characters, not 251", ValueError),
            (
                "my..key",
                "The key 'my..key' must not contain consecutive dots ('..') to prevent path traversal",
                ValueError,
            ),
            (
                "..",
                "The key '..' must not contain consecutive dots ('..') to prevent path traversal",
                ValueError,
            ),
        ],
    )
    def test_validate_key(self, key_id, message, exception):
        if message:
            with pytest.raises(exception, match=re.escape(message)):
                validate_key(key_id)
        else:
            validate_key(key_id)

    def test_exactly_one(self):
        """
        Checks that when we set ``true_count`` elements to "truthy", and others to "falsy",
        we get the expected return.

        We check for both True / False, and truthy / falsy values 'a' and '', and verify that
        they can safely be used in any combination.
        """

        def assert_exactly_one(true=0, truthy=0, false=0, falsy=0):
            sample = []
            for truth_value, num in [(True, true), (False, false), ("a", truthy), ("", falsy)]:
                if num:
                    sample.extend([truth_value] * num)
            if sample:
                expected = true + truthy == 1
                assert exactly_one(*sample) is expected

        for row in itertools.product(range(4), repeat=4):
            assert_exactly_one(*row)

    def test_exactly_one_should_fail(self):
        with pytest.raises(ValueError, match="Not supported for iterable args"):
            exactly_one([True, False])

    def test_at_most_one(self):
        """
        Checks that when we set ``true_count`` elements to "truthy", and others to "falsy",
        we get the expected return.
        We check for both True / False, and truthy / falsy values 'a' and '', and verify that
        they can safely be used in any combination.
        NOTSET values should be ignored.
        """

        def assert_at_most_one(true=0, truthy=0, false=0, falsy=0, notset=0):
            sample = []
            for truth_value, num in [
                (True, true),
                (False, false),
                ("a", truthy),
                ("", falsy),
                (NOTSET, notset),
            ]:
                if num:
                    sample.extend([truth_value] * num)
            if sample:
                expected = true + truthy in (0, 1)
                assert at_most_one(*sample) is expected

        for row in itertools.product(range(4), repeat=4):
            print(row)
            assert_at_most_one(*row)

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            (
                "strict",
                {
                    "b": "",
                    "c": {"b": "", "c": "hi", "d": ["", 0, "1"]},
                    "d": ["", 0, "1"],
                    "e": ["", 0, {"b": "", "c": "hi", "d": ["", 0, "1"]}, ["", 0, "1"], [""]],
                    "f": {},
                    "g": [""],
                },
            ),
            (
                "truthy",
                {
                    "c": {"c": "hi", "d": ["1"]},
                    "d": ["1"],
                    "e": [{"c": "hi", "d": ["1"]}, ["1"]],
                },
            ),
        ],
    )
    def test_prune_dict(self, mode, expected):
        l1 = ["", 0, "1", None]
        d1 = {"a": None, "b": "", "c": "hi", "d": l1}
        d2 = {"a": None, "b": "", "c": d1, "d": l1, "e": [None, "", 0, d1, l1, [""]], "f": {}, "g": [""]}
        assert prune_dict(d2, mode=mode) == expected

    @pytest.mark.parametrize(
        ("func_name", "target_module"),
        [
            ("render_template_as_native", "airflow.sdk.definitions.context"),
            ("render_template_to_string", "airflow.sdk.definitions.context"),
            ("prevent_duplicates", "airflow.sdk.definitions.mappedoperator"),
        ],
    )
    def test_deprecated_imports(self, func_name, target_module):
        import importlib

        with pytest.deprecated_call():
            imported_func = getattr(helpers, func_name)
        target_mod = importlib.import_module(target_module)
        expected_func = getattr(target_mod, func_name)
        assert imported_func is expected_func

    def test_deprecated_imports_unknown_attribute(self):
        with pytest.raises(
            AttributeError, match="module 'airflow.utils.helpers' has no attribute 'non_existent_func'"
        ):
            _ = helpers.non_existent_func


class MockJobRunner(BaseJobRunner):
    job_type = "MockJob"

    def __init__(self, job: Job, func=None):
        super().__init__(job)
        self.job = job
        self.job.job_type = self.job_type
        self.func = func

    def _execute(self):
        if self.func is not None:
            return self.func()
        return None


class SchedulerJobRunner(MockJobRunner):
    job_type = "SchedulerJob"


class TriggererJobRunner(MockJobRunner):
    job_type = "TriggererJob"


class TestPromptWithTimeout:
    @pytest.mark.parametrize(
        ("typed", "default", "expected"),
        [
            pytest.param("y", None, True, id="yes"),
            pytest.param("NO", None, False, id="no"),
            pytest.param("", False, False, id="default"),
        ],
    )
    def test_answer_before_timeout(self, monkeypatch, typed, default, expected):
        monkeypatch.setattr("builtins.input", lambda: typed)
        assert (
            helpers.prompt_with_timeout("Sure?", timeout=5, default=default, output_fn=lambda _: None)
            is expected
        )

    @pytest.mark.parametrize("platform", ["linux", "win32"])
    @mock.patch.object(helpers, "_ask_yesno_until_deadline_windows", autospec=True, return_value=None)
    @mock.patch.object(helpers, "_ask_yesno_until_alarm", autospec=True, return_value=None)
    def test_timeout_raises(self, mock_alarm, mock_windows, monkeypatch, platform):
        monkeypatch.setattr(sys, "platform", platform)
        with pytest.raises(TimeoutError, match="Timeout 4s reached"):
            helpers.prompt_with_timeout("Sure?", timeout=4, output_fn=lambda _: None)

    @mock.patch.object(helpers, "_ask_yesno_until_deadline_windows", autospec=True, return_value=True)
    def test_uses_console_reader_on_windows(self, mock_reader, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        assert helpers.prompt_with_timeout("Sure?", timeout=4, default=False) is True
        mock_reader.assert_called_once_with("Sure?", 4, False, print)


class _FakeConsole:
    """Stands in for ``msvcrt``: replays ``keys`` as typed characters, then reports no key pressed."""

    def __init__(self, keys: str):
        self._keys = list(keys)
        self.echoed: list[str] = []

    def kbhit(self) -> bool:
        return bool(self._keys)

    def getwche(self) -> str:
        return self._keys.pop(0)

    def putwch(self, char: str) -> None:
        self.echoed.append(char)


class TestAskYesnoUntilDeadlineWindows:
    @pytest.mark.parametrize(
        ("keys", "default", "expected", "retries"),
        [
            pytest.param("y\r", None, True, 0, id="yes"),
            pytest.param("No\r", None, False, 0, id="no"),
            pytest.param("\r", False, False, 0, id="default"),
            pytest.param("x\b\by\r", None, True, 0, id="backspace"),
            pytest.param("maybe\ry\r", None, True, 1, id="retry-after-invalid"),
        ],
    )
    def test_reads_answer(self, monkeypatch, keys, default, expected, retries):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(helpers, "msvcrt", _FakeConsole(keys), raising=False)
        output: list[str] = []

        answer = helpers._ask_yesno_until_deadline_windows("Sure?", 5, default, output.append)

        assert answer is expected
        assert output == ["Sure?"] + ["Please respond with y/yes or n/no."] * retries

    @mock.patch.object(helpers, "time", autospec=True)
    def test_returns_none_at_deadline(self, mock_time, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(helpers, "msvcrt", _FakeConsole(""), raising=False)
        mock_time.monotonic.side_effect = [0.0, 1.0, 5.0]

        assert helpers._ask_yesno_until_deadline_windows("Sure?", 5, None, lambda _: None) is None
        mock_time.sleep.assert_called_once_with(0.05)

    def test_refuses_to_run_off_windows(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        with pytest.raises(RuntimeError, match="only on Windows"):
            helpers._ask_yesno_until_deadline_windows("Sure?", 5, None, lambda _: None)
