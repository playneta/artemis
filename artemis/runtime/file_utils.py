# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small cross-platform filesystem primitives shared by runtime writers."""

from __future__ import annotations

import os
from os import PathLike
import time


def replace_with_retry(
    source: str | PathLike[str],
    destination: str | PathLike[str],
    *,
    max_retries: int = 5,
    delay: float = 0.02,
) -> None:
    """Atomically replace ``destination``, retrying transient sharing violations."""
    last_error: OSError | None = None
    for attempt in range(max_retries):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(delay)
    if last_error is not None:
        raise last_error
