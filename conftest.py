# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Isolate the user profile before pytest imports the DataLab test package."""

import os
from tempfile import TemporaryDirectory

# Plugins resolve their directory at import time, and Qt cleanup may run at exit.
_profile = TemporaryDirectory(prefix="datalab-pytest-")
for _variable in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME"):
    os.environ[_variable] = _profile.name
