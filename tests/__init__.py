import sys

from . import mock_sounddevice

sys.modules["sounddevice"] = mock_sounddevice
