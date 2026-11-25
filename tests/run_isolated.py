"""Run pytest without reading the local .env, including app.main's module app."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pydantic_settings.sources import DotEnvSettingsSource
DotEnvSettingsSource._read_env_files = lambda self: {}
import pytest
raise SystemExit(pytest.main(sys.argv[1:] or ['-q']))
