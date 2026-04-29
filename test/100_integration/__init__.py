"""
@author Concordance / Remy SIAHAAN
"""

import os
from pathlib import Path

os.environ.setdefault("MSAE_ENABLE_CONFIG_LOGGING", "false")
os.environ.setdefault("MSAE_CONFIG_PATH", str(Path(__file__).resolve().parents[2] / "msae-config.toml"))
os.environ.setdefault("MSAE_CREATE_CONFIG_IF_MISSING", "true")
