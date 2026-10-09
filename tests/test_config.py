import os
from pathlib import Path
from program import load_ini_config


def test_load_ini_config(tmp_path):
    cfg = tmp_path / "test.ini"
    cfg.write_text("""
[program]
embed-size = 32
scale = true
threshold = 0.75
name = example
none_value = None
bool_false = false
float_value = 1.5
""")

    overrides = load_ini_config(str(cfg))

    assert overrides['embed_size'] == 32
    assert overrides['scale'] is True
    assert abs(overrides['threshold'] - 0.75) < 1e-9
    assert overrides['name'] == 'example'
    assert overrides['none_value'] is None
    assert overrides['bool_false'] is False
    assert abs(overrides['float_value'] - 1.5) < 1e-9


def test_load_ini_config_parses_resolution_list(tmp_path):
    cfg = tmp_path / "test_resolution.ini"
    cfg.write_text("""
[program]
resolution = 0.5, 1.0, 1.5
""")

    overrides = load_ini_config(str(cfg))

    assert overrides['resolution'] == [0.5, 1.0, 1.5]
