"""Fixture dùng chung: `mod` là module bài làm (exercise.py) hoặc lời giải (solution.py).

    pytest exercises/ex02_control_mdp               -> chấm exercise.py của bạn
    SOLUTION=1 pytest exercises/ex02_control_mdp    -> chấm solution.py
"""
import importlib.util
import os
import pathlib

import pytest

try:
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
except ImportError:  # ex02 không cần torch
    pass


def _load(directory: pathlib.Path):
    name = "solution" if os.environ.get("SOLUTION") == "1" else "exercise"
    path = directory / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{directory.name}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod(request):
    return _load(pathlib.Path(str(request.fspath)).parent)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: bài kiểm tra huấn luyện lâu (chạy với RUN_SLOW=1)")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="huấn luyện lâu; đặt RUN_SLOW=1 để chạy")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
