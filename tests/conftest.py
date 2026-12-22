"""Shared pytest setup.

- `--device` option (default: auto -> cuda if available, else cpu)
- `--dtype` option (default: bf16, to fit the 8 GB laptop)
- fixed seed before every test
- tests marked @pytest.mark.gpu are skipped automatically when no CUDA GPU exists
"""
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from models.common import parse_dtype, resolve_device, seed_everything


def pytest_addoption(parser):
    parser.addoption("--device", default="auto", help="cpu | cuda | auto")
    parser.addoption("--dtype", default="bf16", help="bf16 | fp16 | fp32")


@pytest.fixture(scope="session")
def device(request):
    return resolve_device(request.config.getoption("--device"))


@pytest.fixture(scope="session")
def dtype(request):
    return parse_dtype(request.config.getoption("--dtype"))


@pytest.fixture(autouse=True)
def _seed():
    seed_everything(0)


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="no CUDA GPU on this machine")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
