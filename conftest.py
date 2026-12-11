import os
from typing import TYPE_CHECKING

import pytest

import nucleus
from tests.helpers import (
    TEST_DATASET_ITEMS,
    TEST_DATASET_NAME,
    Cleanup,
    get_uuid,
    unique_name,
    wait_for_job,
)

if TYPE_CHECKING:
    from nucleus import NucleusClient

assert (
    "NUCLEUS_PYTEST_API_KEY" in os.environ
    or "NUCLEUS_PYTEST_LIMITED_ACCESS_KEY" in os.environ
), (
    "You must set at least one of 'NUCLEUS_PYTEST_API_KEY' or "
    "'NUCLEUS_PYTEST_LIMITED_ACCESS_KEY' environment variables to run the test suite"
)

API_KEY = (
    os.environ.get("NUCLEUS_PYTEST_API_KEY")
    if "NUCLEUS_PYTEST_API_KEY" in os.environ
    else None
)
LIMITED_ACCESS_KEY = (
    os.environ.get("NUCLEUS_PYTEST_LIMITED_ACCESS_KEY")
    if "NUCLEUS_PYTEST_LIMITED_ACCESS_KEY" in os.environ
    else None
)


@pytest.fixture(scope="session")
def CLIENT():
    if API_KEY and LIMITED_ACCESS_KEY:
        raise RuntimeError(
            "Set only one of NUCLEUS_PYTEST_API_KEY or NUCLEUS_PYTEST_LIMITED_ACCESS_KEY, not both."
        )
    if API_KEY:
        return nucleus.NucleusClient(api_key=API_KEY)
    # LIMITED_ACCESS_KEY only
    return nucleus.NucleusClient(limited_access_key=LIMITED_ACCESS_KEY)


@pytest.fixture()
def cleanup(CLIENT: "NucleusClient"):
    tracker = Cleanup(CLIENT)
    yield tracker
    tracker.run()


@pytest.fixture(scope="module")
def module_cleanup(CLIENT: "NucleusClient"):
    tracker = Cleanup(CLIENT)
    yield tracker
    tracker.run()


@pytest.fixture()
def dataset(CLIENT: "NucleusClient", cleanup: Cleanup):
    test_dataset = cleanup.dataset(
        CLIENT.create_dataset(unique_name(TEST_DATASET_NAME), is_scene=False)
    )
    wait_for_job(test_dataset.append(TEST_DATASET_ITEMS))
    yield test_dataset


@pytest.fixture()
def model(CLIENT: "NucleusClient", cleanup: Cleanup):
    yield cleanup.model(
        CLIENT.create_model(
            unique_name(TEST_DATASET_NAME), f"fake_reference_id_{get_uuid()}"
        )
    )
