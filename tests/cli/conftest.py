import os

import pytest
from click.testing import CliRunner

from tests.helpers import (
    create_box_annotations,
    create_predictions,
    get_uuid,
    unique_name,
    wait_for_job,
)
from tests.test_dataset import make_dataset_items


@pytest.fixture(autouse=True)
def cli_credentials(monkeypatch):
    api_key = os.environ.get("NUCLEUS_PYTEST_API_KEY")
    if api_key is not None:
        monkeypatch.setenv("NUCLEUS_API_KEY", api_key)
    limited_access_key = os.environ.get("NUCLEUS_PYTEST_LIMITED_ACCESS_KEY")
    if limited_access_key is not None:
        monkeypatch.setenv("NUCLEUS_LIMITED_ACCESS_KEY", limited_access_key)


@pytest.fixture
def runner():
    yield CliRunner()


@pytest.fixture(scope="module")
def module_scope_datasets(CLIENT, module_cleanup):
    test_datasets = []
    for i in range(3):
        dataset_name = f"[PyTest] CLI {i} {get_uuid()}"
        test_datasets.append(
            module_cleanup.dataset(
                CLIENT.create_dataset(dataset_name, is_scene=False)
            )
        )
    yield test_datasets


@pytest.fixture(scope="function")
def function_scope_dataset(CLIENT, cleanup):
    dataset = cleanup.dataset(
        CLIENT.create_dataset(f"[PyTest] Dataset {get_uuid()}")
    )
    yield dataset


@pytest.fixture(scope="module")
def module_scope_models(CLIENT, module_cleanup):
    models = []
    for i in range(3):
        model_name = unique_name(f"[PyTest] Model {i}")
        model_ref = f"pytest_model_{i}_{get_uuid()}"
        models.append(
            module_cleanup.model(CLIENT.create_model(model_name, model_ref))
        )
    yield models


@pytest.fixture(scope="module")
def populated_dataset(module_scope_datasets):
    yield module_scope_datasets[0]


@pytest.fixture(scope="module")
def model(module_scope_models):
    yield module_scope_models[0]


@pytest.fixture(scope="module")
def dataset_items(populated_dataset):
    items = make_dataset_items()
    job = populated_dataset.append(items)
    wait_for_job(job)
    yield items


@pytest.fixture(scope="module")
def slice_items(dataset_items):
    yield dataset_items[:2]


@pytest.fixture(scope="module")
def test_slice(populated_dataset, slice_items):
    slice_name = unique_name("[PyTest] CLI Slice")
    slc = populated_dataset.create_slice(
        name=slice_name,
        reference_ids=[item.reference_id for item in slice_items],
    )
    yield slc


@pytest.fixture(scope="module")
def annotations(populated_dataset, slice_items):
    annotations = create_box_annotations(populated_dataset, slice_items)
    yield annotations


@pytest.fixture(scope="module")
def predictions(model, populated_dataset, annotations):
    predictions = create_predictions(populated_dataset, model, annotations)
    yield predictions


@pytest.fixture(scope="module")
def scenario_test(
    CLIENT, test_slice, annotations, predictions, module_cleanup
):
    test_name = "scenario_test_" + get_uuid()  # use uuid to make unique
    scenario_test = module_cleanup.scenario_test(
        CLIENT.validate.create_scenario_test(
            name=test_name,
            slice_id=test_slice.id,
            evaluation_functions=[CLIENT.validate.eval_functions.bbox_recall],
        )
    )
    yield scenario_test
