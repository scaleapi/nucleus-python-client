import time

import pytest

from tests.helpers import (
    TEST_MODEL_NAME,
    TEST_SLICE_NAME,
    create_box_annotations,
    create_predictions,
    get_uuid,
    unique_name,
    wait_for_job,
)
from tests.test_dataset import make_dataset_items, make_scenes


@pytest.fixture(scope="module")
def validate_dataset(CLIENT, module_cleanup):
    """SHOULD NOT BE MUTATED IN TESTS. This dataset lives for the whole test module scope."""
    ds = module_cleanup.dataset(
        CLIENT.create_dataset(
            unique_name("[Test Model CI] Dataset"), is_scene=False
        )
    )
    yield ds


@pytest.fixture(scope="module")
def dataset_items(validate_dataset):
    items = make_dataset_items()
    job = validate_dataset.append(items)
    wait_for_job(job)
    yield items


@pytest.fixture(scope="module")
def slice_items(dataset_items):
    yield dataset_items[:2]


@pytest.fixture(scope="module")
def test_slice(validate_dataset, slice_items):
    slc = validate_dataset.create_slice(
        name=unique_name(TEST_SLICE_NAME),
        reference_ids=[item.reference_id for item in slice_items],
    )
    yield slc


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


@pytest.fixture(scope="module")
def module_scope_scene_datasets(CLIENT, module_cleanup):
    test_scene_datasets = []
    for i in range(3):
        dataset_name = f"[PyTest] CLI {i} {get_uuid()} (Scene)"
        test_scene_datasets.append(
            module_cleanup.dataset(
                CLIENT.create_dataset(dataset_name, is_scene=True)
            )
        )
    yield test_scene_datasets


@pytest.fixture(scope="module")
def populated_scene_dataset(module_scope_scene_datasets):
    yield module_scope_scene_datasets[0]


@pytest.fixture(scope="module")
def slice_scenes():
    scenes = make_scenes()[:1]
    yield scenes


@pytest.fixture(scope="module")
def scenes(populated_scene_dataset, slice_scenes):
    job = populated_scene_dataset.append(slice_scenes)
    wait_for_job(job)
    yield slice_scenes


@pytest.fixture(scope="module")
def test_scene_slice(populated_scene_dataset, scenes):
    slice_name = unique_name("[PyTest] CLI Scene Slice")
    slc = populated_scene_dataset.create_slice(
        name=slice_name,
        reference_ids=[scene.reference_id for scene in scenes],
    )
    yield slc


@pytest.fixture(scope="module")
def model(CLIENT, module_cleanup):
    model_reference = "model_" + str(time.time())
    model = module_cleanup.model(
        CLIENT.create_model(unique_name(TEST_MODEL_NAME), model_reference)
    )
    yield model


@pytest.fixture(scope="module")
def annotations(validate_dataset, slice_items):
    annotations = create_box_annotations(validate_dataset, slice_items)
    yield annotations


@pytest.fixture(scope="module")
def predictions(model, validate_dataset, annotations):
    predictions = create_predictions(validate_dataset, model, annotations)
    yield predictions


@pytest.fixture(scope="module")
def scenario_test(
    CLIENT, test_slice, annotations, module_cleanup
):  # `annotations` must run first so the slice has annotations
    test_name = "scenario_test_" + get_uuid()  # use uuid to make unique
    scenario_test = module_cleanup.scenario_test(
        CLIENT.validate.create_scenario_test(
            name=test_name,
            slice_id=test_slice.id,
            evaluation_functions=[CLIENT.validate.eval_functions.bbox_recall],
        )
    )
    yield scenario_test
