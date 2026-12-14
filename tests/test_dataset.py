import copy
import glob
import math
import os
import time
from unittest.mock import MagicMock

import pytest

from nucleus import Dataset, DatasetItem, NucleusClient
from nucleus.annotation import (
    BoxAnnotation,
    CategoryAnnotation,
    MultiCategoryAnnotation,
    PolygonAnnotation,
    SegmentationAnnotation,
)
from nucleus.async_job import AsyncJob, JobError
from nucleus.constants import (
    ANNOTATIONS_KEY,
    BOX_TYPE,
    CATEGORY_TYPE,
    ITEM_KEY,
    MULTICATEGORY_TYPE,
    POLYGON_TYPE,
    SEGMENTATION_TYPE,
)
from nucleus.errors import NucleusAPIError
from nucleus.scene import LidarScene, VideoScene

from .helpers import (
    DATASET_WITH_EMBEDDINGS,
    LOCAL_FILENAME,
    TEST_BOX_ANNOTATIONS,
    TEST_CATEGORY_ANNOTATIONS,
    TEST_DATASET_NAME,
    TEST_IMG_URLS,
    TEST_LIDAR_SCENES,
    TEST_LOCAL_TESTDIR,
    TEST_MULTICATEGORY_ANNOTATIONS,
    TEST_POLYGON_ANNOTATIONS,
    TEST_SEGMENTATION_ANNOTATIONS,
    TEST_VIDEO_SCENES,
    assert_partial_equality,
    reference_id_from_url,
    unique_name,
    wait_for_job,
)


@pytest.fixture()
def dataset(CLIENT, cleanup):
    ds = cleanup.dataset(
        CLIENT.create_dataset(unique_name(TEST_DATASET_NAME), is_scene=False)
    )

    ds.add_taxonomy(
        "[Pytest] Category Taxonomy 1",
        "category",
        [f"[Pytest] Category Label ${i}" for i in range((len(TEST_IMG_URLS)))],
    )

    ds.add_taxonomy(
        "[Pytest] MultiCategory Taxonomy 1",
        "multicategory",
        [
            f"[Pytest] MultiCategory Label ${i}"
            for i in range((len(TEST_IMG_URLS) + 1))
        ],
    )

    yield ds


@pytest.fixture()
def dataset_scene(CLIENT, cleanup):
    ds = cleanup.dataset(
        CLIENT.create_dataset(unique_name(TEST_DATASET_NAME), is_scene=True)
    )
    yield ds


def make_dataset_items():
    ds_items_with_metadata = []
    for i, url in enumerate(TEST_IMG_URLS):
        ds_items_with_metadata.append(
            DatasetItem(
                image_location=url,
                reference_id=reference_id_from_url(url),
                metadata={
                    "made_with_pytest": True,
                    "example_int": i,
                    "example_str": "hello",
                    "example_float": 0.5,
                    "example_dict": {
                        "nested": True,
                    },
                    "example_list": ["hello", i, False],
                },
            )
        )
    return ds_items_with_metadata


def make_scenes():
    return [VideoScene.from_json(s) for s in TEST_VIDEO_SCENES["scenes"]]


def test_dataset_create_and_delete_no_scene(CLIENT, cleanup):
    # Creation
    name = unique_name(TEST_DATASET_NAME)
    ds = cleanup.dataset(CLIENT.create_dataset(name))
    assert isinstance(ds, Dataset)
    assert ds.name == name
    assert not ds.is_scene
    assert ds.model_runs == []
    assert ds.slices == []
    assert ds.size == 0
    assert ds.items == []

    # Deletion
    cleanup.forget(ds)
    response = CLIENT.delete_dataset(ds.id)
    assert response == {"message": "Beginning dataset deletion..."}


def test_dataset_create_and_delete_scene(CLIENT, cleanup):
    # Creation
    name = unique_name(TEST_DATASET_NAME)
    ds = cleanup.dataset(CLIENT.create_dataset(name=name, is_scene=True))
    assert isinstance(ds, Dataset)
    assert ds.name == name
    assert ds.is_scene
    assert ds.model_runs == []
    assert ds.slices == []
    assert ds.size == 0
    assert ds.items == []

    # Deletion
    cleanup.forget(ds)
    response = CLIENT.delete_dataset(ds.id)
    assert response == {"message": "Beginning dataset deletion..."}


def test_dataset_update_metadata_local(dataset):
    job = dataset.append(
        [
            DatasetItem(
                image_location=LOCAL_FILENAME,
                metadata={"snake_field": 0},
                reference_id="test_image",
            )
        ]
    )
    wait_for_job(job)
    wait_for_job(
        dataset.update_item_metadata({"test_image": {"snake_field": 1}})
    )
    resulting_item = dataset.iloc(0)["item"]
    print(resulting_item)
    assert resulting_item.metadata["snake_field"] == 1


def test_dataset_update_metadata(dataset):
    job = dataset.append(
        [
            DatasetItem(
                image_location=TEST_IMG_URLS[0],
                metadata={"snake_field": 0},
                reference_id="test_image",
            )
        ]
    )
    wait_for_job(job)
    wait_for_job(
        dataset.update_item_metadata({"test_image": {"snake_field": 1}})
    )
    resulting_item = dataset.iloc(0)["item"]
    print(resulting_item)
    assert resulting_item.metadata["snake_field"] == 1


def test_dataset_append(dataset):
    # Plain image upload
    ds_items_plain = []
    for i, url in enumerate(TEST_IMG_URLS):
        ds_items_plain.append(
            DatasetItem(
                image_location=url,
                reference_id=url.split("/")[-1] + "_plain",
            )
        )

    job = dataset.append(ds_items_plain)
    assert isinstance(job, AsyncJob)
    wait_for_job(job)
    status = job.status()
    assert status["status"] == "Completed"

    # With reference ids and metadata:
    job = dataset.append(make_dataset_items())
    assert isinstance(job, AsyncJob)
    wait_for_job(job)
    assert job.status()["status"] == "Completed"


def test_scene_dataset_append(dataset_scene):
    # Plain image upload
    ds_items_plain = []
    for i, url in enumerate(TEST_IMG_URLS):
        ds_items_plain.append(
            DatasetItem(
                image_location=url,
                reference_id=url.split("/")[-1] + "_plain",
            )
        )

    with pytest.raises(Exception):
        dataset_scene.append(ds_items_plain)


def test_dataset_name_access(CLIENT, dataset):
    assert dataset.name.startswith(TEST_DATASET_NAME)


def test_dataset_size_access(CLIENT, dataset):
    assert dataset.size == 0
    items = make_dataset_items()
    job = dataset.append(items)
    wait_for_job(job)
    assert dataset.size == len(items)


def test_dataset_model_runs_access(CLIENT, dataset):
    # TODO: Change to Models
    assert len(dataset.model_runs) == 0


def test_dataset_slices(CLIENT, dataset):
    assert len(dataset.slices) == 0
    items = make_dataset_items()
    job = dataset.append(items)
    wait_for_job(job)
    dataset.create_slice(
        unique_name("test_slice"), [item.reference_id for item in items]
    )
    slices = dataset.slices
    assert len(slices) == 1
    # TODO(gunnar): Test slice items -> Split up info!


def test_dataset_tags(CLIENT, dataset):
    # Fresh dataset should have no tags
    assert dataset.get_tags() == []

    # Add tags
    updated = dataset.add_tags(["Labeled by: Scale", "production"])
    assert "Labeled by: Scale" in updated
    assert "production" in updated

    # Info should include tags
    info = dataset.info()
    assert "Labeled by: Scale" in info.tags
    assert "production" in info.tags

    # Adding duplicate tags is idempotent
    updated2 = dataset.add_tags(["production", "v2"])
    assert "production" in updated2
    assert "v2" in updated2

    # Remove tags
    dataset.remove_tags(["production"])
    time.sleep(2)
    remaining = dataset.get_tags()
    assert "production" not in remaining
    assert "Labeled by: Scale" in remaining

    # Removing non-existent tags is idempotent
    dataset.remove_tags(["nonexistent"])
    time.sleep(2)
    assert sorted(dataset.get_tags()) == sorted(remaining)

    # String argument should raise TypeError
    with pytest.raises(TypeError):
        dataset.add_tags("not a list")
    with pytest.raises(TypeError):
        dataset.remove_tags("not a list")


def test_dataset_append_local(CLIENT, dataset):
    ds_items_local_error = [
        DatasetItem(
            image_location=LOCAL_FILENAME,
            metadata={"test": math.nan},
            reference_id="bad",
        )
    ]
    with pytest.raises(ValueError) as e:
        dataset.append(ds_items_local_error)
        assert "Out of range float values are not JSON compliant" in str(
            e.value
        )

    num_local_items_to_test = 3
    ds_items_local = [
        DatasetItem(
            image_location=LOCAL_FILENAME,
            metadata={"test": 0},
            reference_id=LOCAL_FILENAME.split("/")[-1] + str(i),
        )
        for i in range(num_local_items_to_test)
    ]

    job = dataset.append(ds_items_local)
    assert isinstance(job, AsyncJob)
    wait_for_job(job)
    assert job.status()["status"] == "Completed"


@pytest.mark.integration
def test_dataset_append_async(dataset: Dataset):
    job = dataset.append(make_dataset_items())
    wait_for_job(job)
    status = job.status()
    # Pinning specific step counts couples this test to the backend pipeline
    # shape (the upload job is planned with N steps, then dynamically
    # collapses to fewer once it knows how to short-circuit). Only check the
    # outcomes that the SDK contract guarantees.
    expected = {
        "job_id": job.job_id,
        "status": "Completed",
        "job_progress": "1.00",
    }
    assert_partial_equality(expected, status)
    assert status["completed_steps"] == status["total_steps"]


@pytest.mark.integration
def test_dataset_append_async_local(dataset: Dataset):
    """Async append with local files sends multipart to /append?async=1."""
    num_items = 3
    ds_items_local = [
        DatasetItem(
            image_location=LOCAL_FILENAME,
            metadata={"test": 0},
            reference_id=f"async_local_{i}",
        )
        for i in range(num_items)
    ]
    job = dataset.append(ds_items_local)
    assert isinstance(job, AsyncJob)
    wait_for_job(job)
    status = job.status()
    expected = {
        "job_id": job.job_id,
        "status": "Completed",
        "job_progress": "1.00",
    }
    assert_partial_equality(expected, status)


def test_dataset_append_rejects_mixed_local_and_remote(dataset: Dataset):
    """append() raises ValueError when mixing local and remote items."""
    items = [
        DatasetItem(
            image_location=LOCAL_FILENAME,
            reference_id="local_item",
        ),
        DatasetItem(
            image_location=TEST_IMG_URLS[0],
            reference_id="remote_item",
        ),
    ]
    with pytest.raises(ValueError, match="Cannot mix local and remote"):
        dataset.append(items)


# TODO(Jean): Fix and remove skip, this is a flaky test
@pytest.mark.skip(reason="Flaky test")
def test_dataset_append_async_with_1_bad_url(dataset: Dataset):
    ds_items = make_dataset_items()
    ds_items[0].image_location = "https://looks.ok.but.is.not.accessible"
    job = dataset.append(ds_items)
    with pytest.raises(JobError):
        wait_for_job(job)
    status = job.status()
    status["message"]["PayloadUrl"] = ""
    print("STATUS: ")
    print(status)
    assert status["job_id"] == job.job_id
    assert status["status"] == "Errored"
    assert status["job_progress"] == "0.80"
    assert status["completed_steps"] == 4
    assert status["total_steps"] == 5
    # The error is fairly detailed and subject to change. What's important is we surface which URLs failed.
    assert '"https://looks.ok.but.is.not.accessible"' in str(job.errors())


def test_dataset_list_autotags(CLIENT, dataset):
    # Creation
    # List of Autotags should be empty
    autotag_response = CLIENT.list_autotags(dataset.id)
    assert autotag_response == []


def test_raises_error_for_duplicate():
    fake_dataset = Dataset("fake", NucleusClient("fake"))
    with pytest.raises(ValueError) as error:
        fake_dataset.append(
            [
                DatasetItem("fake", "duplicate"),
                DatasetItem("fake", "duplicate"),
            ]
        )
    assert (
        str(error.value)
        == "Duplicate reference IDs found among dataset_items:"
        " {'duplicate': 'Count: 2'}"
    )


@pytest.mark.skip(reason="Reads Elasticsearch, whose sync can lag by hours")
@pytest.mark.integration
def test_annotate_async(dataset: Dataset):
    wait_for_job(dataset.append(make_dataset_items()))
    semseg = SegmentationAnnotation.from_json(TEST_SEGMENTATION_ANNOTATIONS[0])
    polygon = PolygonAnnotation.from_json(TEST_POLYGON_ANNOTATIONS[0])
    bbox = BoxAnnotation(**TEST_BOX_ANNOTATIONS[0])
    category = CategoryAnnotation.from_json(TEST_CATEGORY_ANNOTATIONS[0])
    multicategory = MultiCategoryAnnotation.from_json(
        TEST_MULTICATEGORY_ANNOTATIONS[0]
    )

    job: AsyncJob = dataset.annotate(
        annotations=[semseg, polygon, bbox, category, multicategory],
        asynchronous=True,
    )
    wait_for_job(job)
    status = job.status()
    expected = {
        "job_id": job.job_id,
        "status": "Completed",
    }
    assert_partial_equality(expected, status)


@pytest.mark.skip(reason="Reads Elasticsearch, whose sync can lag by hours")
@pytest.mark.integration
def test_annotate_async_with_error(dataset: Dataset):
    wait_for_job(dataset.append(make_dataset_items()))
    semseg = SegmentationAnnotation.from_json(TEST_SEGMENTATION_ANNOTATIONS[0])
    polygon = PolygonAnnotation.from_json(TEST_POLYGON_ANNOTATIONS[0])
    category = CategoryAnnotation.from_json(TEST_CATEGORY_ANNOTATIONS[0])
    multicategory = MultiCategoryAnnotation.from_json(
        TEST_MULTICATEGORY_ANNOTATIONS[0]
    )
    bbox = BoxAnnotation(**TEST_BOX_ANNOTATIONS[0])
    bbox.reference_id = "fake_garbage"

    job: AsyncJob = dataset.annotate(
        annotations=[semseg, polygon, bbox, category, multicategory],
        asynchronous=True,
    )
    wait_for_job(job)
    status = job.status()
    expected = {
        "job_id": job.job_id,
        "status": "Completed",
    }
    assert_partial_equality(expected, status)

    assert "Item with id fake_garbage doesn" in str(job.errors())


def test_append_with_special_chars(dataset):
    url = TEST_IMG_URLS[0]
    ref_id = "test/reference/id"
    ds_items = [
        DatasetItem(
            image_location=url,
            reference_id=ref_id,
            metadata={"test": "metadata"},
        ),
    ]
    wait_for_job(dataset.append(ds_items))
    dataset.refloc(ref_id)


def test_append_and_export(dataset):
    # Dataset upload
    url = TEST_IMG_URLS[0]
    box_annotation = BoxAnnotation(**TEST_BOX_ANNOTATIONS[0])
    segmentation_annotation = SegmentationAnnotation.from_json(
        TEST_SEGMENTATION_ANNOTATIONS[0]
    )
    polygon_annotation = PolygonAnnotation.from_json(
        TEST_POLYGON_ANNOTATIONS[0]
    )
    category_annotation = CategoryAnnotation.from_json(
        TEST_CATEGORY_ANNOTATIONS[0]
    )
    multicategory_annotation = MultiCategoryAnnotation.from_json(
        TEST_MULTICATEGORY_ANNOTATIONS[0]
    )

    ds_items = [
        DatasetItem(
            image_location=url,
            reference_id=reference_id_from_url(url),
            metadata={"test": "metadata"},
        ),
    ]
    job = dataset.append(ds_items)
    assert isinstance(job, AsyncJob)
    wait_for_job(job)
    assert job.status()["status"] == "Completed"

    dataset.annotate(
        annotations=[
            box_annotation,
            polygon_annotation,
            segmentation_annotation,
            category_annotation,
            multicategory_annotation,
        ]
    )
    # We don't export everything on segmentation annotations in order to speed up export.

    def clear_fields(annotation):
        cleared_annotation = copy.deepcopy(annotation)
        cleared_annotation.metadata = {}
        return cleared_annotation

    def sort_labelmap(segmentation_annotation):
        segmentation_annotation.annotations = sorted(
            segmentation_annotation.annotations, key=lambda x: x.index
        )

    exported = dataset.items_and_annotations()
    assert exported[0][ITEM_KEY] == ds_items[0]
    assert exported[0][ANNOTATIONS_KEY][BOX_TYPE][0] == box_annotation
    assert sort_labelmap(
        exported[0][ANNOTATIONS_KEY][SEGMENTATION_TYPE]
    ) == sort_labelmap(clear_fields(segmentation_annotation))
    assert exported[0][ANNOTATIONS_KEY][POLYGON_TYPE][0] == polygon_annotation
    assert (
        exported[0][ANNOTATIONS_KEY][CATEGORY_TYPE][0] == category_annotation
    )
    exported[0][ANNOTATIONS_KEY][MULTICATEGORY_TYPE][0].labels = set(
        exported[0][ANNOTATIONS_KEY][MULTICATEGORY_TYPE][0].labels
    )
    multicategory_annotation.labels = set(multicategory_annotation.labels)
    assert (
        exported[0][ANNOTATIONS_KEY][MULTICATEGORY_TYPE][0]
        == multicategory_annotation
    )

    # test async export
    for row in dataset.items_and_annotation_generator():
        assert row[ITEM_KEY] == ds_items[0]
        assert row[ANNOTATIONS_KEY][BOX_TYPE][0] == box_annotation
        assert sort_labelmap(
            row[ANNOTATIONS_KEY][SEGMENTATION_TYPE]
        ) == sort_labelmap(clear_fields(segmentation_annotation))
        assert row[ANNOTATIONS_KEY][POLYGON_TYPE][0] == polygon_annotation
        assert row[ANNOTATIONS_KEY][CATEGORY_TYPE][0] == category_annotation
        row[ANNOTATIONS_KEY][MULTICATEGORY_TYPE][0].labels = set(
            row[ANNOTATIONS_KEY][MULTICATEGORY_TYPE][0].labels
        )
        multicategory_annotation.labels = set(multicategory_annotation.labels)
        assert (
            row[ANNOTATIONS_KEY][MULTICATEGORY_TYPE][0]
            == multicategory_annotation
        )


def test_dataset_item_metadata_update(dataset):
    items = make_dataset_items()
    wait_for_job(dataset.append(items))

    expected_metadata = {}
    new_metadata = {}
    for item in dataset.items:
        data = {"a_new_key": 123}
        new_metadata[item.reference_id] = data
        expected_metadata[item.reference_id] = {**item.metadata, **data}

    wait_for_job(dataset.update_item_metadata(new_metadata))
    actual_metadata = {
        item.reference_id: item.metadata for item in dataset.items
    }

    assert actual_metadata == expected_metadata


def test_dataset_item_metadata_replace(dataset):
    items = make_dataset_items()
    wait_for_job(dataset.append(items))

    new_metadata = {
        item.reference_id: {"a_new_key": 123} for item in dataset.items
    }
    new_metadata[items[0].reference_id] = {}

    wait_for_job(dataset.replace_item_metadata(new_metadata))
    actual_metadata = {
        item.reference_id: item.metadata or {} for item in dataset.items
    }

    assert actual_metadata == new_metadata


def test_dataset_item_iterator(dataset):
    items = make_dataset_items()
    wait_for_job(dataset.append(items))
    expected_items = {item.reference_id: item for item in dataset.items}
    actual_items = {
        item.reference_id: item
        for item in dataset.items_generator(page_size=1)
    }
    for key in expected_items:
        assert actual_items[key] == expected_items[key]


@pytest.mark.integration
def test_dataset_get_image_indexing_status(CLIENT):
    dataset = Dataset(DATASET_WITH_EMBEDDINGS, CLIENT)
    resp = dataset.get_image_indexing_status()
    print(resp)
    assert resp["embedding_count"] == 170
    assert resp["image_count"] == 170
    assert "object_count" not in resp


@pytest.mark.integration
def test_dataset_get_object_indexing_status(CLIENT):
    dataset = Dataset(DATASET_WITH_EMBEDDINGS, CLIENT)
    resp = dataset.get_object_indexing_status()
    assert resp["embedding_count"] == 422
    assert resp["object_count"] == 423
    assert "image_count" not in resp


@pytest.mark.skip(reason="Reads Elasticsearch, whose sync can lag by hours")
@pytest.mark.integration
def test_query(CLIENT):
    dataset = Dataset(DATASET_WITH_EMBEDDINGS, CLIENT)
    expected_items = {
        ia["item"].reference_id: ia["item"]
        for ia in dataset.items_and_annotations()
        if len(ia["annotations"]["box"]) > 6  # assume only box annotations
    }
    queried_items = [i for i in dataset.query_items("annotations.count > 6")]

    assert len(queried_items) == len(expected_items)
    for qi in queried_items:
        assert qi == expected_items[qi.reference_id]

    with pytest.raises(NucleusAPIError):
        for qi in dataset.query_items("annotations.count bad syntax"):
            print(qi)  # unreachable, just need to yield an item from generator


@pytest.mark.integration
def test_create_update_dataset_from_dir(CLIENT, cleanup):
    reference_ids = set()
    for file_type in ["png", "jpeg"]:
        pathname = os.path.join(TEST_LOCAL_TESTDIR, f"**/*.{file_type}")
        reference_ids.update(
            path.replace(TEST_LOCAL_TESTDIR + "/", "")
            for path in glob.glob(pathname=pathname, recursive=True)
        )
    # No file matches, so this creates the dataset without starting an upload.
    dataset = cleanup.dataset(
        CLIENT.create_dataset_from_dir(
            TEST_LOCAL_TESTDIR,
            dataset_name=unique_name(TEST_DATASET_NAME),
            allowed_file_types=tuple(["exe"]),
        )
    )
    assert dataset is not None
    dataset = cleanup.dataset(
        CLIENT.create_dataset(unique_name(TEST_DATASET_NAME))
    )
    wait_for_job(
        dataset.add_items_from_dir(
            dirname=TEST_LOCAL_TESTDIR, allowed_file_types=tuple(["png"])
        )
    )
    dataset_items = dataset.items
    assert len(dataset_items) == 1
    assert dataset_items[0].reference_id in reference_ids
    wait_for_job(
        dataset.add_items_from_dir(
            dirname=TEST_LOCAL_TESTDIR,
            allowed_file_types=tuple(["png", "jpeg"]),
        )
    )
    dataset_items = dataset.items
    assert len(dataset_items) == 2
    for dataset_item in dataset_items:
        assert dataset_item.reference_id in reference_ids
        reference_ids.remove(dataset_item.reference_id)


def test_create_dataset_from_dir_uploads_and_waits():
    client = NucleusClient(api_key="test")
    dataset = MagicMock()
    client.create_dataset = MagicMock(return_value=dataset)

    result = client.create_dataset_from_dir(  # hygiene: allow H2 mocked, creates nothing
        TEST_LOCAL_TESTDIR,
        dataset_name="from_dir",
        allowed_file_types=("png",),
    )

    assert result is dataset
    client.create_dataset.assert_called_once_with(
        name="from_dir", use_privacy_mode=False
    )
    dataset.add_items_from_dir.assert_called_once_with(
        existing_dirname=os.path.join(TEST_LOCAL_TESTDIR, ""),
        privacy_mode_proxy="",
        allowed_file_types=("png",),
        skip_size_warning=False,
    )
    job = dataset.add_items_from_dir.return_value
    job.sleep_until_complete.assert_called_once_with()


@pytest.mark.skip(reason="Reads Elasticsearch, whose sync can lag by hours")
@pytest.mark.integration
def test_dataset_export_class_labels(dataset):
    wait_for_job(dataset.append(make_dataset_items()))
    # Create box annotation from the test data
    box_annotation = BoxAnnotation(**TEST_BOX_ANNOTATIONS[0])
    dataset.annotate(annotations=[box_annotation])

    # Wait annotations to be uploaded (takes a while)
    import time

    time.sleep(40)
    class_labels = dataset.export_class_labels()
    # Compare against just the label from the test annotation
    assert class_labels == [box_annotation.label]
