"""Unit tests for upload update= refusal and the metadata methods (no live API)."""

from unittest.mock import MagicMock

import pytest

import nucleus.dataset as dataset_module
from nucleus import AsyncJob, DatasetItem, NucleusClient
from nucleus.constants import (
    JOB_CREATION_TIME_KEY,
    JOB_ID_KEY,
    JOB_LAST_KNOWN_STATUS_KEY,
    JOB_TYPE_KEY,
    REQUEST_ID_KEY,
)
from nucleus.dataset import Dataset

JOB_JSON = {
    JOB_ID_KEY: "job_1",
    JOB_LAST_KNOWN_STATUS_KEY: "Running",
    JOB_TYPE_KEY: "metadataUpdate",
    JOB_CREATION_TIME_KEY: "2026-12-10",
}
REMOTE_ITEM = DatasetItem(
    image_location="s3://bucket/a.jpg", reference_id="a", metadata={}
)


@pytest.fixture
def dataset():
    client = NucleusClient(api_key="test")
    client.make_request = MagicMock(return_value=JOB_JSON)
    return Dataset("ds_1", client, is_scene=False, use_privacy_mode=False)


def test_append_refuses_update_true(dataset):
    with pytest.raises(ValueError, match="replace_item_metadata"):
        dataset.append([REMOTE_ITEM], update=True)
    dataset._client.make_request.assert_not_called()


def test_append_update_false_warns_and_sends_no_update(dataset, monkeypatch):
    monkeypatch.setattr(
        dataset_module,
        "serialize_and_write_to_presigned_url",
        MagicMock(return_value="req_1"),
    )
    with pytest.warns(DeprecationWarning, match="'update'"):
        dataset.append([REMOTE_ITEM], update=False)
    dataset._client.make_request.assert_called_once_with(
        payload={REQUEST_ID_KEY: "req_1"},
        route="dataset/ds_1/append?async=1",
    )


def test_add_items_from_dir_refuses_update_items_before_crawling(dataset):
    with pytest.raises(ValueError, match="replace_item_metadata"):
        dataset.add_items_from_dir(
            dirname="/does/not/exist", update_items=True
        )


@pytest.mark.parametrize(
    "method, level, mode",
    [
        ("update_item_metadata", "item", "merge"),
        ("update_scene_metadata", "scene", "merge"),
        ("replace_item_metadata", "item", "replace"),
        ("replace_scene_metadata", "scene", "replace"),
    ],
)
def test_metadata_methods_start_a_job(dataset, method, level, mode):
    job = getattr(dataset, method)({"ref_1": {"key": "value"}})

    assert isinstance(job, AsyncJob)
    assert job.job_id == "job_1"
    dataset._client.make_request.assert_called_once_with(
        payload={
            "metadata": [
                {"reference_id": "ref_1", "metadata": {"key": "value"}}
            ],
            "level": level,
            "mode": mode,
        },
        route="dataset/ds_1/metadata?async=1",
    )


def test_update_metadata_ignores_asynchronous_with_a_warning(dataset):
    with pytest.warns(DeprecationWarning, match="'asynchronous'"):
        job = dataset.update_item_metadata(
            {"ref_1": {"key": "value"}}, asynchronous=False
        )
    assert isinstance(job, AsyncJob)
    assert dataset._client.make_request.call_args.kwargs["route"].endswith(
        "?async=1"
    )


def test_metadata_request_errors_raise(dataset):
    dataset._client.make_request.side_effect = RuntimeError("400 Bad Request")
    with pytest.raises(RuntimeError, match="400"):
        dataset.replace_scene_metadata({"ref_1": {}})
