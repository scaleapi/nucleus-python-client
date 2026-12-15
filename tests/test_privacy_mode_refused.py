"""Unit tests for the privacy-mode refusal (no live API)."""

from unittest.mock import MagicMock

import pytest

from nucleus import DatasetItem, NucleusClient, VideoScene
from nucleus.constants import DATASET_ID_KEY
from nucleus.dataset import Dataset

from .helpers import TEST_LOCAL_TESTDIR, unique_name

REMOTE_ITEM = DatasetItem(
    image_location="s3://bucket/a.jpg", reference_id="a", metadata={}
)


@pytest.fixture
def client():
    client = NucleusClient(api_key="test")
    client.make_request = MagicMock(return_value={DATASET_ID_KEY: "ds_1"})
    return client


def test_create_dataset_refuses_privacy_mode(client):
    with pytest.raises(
        ValueError, match="Privacy mode is no longer supported"
    ):
        client.create_dataset(  # hygiene: allow H2 raises before any request
            unique_name("privacy"), is_scene=False, use_privacy_mode=True
        )
    client.make_request.assert_not_called()


def test_create_dataset_privacy_mode_false_warns_and_is_not_sent(client):
    with pytest.warns(DeprecationWarning, match="'use_privacy_mode'"):
        dataset = (
            client.create_dataset(  # hygiene: allow H2 mocked, creates nothing
                unique_name("privacy"), is_scene=False, use_privacy_mode=False
            )
        )
    payload = client.make_request.call_args.args[0]
    assert "use_privacy_mode" not in payload
    assert dataset.use_privacy_mode is False


@pytest.mark.parametrize(
    "kwargs",
    [{"use_privacy_mode": True}, {"privacy_mode_proxy": "https://proxy"}],
)
def test_create_dataset_from_dir_refuses_privacy_mode(client, kwargs):
    with pytest.raises(
        ValueError, match="Privacy mode is no longer supported"
    ):
        client.create_dataset_from_dir(  # hygiene: allow H2 raises before any request
            TEST_LOCAL_TESTDIR, **kwargs
        )
    client.make_request.assert_not_called()


def test_add_items_from_dir_refuses_privacy_mode_proxy(client):
    dataset = Dataset("ds_1", client, is_scene=False, use_privacy_mode=False)
    with pytest.raises(
        ValueError, match="Privacy mode is no longer supported"
    ):
        dataset.add_items_from_dir(
            dirname="/does/not/exist", privacy_mode_proxy="https://proxy"
        )
    client.make_request.assert_not_called()


def test_append_refuses_privacy_mode_dataset(client):
    dataset = Dataset("ds_1", client, is_scene=False, use_privacy_mode=True)
    with pytest.raises(
        ValueError, match="Privacy mode is no longer supported"
    ):
        dataset.append([REMOTE_ITEM])
    client.make_request.assert_not_called()


def test_video_scene_refuses_privacy_mode():
    with pytest.raises(
        ValueError, match="Privacy mode is no longer supported"
    ):
        VideoScene("scene", frame_rate=1, use_privacy_mode=True)


def test_video_scene_privacy_mode_false_warns_and_is_not_sent():
    with pytest.warns(DeprecationWarning, match="'use_privacy_mode'"):
        scene = VideoScene(
            "scene", video_location="s3://bucket/v.mp4", use_privacy_mode=False
        )
    assert "upload_to_scale" not in scene.to_payload()
