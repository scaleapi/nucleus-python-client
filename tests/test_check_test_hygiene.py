import importlib.util
import textwrap
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "check_test_hygiene.py"
)
spec = importlib.util.spec_from_file_location("check_test_hygiene", SCRIPT)
assert spec and spec.loader
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

SLICE_ID = "slc_" + "a" * 20


def rules(tmp_path, body: str):
    path = tmp_path / "test_sample.py"
    source = "def test_sample(CLIENT, items):\n" + textwrap.indent(
        textwrap.dedent(body), "    "
    )
    path.write_text(source)
    return [violation.rule for violation in checker.check_file(path)]


@pytest.mark.parametrize(
    "body",
    [
        "CLIENT.get_dataset(DATASET_WITH_EMBEDDINGS).append(items)",
        "CLIENT.get_dataset(dataset_id=DATASET_WITH_EMBEDDINGS).append(items)",
        f"CLIENT.get_slice(slice_id='{SLICE_ID}').append(items)",
        "Dataset(dataset_id=DATASET_WITH_EMBEDDINGS, client=CLIENT).append(items)",
        """
        dataset = CLIENT.get_dataset(dataset_id=DATASET_WITH_EMBEDDINGS)
        dataset.append(items)
        """,
    ],
)
def test_h5_flags_writes_to_reference_data(tmp_path, body):
    assert rules(tmp_path, body) == ["H5"]


def test_h5_allows_reads_of_reference_data(tmp_path):
    body = "CLIENT.get_dataset(dataset_id=DATASET_WITH_EMBEDDINGS).items"
    assert rules(tmp_path, body) == []
