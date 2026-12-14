import time

from click.testing import CliRunner

from cli.datasets import datasets, delete_dataset, list_datasets
from tests.helpers import unique_name


def test_invoke_dataset_outputs_list(module_scope_datasets):
    runner = CliRunner()
    result = runner.invoke(datasets)  # type: ignore
    assert result.exception is None
    for dataset in module_scope_datasets:
        assert dataset.id in result.output


def test_invoke_dataset_list(module_scope_datasets):
    runner = CliRunner()
    result = runner.invoke(list_datasets)  # type: ignore
    assert result.exception is None
    for dataset in module_scope_datasets:
        assert dataset.id in result.output


def test_invoke_dataset_delete(CLIENT, cleanup):
    dataset = cleanup.dataset(
        CLIENT.create_dataset(
            unique_name("[PyTest] To delete"), is_scene=False
        )
    )
    runner = CliRunner()
    # Rich folds table cells at the console width; keep ids on one line.
    wide = {"COLUMNS": "500"}
    listed = runner.invoke(list_datasets, env=wide)  # type:ignore
    assert listed.exit_code == 0, listed.output
    assert dataset.id in listed.output

    cleanup.forget(dataset)
    result = runner.invoke(delete_dataset, ["--id", str(dataset.id)], input="DELETE")  # type: ignore
    assert result.exception is None
    assert result.exit_code == 0

    # Deletion is eventually consistent -> poll until the dataset is gone
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        list_result = runner.invoke(list_datasets, env=wide)  # type:ignore
        assert list_result.exit_code == 0, list_result.output
        if dataset.id not in list_result.output:
            break
        time.sleep(2)
    assert dataset.id not in list_result.output


def test_invoke_dataset_delete_wrong_confirmation(module_scope_datasets):
    runner = CliRunner()
    dataset_to_not_delete = module_scope_datasets[0]
    result = runner.invoke(delete_dataset, ["--id", str(dataset_to_not_delete.id)], input="DEL")  # type: ignore
    assert result.exit_code != 0
    list_result = runner.invoke(list_datasets)  # type:ignore
    assert dataset_to_not_delete.id in list_result.output
