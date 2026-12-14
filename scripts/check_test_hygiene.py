"""Blocks test patterns that leak or collide on the shared live Nucleus account.

CI runs the suite in parallel containers against one account, so every test must
own uniquely named resources, delete them, and bound its waits. See
tests/AGENTS.md.

A line can opt out of one rule with a trailing `# hygiene: allow H<n> <reason>`.
"""

import ast
import os
import re
import sys
from pathlib import Path
from typing import Iterator, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent

NAMED_CREATES = {
    "create_dataset": ("name", "dataset_name"),
    "create_model": ("name",),
    "create_slice": ("name",),
    "create_scenario_test": ("name",),
}
OWNED_CREATES = {
    "create_dataset": "dataset",
    "create_dataset_from_dir": "dataset",
    "create_model": "model",
    "create_scenario_test": "scenario_test",
}
ALLOW = re.compile(r"#\s*hygiene:\s*allow\s+(H\d)\s+\S")
REFERENCE_NAMES = {"DATASET_WITH_EMBEDDINGS"}
REFERENCE_ID = re.compile(r"^(ds|slc|tag)_[a-z0-9]{20}$")
REFERENCE_GETTERS = {
    "Dataset": "dataset_id",
    "get_dataset": "dataset_id",
    "get_slice": "slice_id",
}
WRITE_PREFIXES = (
    "add_",
    "annotate",
    "append",
    "create_",
    "delete_",
    "remove_",
    "set_",
    "update_",
    "upload_",
    "upsert",
)


class Violation(NamedTuple):
    path: Path
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        path = os.path.relpath(self.path, ROOT)
        return f"{path}:{self.line}: {self.rule} {self.message}"


def method_name(call: ast.Call) -> Optional[str]:
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def name_argument(call: ast.Call, keywords) -> Optional[ast.expr]:
    for keyword in call.keywords:
        if keyword.arg in keywords:
            return keyword.value
    return call.args[0] if call.args else None


def is_fixed_name(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    return isinstance(node, ast.Name) and node.id.isupper()


def is_owned(call: ast.Call, parents: dict) -> bool:
    parent = parents.get(call)
    if not isinstance(parent, ast.Call) or call not in parent.args:
        return False
    func = parent.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == OWNED_CREATES[method_name(call)]
        and isinstance(func.value, ast.Name)
        and func.value.id.endswith("cleanup")
    )


def is_reference_id(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id in REFERENCE_NAMES
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and bool(REFERENCE_ID.match(node.value))
    )


def is_reference_getter(node: ast.expr) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else method_name(node)
    if name not in REFERENCE_GETTERS:
        return False
    argument = name_argument(node, (REFERENCE_GETTERS[name],))
    return argument is not None and is_reference_id(argument)


def reference_variables(function: ast.AST) -> set:
    return {
        target.id
        for node in ast.walk(function)
        if isinstance(node, ast.Assign) and is_reference_getter(node.value)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def writes_reference_data(call: ast.Call, variables: set) -> bool:
    name = method_name(call)
    if name is None or not name.startswith(WRITE_PREFIXES):
        return False
    receiver = call.func.value  # type: ignore[attr-defined]
    if is_reference_getter(receiver):
        return True
    if isinstance(receiver, ast.Name) and receiver.id in variables:
        return True
    return any(is_reference_id(arg) for arg in call.args)


def is_environ(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def check_file(path: Path) -> Iterator[Violation]:
    source = path.read_text()
    lines = source.splitlines()
    tree = ast.parse(source, filename=str(path))
    parents = {
        child: node
        for node in ast.walk(tree)
        for child in ast.iter_child_nodes(node)
    }

    def report(node: ast.AST, rule: str, message: str):
        line = lines[node.lineno - 1]
        match = ALLOW.search(line)
        if not (match and match.group(1) == rule):
            yield Violation(path, node.lineno, rule, message)

    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        variables = reference_variables(function)
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and writes_reference_data(
                node, variables
            ):
                yield from report(
                    node,
                    "H5",
                    "shared reference data is read-only; create your own "
                    "dataset/slice instead",
                )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = method_name(node)
            if name in NAMED_CREATES:
                argument = name_argument(node, NAMED_CREATES[name])
                if argument is not None and is_fixed_name(argument):
                    yield from report(
                        node,
                        "H1",
                        f"{name}() with a fixed name collides across parallel runs; "
                        "use unique_name(...)",
                    )
            if name in OWNED_CREATES and not is_owned(node, parents):
                yield from report(
                    node,
                    "H2",
                    f"{name}() result must be passed straight to "
                    f"cleanup.{OWNED_CREATES[name]}(...) (or module_cleanup) "
                    "so the test deletes what it creates",
                )
            if name == "sleep_until_complete":
                yield from report(
                    node,
                    "H3",
                    "sleep_until_complete() never times out; use wait_for_job(job)",
                )
            if name in ("update", "setdefault", "pop") and (
                isinstance(node.func, ast.Attribute)
                and is_environ(node.func.value)
            ):
                yield from report(
                    node,
                    "H4",
                    "mutating os.environ leaks into other tests; use monkeypatch.setenv",
                )
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
            targets = (
                node.targets
                if isinstance(node, (ast.Assign, ast.Delete))
                else [node.target]
            )
            for target in targets:
                if isinstance(target, ast.Subscript) and is_environ(
                    target.value
                ):
                    yield from report(
                        node,
                        "H4",
                        "mutating os.environ leaks into other tests; use monkeypatch.setenv",
                    )


def test_files(paths: List[str]) -> List[Path]:
    if paths:
        return [Path(p).resolve() for p in paths if p.endswith(".py")]
    return sorted([ROOT / "conftest.py", *(ROOT / "tests").rglob("*.py")])


def main(argv: List[str]) -> int:
    violations = [v for path in test_files(argv) for v in check_file(path)]
    for violation in violations:
        print(violation)
    if violations:
        print(
            f"\n{len(violations)} test hygiene violation(s). "
            "See tests/AGENTS.md."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
