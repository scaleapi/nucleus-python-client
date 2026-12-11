# Greptile review rules

Apply each rule only to files matching one of its listed scope patterns. All patterns are relative to the repository
root. Review settings are in [config.json](config.json).

## Rules

### Test hygiene on the shared live account

Scope: `tests/**`, `conftest.py`, `**/conftest.py`

The suite runs in parallel containers against one live Nucleus account. Apply [tests/AGENTS.md](../tests/AGENTS.md).
`scripts/check_test_hygiene.py` already blocks fixed names, untracked creates, `sleep_until_complete()`,
`os.environ` writes and direct writes to reference IDs, so focus on what it cannot see:

- a `# hygiene: allow` pragma without a reason that justifies it;
- a resource created through a call the checker does not list (for example a new `create_*` method) that is not
  passed to `cleanup`/`module_cleanup` or otherwise deleted at teardown;
- code that lists and deletes resources the test did not create;
- writes to shared reference data the checker misses, such as through a helper function or a fixture;
- tests that depend on another test's state or on run order, including mutating a module-scoped fixture's resource;
- polling loops without a deadline;
- unit tests of client logic that call the live API instead of a mocked client.

Leave a blocking finding for leaks of live-account data, deletes of data the test did not create and writes to
shared reference data; keep the rest advisory.

### Hygiene checker coverage

Scope: `nucleus/**`

When a PR adds a public method that creates a server-side resource (dataset, model, slice, scenario test, benchmark,
index or similar), check that `NAMED_CREATES`/`OWNED_CREATES` in `scripts/check_test_hygiene.py` and the `Cleanup`
tracker in `tests/helpers.py` cover it, so tests that call it are held to the same rules.
