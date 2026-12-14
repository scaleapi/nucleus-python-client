# Test hygiene

CI runs the suite in 6 parallel containers, and concurrent PR builds share one live Nucleus account. Every test must
be safe to run next to any other test, in any order.

`scripts/check_test_hygiene.py` enforces rules 1–4 and 6 in CI and pre-commit. A line can opt out of one rule with a trailing
`# hygiene: allow H<n> <reason>`; use it only when the rule cannot apply, and say why.

1. **Unique names (H1).** Name every dataset, model, slice and scenario test with `unique_name(prefix)` from
   `tests/helpers.py`. Fixed names collide across parallel runs. Assert on the name you generated, not the prefix.
2. **Delete what you create, and nothing else (H2).** Pass every `create_dataset`, `create_dataset_from_dir`,
   `create_model` and `create_scenario_test` result straight to the `cleanup` fixture (`module_cleanup` in
   module-scoped fixtures): `ds = cleanup.dataset(CLIENT.create_dataset(unique_name(TEST_DATASET_NAME)))`. It deletes
   the resources at teardown, newest first, even when the test fails. Deleting a dataset deletes its items, slices,
   annotations, taxonomies and indexes. Never list and delete resources a test did not create. A test whose subject is
   the delete itself calls `cleanup.forget(resource)` before deleting.
3. **Bounded waits (H3).** Wait on jobs with `wait_for_job(job)` (15-minute default timeout), never
   `job.sleep_until_complete()`, which polls forever.
4. **No environment leaks (H4).** Set environment variables with pytest's `monkeypatch.setenv`, never by writing to
   `os.environ`.
5. **No order dependence.** A test must pass alone and after any other test. Share state only through fixtures; a
   module-scoped fixture's resource must not be mutated by the tests that use it, or must be function-scoped instead.
6. **Shared reference data is read-only (H5).** `DATASET_WITH_EMBEDDINGS` and the other fixed `ds_`/`slc_`/`tag_` IDs
   hold data the API cannot create (embeddings, autotags). Tests may read them; never append to, update, index or
   delete them. The external eval function `EVAL_FUNCTION_NAME` is also shared, because the API cannot delete eval
   functions: get it with `get_or_create_external_eval_function`.
7. **Unit tests stay offline.** Tests of payload shaping and client logic use a mocked client or `monkeypatch`, not the
   live API.
