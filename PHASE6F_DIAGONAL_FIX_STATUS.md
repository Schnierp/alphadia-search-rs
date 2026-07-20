# Phase 6F — Diagonal-PASEF isolation-window fix: status as of 2026-07-20

## What's done (verified, safe to trust)

1. **Root cause + fix already existed** in a sibling repo/branch:
   `alphadia-search-rs-ladder` @ `feat/rust-fix-ladder-1.1.1`, commit
   `6d4561b` ("fix: DIADataBuilder resolves diagonal-PASEF isolation windows
   per scan, not per subcycle"). Root-cause writeup:
   `alphadia-search-rs-ladder/PHASE6E_ISOLATION_WINDOW_COLLAPSE.md`.

2. **Discovered the fix was NOT deployed** to the environment actually in
   use: the `alphadia` conda env's editable-installed `alphadia_search_rs`
   package points at **this repo** (`alphadia-search-rs`), branch
   `feat/rust-fix` (HEAD `83098c1`) — a branch that had diverged from
   `alphadia-search-rs-ladder` and did **not** contain the `6d4561b` fix.
   Confirmed empirically: the new regression test
   `alphadia-ladder/tests/unit_tests/workflow/peptidecentric/ng/test_tims_to_ng.py::test_diagonal_pasef_preserves_both_windows`
   failed against the pre-fix wheel (`num_observations == 2`, expected `3`).

3. **Cherry-picked the fix onto a new local+remote branch in this repo**:
   - Branch: `fix/diagonal-pasef-isolation-windows`, based on `feat/rust-fix`.
   - Commit: `913619f` (local SHA; see `git log` on that branch — cherry-pick
     of `6d4561b`, with the `src/parity_harness/mod.rs` piece of that commit
     dropped, since `parity_harness` was already removed from `feat/rust-fix`
     in unrelated cleanup and isn't referenced from `lib.rs`).
   - **Already pushed to origin**: `origin/fix/diagonal-pasef-isolation-windows`
     exists on `https://github.com/Schnierp/alphadia-search-rs.git`.

4. **Rebuilt and reinstalled** into the shared `alphadia` conda env via
   `maturin develop --release` (from this repo, on the
   `fix/diagonal-pasef-isolation-windows` branch). This env is currently
   running the FIXED wheel.

5. **Verified**:
   - `test_diagonal_pasef_preserves_both_windows` now **passes**.
   - Full `alphadia-ladder` `tests/unit_tests/` suite: **283 passed, 1
     skipped**, 1 pre-existing unrelated failure
     (`test_fdr_manager_fit_predict` — `ModuleNotFoundError: No module named
     'cloudpickle'`, not caused by this change).
   - `cargo build --release` on this repo's fix branch: clean (1 harmless
     unrelated dead-code warning).
   - `cargo test` does **NOT** currently compile on this branch — pre-existing,
     unrelated: `src/candidate/tests.rs` has an arg-count drift against
     `CandidateFeature::new` (confirmed present BEFORE this cherry-pick too,
     via `git stash`). Not introduced or fixed by this work — needs its own
     fix separately if Rust-level `cargo test` is wanted to run clean.

## What's NOT done yet — pick up here tomorrow

1. **`feat/rust-fix` itself was never pushed to `origin`** on this repo
   (`alphadia-search-rs`) — it only exists locally. `git push origin
   feat/rust-fix` was attempted repeatedly and blocked by a tool
   safety-classifier outage ("lilly-code-optimized is temporarily
   unavailable"), not a git/auth problem. **First step tomorrow: retry
   `git push origin feat/rust-fix`.**

2. **No PR opened yet.** `gh pr create --draft --base feat/rust-fix --head
   fix/diagonal-pasef-isolation-windows` was attempted and failed with "No
   commits between feat/rust-fix and fix/diagonal-pasef-isolation-windows"
   — because GitHub didn't have `feat/rust-fix` yet (see #1). Once
   `feat/rust-fix` is pushed, retry the PR create. Suggested title/body are
   already drafted (see command history around 2026-07-20 in this job) —
   summary: cherry-picks `6d4561b`, explains the divergence, lists
   verification results above.

3. **Original `alphadia-ladder` diff is still uncommitted** (this is a
   *different* repo from this one):
   - `alphadia/workflow/peptidecentric/ng/ng_mapper.py` — comment block I
     added earlier claiming the Rust builder "now resolves the TRUE per-scan
     window" — this claim is **now true** given the work above, but was
     stale/aspirational when written. Re-verify wording once the PR above is
     actually merged/landed, not just committed to a feature branch.
   - `tests/unit_tests/workflow/peptidecentric/ng/test_tims_to_ng.py` — the
     new `diagonal_pasef_tims` fixture + `test_diagonal_pasef_preserves_both_windows`
     test (this is the test used for verification above). **Not yet
     committed** in `alphadia-ladder` — still a working-tree diff on branch
     `feat/alphadia-scale-ladder`.
   - Recommend: commit these once the Rust PR (#2 above) is at least open,
     referencing it, so the two repos' history tells a coherent story.

## Key facts to remember

- Two DIFFERENT clones of `alphadia-search-rs` exist locally:
  `/home/l003703/ffpe-seek/alphadia-search-rs` (branch `feat/rust-fix`,
  THIS is what's installed in the `alphadia` conda env) and
  `/home/l003703/ffpe-seek/alphadia-search-rs-ladder` (branch
  `feat/rust-fix-ladder-1.1.1`, NOT installed anywhere, but has the original
  fix commit `6d4561b` and the `PHASE6E_ISOLATION_WINDOW_COLLAPSE.md` writeup).
- Don't confuse `alphadia-ladder` (the Python `alphadia` repo, branch
  `feat/alphadia-scale-ladder`) with `alphadia-search-rs`/
  `alphadia-search-rs-ladder` (the Rust backend repos) — three separate git
  repos involved in this thread of work.
