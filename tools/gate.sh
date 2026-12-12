#!/usr/bin/env bash
# One-command quality gate for Dabi Engine (extends the canonical
# commands in AGENTS.md "Commands" with the wasm + doc stages the
# lead has been running by hand for 10 rounds; AGENTS.md remains the
# source of truth, this script must not contradict it).
#
# Usage:
#   tools/gate.sh [--only LIST]
#   tools/gate.sh --self-test
#   tools/gate.sh --help
#
# Stages (always in this order; a failure never stops later stages):
#   fmt        cargo fmt --all -- --check
#   clippy     cargo clippy --workspace --all-targets --locked -- -D warnings
#   test       cargo test --workspace --locked [-- --test-threads N]
#              (flake-aware single retry, see below)
#   check      cargo check --workspace --locked
#   wasm-check cargo check -p dabi_runtime --target wasm32-unknown-unknown --locked
#   doc        RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
#
# The first four stages are exactly the AGENTS.md commands. wasm-check
# and doc extend them (the manual lead sequence). The AGENTS.md bench
# (`cargo bench -p dabi_ecs ...`) is intentionally NOT a gate stage:
# it is a manual perf probe, not a correctness gate.
#
# Exit code: 0 iff every RUN stage is PASS or PASS-WITH-RETRY (SKIPped
# stages never fail the gate); 1 if any stage is FAIL; 2 on usage error.
# Every stage always runs (unless SKIP/ONLY excludes it) and prints
# `[gate] <stage>: PASS|FAIL|PASS-WITH-RETRY|SKIP (<elapsed>s)`, followed
# by a summary table. This script deliberately does NOT use `set -e`:
# a gate that aborts on the first failure hides the remaining results.
#
# Environment knobs:
#   CARGO             cargo binary to use (default: cargo). A plain
#                     binary name/path; job parallelism is inherited
#                     from the standard CARGO_BUILD_JOBS env if set.
#   GATE_TEST_THREADS if set to a positive integer, passed to
#                     `cargo test` as `-- --test-threads N` (main run
#                     and the sprite retry alike). Unset = cargo
#                     default. A non-numeric value is warned about
#                     and ignored (never silently applied).
#   SKIP_DOC=1        skip the doc stage (loud SKIP line, not silent).
#   SKIP_WASM=1       skip the wasm-check stage (loud SKIP line).
#   ONLY=fmt,clippy   run only the listed stages (comma/space separated;
#                     `wasm` is an alias for `wasm-check`). Unlisted
#                     stages print SKIP (not in ONLY). An unknown stage
#                     name is a usage error (exit 2), never ignored.
#                     The --only CLI flag overrides this env var.
#   GATE_TIMEOUT=N    bound every cargo stage to N seconds via
#                     `timeout` when available (default: unbounded;
#                     full-workspace clippy/test legitimately take
#                     minutes, so set e.g. GATE_TIMEOUT=1800). A
#                     timeout kill is a loud FAIL, never a pass.
#
# Sprite GPU test flake (the ONLY retry in this script):
#   dabi_runtime --test sprite_anim GPU smoke tests intermittently die
#   with SIGSEGV under heavy parallel load (passes isolated and
#   sequential; see docs/research/sprite-gpu-test-flake.md). The
#   in-binary mitigation (one sequential merged GPU test) landed, but
#   cross-process load can still flake it. So: if (and only if) the
#   workspace test run fails AND its log proves a sprite-only failure
#   (every `error: test failed, to rerun pass ...` line names
#   `-p dabi_runtime --test sprite_anim`, no other FAILED results, no
#   doctest/compile failures), the gate reruns ONLY
#   `cargo test -p dabi_runtime --locked --test sprite_anim` once.
#   Retry passes  -> stage is PASS-WITH-RETRY: printed loudly, counted
#                    separately in the summary, overall exit still 0.
#   Retry fails, or ANY non-sprite failure is present -> stage FAIL.
#   Any non-sprite failure means NO retry at all: the retry can never
#   hide a real failure, and a deterministic sprite_anim assertion
#   failure still ends FAIL after the (doomed) retry.
#
# Wasm stage honesty: if the wasm32-unknown-unknown target is not
# installed (checked via `rustup target list --installed` when rustup
# is available), the stage is a loud FAIL with a remediation hint —
# not a silent skip — unless SKIP_WASM=1 was set explicitly.
#
# The log classifier (`classify_test_log`) is a pure function of a log
# file and is safe to exercise by sourcing this script:
#   source tools/gate.sh; classify_test_log <logfile>
# prints exactly one of: clean | sprite_only | other_fail.
# `--self-test` runs it against embedded fixture logs (clean,
# sprite-only SIGSEGV, unrelated failure, mixed sprite+other) and
# exits nonzero on any mismatch. No repo test files are involved.
#
# Idempotent: the script writes nothing into the tree (cargo writes
# target/ as usual); test logs live in mktemp files removed on exit.
set -uo pipefail

CARGO="${CARGO:-cargo}"

STAGE_ORDER=(fmt clippy test check wasm-check doc)

# Temp files created by main(), removed by the EXIT trap. Kept at top
# level (not function-local) so the trap still sees the list after
# main() has returned; `set -u` would otherwise make cleanup fail.
GATE_TMP_FILES=()
gate_cleanup() {
  if [ "${#GATE_TMP_FILES[@]}" -gt 0 ]; then
    rm -f "${GATE_TMP_FILES[@]}"
  fi
}

# log-line helper, mirroring the `build_web:` prefix style of
# tools/build_web.sh with this gate's `[gate]` prefix.
log() {
  echo "[gate] $*"
}

# classify_test_log <logfile> -> clean | sprite_only | other_fail
# Pure function of the log text (safe under `source`): no repo, cargo,
# or clock access. `sprite_only` requires positive proof: at least one
# sprite rerun line (or the sprite+SIGSEGV crash signature), every
# rerun line naming the runtime sprite_anim binary, no more FAILED
# results than sprite reruns, and no doctest/compile failure markers.
# Anything else that failed is `other_fail` (never retried); a log
# with no failure markers at all is `clean`.
classify_test_log() {
  local logfile="$1"
  if [ ! -f "$logfile" ]; then
    echo "other_fail"
    return 0
  fi
  local rerun_lines sprite_lines failed_results total_reruns sprite_count
  rerun_lines="$(grep -E 'error: test failed, to rerun pass' "$logfile" 2>/dev/null || true)"
  sprite_lines="$(printf '%s\n' "$rerun_lines" | grep -E -- '-p dabi_runtime --test sprite_anim' || true)"
  failed_results="$(grep -c 'test result: FAILED' "$logfile" 2>/dev/null || true)"
  failed_results="${failed_results:-0}"
  total_reruns="$(printf '%s\n' "$rerun_lines" | grep -c . || true)"
  total_reruns="${total_reruns:-0}"
  sprite_count="$(printf '%s\n' "$sprite_lines" | grep -c . || true)"
  sprite_count="${sprite_count:-0}"

  if [ "$total_reruns" -eq 0 ] && [ "$failed_results" -eq 0 ]; then
    # No cargo failure lines at all. A hard SIGSEGV kill may leave no
    # rerun line behind; the sprite-binary + signal signature is the
    # only other proof accepted for a retry.
    if grep -q 'sprite_anim' "$logfile" 2>/dev/null \
       && grep -qiE 'SIGSEGV|signal: 11|segmentation fault' "$logfile" 2>/dev/null; then
      echo "sprite_only"
    elif grep -qE 'could not compile|error: doctest failed' "$logfile" 2>/dev/null; then
      echo "other_fail"
    else
      echo "clean"
    fi
    return 0
  fi

  # Failures present: sprite-only iff every rerun line is the runtime
  # sprite_anim binary, FAILED results do not exceed the sprite rerun
  # count (a segfaulted binary may print no FAILED result line at all),
  # and no doctest failure is hiding alongside.
  if [ "$total_reruns" -ge 1 ] && [ "$sprite_count" -eq "$total_reruns" ] \
     && [ "$failed_results" -le "$sprite_count" ] \
     && ! grep -qE 'error: doctest failed|Doc-tests.*FAILED' "$logfile" 2>/dev/null; then
    echo "sprite_only"
  else
    echo "other_fail"
  fi
  return 0
}

# run_self_test: classify embedded fixture logs; exit 1 on any mismatch.
run_self_test() {
  local tmpdir pass=0 fail=0
  tmpdir="$(mktemp -d)" || { echo "[gate] self-test: mktemp failed" >&2; return 1; }

  cat > "$tmpdir/clean.log" <<'EOF'
     Running unittests src/lib.rs (target/debug/deps/dabi_core-abc123)
running 12 tests
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
     Running tests/sprite_anim.rs (target/debug/deps/sprite_anim-def456)
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.42s
   Doc-tests dabi_core
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s
EOF
  cat > "$tmpdir/sprite.log" <<'EOF'
     Running tests/sprite_anim.rs (target/debug/deps/sprite_anim-def456)
running 3 tests
error: test failed, to rerun pass `-p dabi_runtime --test sprite_anim`
  process didn't exit successfully: `/home/xz/Projects/Dabi engine/target/debug/deps/sprite_anim-def456` (signal: 11 (SIGSEGV): segmentation fault)
test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.31s
EOF
  cat > "$tmpdir/other.log" <<'EOF'
     Running unittests src/lib.rs (target/debug/deps/dabi_core-abc123)
running 12 tests
test tests::adds_numbers ... FAILED
failures:
    tests::adds_numbers
test result: FAILED. 11 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
error: test failed, to rerun pass `-p dabi_core --lib`
EOF
  cat > "$tmpdir/mixed.log" <<'EOF'
     Running tests/sprite_anim.rs (target/debug/deps/sprite_anim-def456)
running 3 tests
error: test failed, to rerun pass `-p dabi_runtime --test sprite_anim`
     Running unittests src/lib.rs (target/debug/deps/dabi_core-abc123)
running 12 tests
test result: FAILED. 11 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
error: test failed, to rerun pass `-p dabi_core --lib`
EOF

  check_fixture() {
    local name="$1" expected="$2" file="$3" got
    got="$(classify_test_log "$file")"
    if [ "$got" = "$expected" ]; then
      echo "[gate] self-test $name: expected=$expected got=$got PASS"
      pass=$((pass + 1))
    else
      echo "[gate] self-test $name: expected=$expected got=$got FAIL" >&2
      fail=$((fail + 1))
    fi
  }
  check_fixture clean clean "$tmpdir/clean.log"
  check_fixture sprite-only sprite_only "$tmpdir/sprite.log"
  check_fixture other-fail other_fail "$tmpdir/other.log"
  check_fixture mixed-sprite-and-other other_fail "$tmpdir/mixed.log"

  echo "[gate] self-test: $pass passed, $fail failed"
  rm -rf "$tmpdir"
  [ "$fail" -eq 0 ]
}

usage() {
  cat <<'EOF'
Usage:
  tools/gate.sh [--only LIST]      run the full gate (all stages)
  tools/gate.sh --self-test        test the test-log classifier only
  tools/gate.sh --help             this text

Stages, in order: fmt, clippy, test, check, wasm-check, doc.
The first four are the AGENTS.md canonical commands; wasm-check and
doc extend them. Every stage runs even if an earlier one fails; the
exit code is nonzero iff any run stage is FAIL (SKIP never fails).

Env knobs:
  CARGO=cargo          cargo binary (job parallelism via CARGO_BUILD_JOBS)
  GATE_TEST_THREADS=N  pass -- --test-threads N to cargo test
  SKIP_DOC=1           skip the doc stage (loud SKIP)
  SKIP_WASM=1          skip the wasm-check stage (loud SKIP)
  ONLY=fmt,clippy,...  run only these stages (`wasm` = wasm-check)
  GATE_TIMEOUT=N       bound each cargo stage to N seconds (default: none)

The test stage retries ONLY a proven sprite-only SIGSEGV flake
(dabi_runtime --test sprite_anim), once, and reports PASS-WITH-RETRY
loudly; any other failure is an immediate FAIL with no retry.
See the header of this script and docs/research/sprite-gpu-test-flake.md.
EOF
}

main() {
  local root
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  cd "$root" || { echo "[gate] ERROR: cannot cd to workspace root: $root" >&2; return 1; }

  # --- args ---
  local only="${ONLY:-}"
  while [ $# -gt 0 ]; do
    case "$1" in
      --self-test) run_self_test; return $? ;;
      --only) only="${2:?--only needs a stage list}"; shift ;;
      -h|--help) usage; return 0 ;;
      --) shift; break ;;
      *) echo "[gate] unknown argument: $1" >&2; usage >&2; return 2 ;;
    esac
    shift
  done
  if [ $# -gt 0 ]; then
    echo "[gate] unknown argument: $1" >&2; usage >&2; return 2
  fi

  # --- ONLY selection (validated loudly; unknown name = exit 2) ---
  declare -A only_set=()
  if [ -n "$only" ]; then
    local old_ifs="$IFS" s valid
    IFS=', '
    # Word-splitting of $only is intentional (comma/space separated list).
    # shellcheck disable=SC2086
    for s in $only; do
      [ -n "$s" ] || continue
      [ "$s" = "wasm" ] && s="wasm-check"
      valid=0
      local known
      for known in "${STAGE_ORDER[@]}"; do
        [ "$s" = "$known" ] && valid=1
      done
      if [ "$valid" -ne 1 ]; then
        echo "[gate] ERROR: unknown stage in ONLY: $s (valid: ${STAGE_ORDER[*]})" >&2
        IFS="$old_ifs"
        return 2
      fi
      only_set["$s"]=1
    done
    IFS="$old_ifs"
  fi
  stage_selected() {
    [ -z "$only" ] || [ -n "${only_set[$1]:-}" ]
  }

  # --- optional per-stage timeout (GATE_TIMEOUT seconds) ---
  local -a timeout_cmd=()
  if [ -n "${GATE_TIMEOUT:-}" ]; then
    case "$GATE_TIMEOUT" in
      *[!0-9]*|'') log "warning: GATE_TIMEOUT='$GATE_TIMEOUT' is not a positive integer; ignoring (no per-stage timeout)" ;;
      0) log "warning: GATE_TIMEOUT=0 disables the per-stage timeout" ;;
      *)
        if command -v timeout >/dev/null 2>&1; then
          timeout_cmd=(timeout "$GATE_TIMEOUT")
          log "per-stage timeout: ${GATE_TIMEOUT}s (via timeout)"
        else
          log "warning: GATE_TIMEOUT=$GATE_TIMEOUT set but 'timeout' not found on PATH; running unbounded"
        fi
        ;;
    esac
  fi

  # --- optional test threads (GATE_TEST_THREADS) ---
  local -a thread_flags=()
  if [ -n "${GATE_TEST_THREADS:-}" ]; then
    case "$GATE_TEST_THREADS" in
      *[!0-9]*|'') log "warning: GATE_TEST_THREADS='$GATE_TEST_THREADS' is not a positive integer; ignoring (cargo default threads)" ;;
      0) log "warning: GATE_TEST_THREADS=0 is not a positive integer; ignoring (cargo default threads)" ;;
      *) thread_flags=(-- --test-threads "$GATE_TEST_THREADS") ;;
    esac
  fi

  # --- result bookkeeping ---
  declare -A stage_status=() stage_elapsed=()
  local fail_count=0 pass_count=0 retry_count=0 skip_count=0
  record() {
    # record <stage> <STATUS> <elapsed-s>
    local stage="$1" status="$2" elapsed="$3"
    stage_status["$stage"]="$status"
    stage_elapsed["$stage"]="$elapsed"
    case "$status" in
      PASS) pass_count=$((pass_count + 1)) ;;
      PASS-WITH-RETRY) retry_count=$((retry_count + 1)) ;;
      FAIL) fail_count=$((fail_count + 1)) ;;
      SKIP) skip_count=$((skip_count + 1)) ;;
    esac
    echo "[gate] $stage: $status (${elapsed}s)"
  }
  skip_stage() {
    # skip_stage <stage> <reason>
    log "$1: skipping ($2)"
    record "$1" "SKIP" 0
  }

  # --- temp logs (removed on exit; idempotent across runs) ---
  trap gate_cleanup EXIT

  # run_simple <stage> <cmd...> : stream output, time it, record result.
  run_simple() {
    local stage="$1"; shift
    local start end status
    log "=== $stage: $*"
    start="$(date +%s)"
    if "${timeout_cmd[@]+"${timeout_cmd[@]}"}" "$@"; then
      status="PASS"
    else
      status="FAIL"
    fi
    end="$(date +%s)"
    record "$stage" "$status" $((end - start))
  }

  log "gate starting (cargo: $CARGO; stages: ${STAGE_ORDER[*]})"
  [ -n "$only" ] && log "ONLY=$only (unlisted stages will SKIP)"

  # ================= fmt =================
  if ! stage_selected fmt; then
    skip_stage fmt "not in ONLY=$only"
  else
    run_simple fmt "$CARGO" fmt --all -- --check
  fi

  # ================= clippy =================
  if ! stage_selected clippy; then
    skip_stage clippy "not in ONLY=$only"
  else
    run_simple clippy "$CARGO" clippy --workspace --all-targets --locked -- -D warnings
  fi

  # ================= test (flake-aware) =================
  if ! stage_selected test; then
    skip_stage test "not in ONLY=$only"
  else
    test_log="$(mktemp)" || { log "test: mktemp failed; cannot capture log for flake scan"; record test FAIL 0; test_log=""; }
    if [ -n "$test_log" ]; then
      GATE_TMP_FILES+=("$test_log")
      test_cmd=("$CARGO" test --workspace --locked)
      if [ "${#thread_flags[@]}" -gt 0 ]; then
        test_cmd+=("${thread_flags[@]}")
      fi
      log "=== test: ${test_cmd[*]}"
      test_start="$(date +%s)"
      "${timeout_cmd[@]+"${timeout_cmd[@]}"}" "${test_cmd[@]}" 2>&1 | tee "$test_log"
      test_status=${PIPESTATUS[0]}
      if [ "$test_status" -eq 0 ]; then
        test_end="$(date +%s)"
        record test PASS $((test_end - test_start))
      else
        verdict="$(classify_test_log "$test_log")"
        case "$verdict" in
          sprite_only)
            log "test: workspace run failed ($test_status); log matches the sprite_anim flake signature:"
            grep -E 'error: test failed, to rerun pass|SIGSEGV|signal: 11|segmentation fault' "$test_log" | sed 's/^/[gate] test:   /' || true
            log "test: no other failures present; rerunning ONLY 'cargo test -p dabi_runtime --locked --test sprite_anim' once (see script header honesty rules)"
            retry_log="$(mktemp)" && GATE_TMP_FILES+=("$retry_log")
            retry_cmd=("$CARGO" test -p dabi_runtime --locked --test sprite_anim)
            if [ "${#thread_flags[@]}" -gt 0 ]; then
              retry_cmd+=("${thread_flags[@]}")
            fi
            "${timeout_cmd[@]+"${timeout_cmd[@]}"}" "${retry_cmd[@]}" 2>&1 | tee "$retry_log"
            retry_status=${PIPESTATUS[0]}
            test_end="$(date +%s)"
            if [ "$retry_status" -eq 0 ]; then
              record test PASS-WITH-RETRY $((test_end - test_start))
            else
              log "test: sprite_anim retry also failed (exit $retry_status); stage is FAIL (flake retry never hides a second failure)"
              record test FAIL $((test_end - test_start))
            fi
            ;;
          clean)
            log "test: workspace run failed (exit $test_status) but log shows no failure markers (timeout kill or truncated log?); FAIL without retry"
            test_end="$(date +%s)"
            record test FAIL $((test_end - test_start))
            ;;
          *)
            log "test: workspace run failed (exit $test_status) with non-sprite failure(s); FAIL without retry (retry never hides real failures). Failing binaries:"
            grep -E 'error: test failed, to rerun pass' "$test_log" | sed 's/^/[gate] test:   /' || true
            test_end="$(date +%s)"
            record test FAIL $((test_end - test_start))
            ;;
        esac
      fi
    fi
  fi

  # ================= check =================
  if ! stage_selected check; then
    skip_stage check "not in ONLY=$only"
  else
    run_simple check "$CARGO" check --workspace --locked
  fi

  # ================= wasm-check =================
  if ! stage_selected wasm-check; then
    skip_stage wasm-check "not in ONLY=$only"
  elif [ "${SKIP_WASM:-}" = "1" ]; then
    skip_stage wasm-check "SKIP_WASM=1"
  else
    wasm_installed=""
    if command -v rustup >/dev/null 2>&1; then
      if rustup target list --installed 2>/dev/null | grep -qx 'wasm32-unknown-unknown'; then
        wasm_installed=1
      fi
    else
      log "wasm-check: rustup not found on PATH; attempting the cargo check anyway (cargo's own error will be the evidence)"
      wasm_installed=1
    fi
    if [ -z "$wasm_installed" ]; then
      log "wasm-check: wasm32-unknown-unknown target is NOT installed; counted as FAIL (gate honesty, not a silent skip)"
      log "wasm-check: remediation: rustup target add wasm32-unknown-unknown"
      record wasm-check FAIL 0
    else
      run_simple wasm-check "$CARGO" check -p dabi_runtime --target wasm32-unknown-unknown --locked
    fi
  fi

  # ================= doc =================
  if ! stage_selected doc; then
    skip_stage doc "not in ONLY=$only"
  elif [ "${SKIP_DOC:-}" = "1" ]; then
    skip_stage doc "SKIP_DOC=1"
  else
    log "=== doc: RUSTDOCFLAGS=\"-D warnings\" $CARGO doc --workspace --no-deps --locked"
    doc_start="$(date +%s)"
    if RUSTDOCFLAGS="-D warnings" "${timeout_cmd[@]+"${timeout_cmd[@]}"}" "$CARGO" doc --workspace --no-deps --locked; then
      doc_status="PASS"
    else
      doc_status="FAIL"
    fi
    doc_end="$(date +%s)"
    record doc "$doc_status" $((doc_end - doc_start))
  fi

  # ================= summary =================
  log "===== summary ====="
  local stage
  for stage in "${STAGE_ORDER[@]}"; do
    printf '[gate] %-12s %s (%ss)\n' "$stage" "${stage_status[$stage]:-SKIP}" "${stage_elapsed[$stage]:-0}"
  done
  if [ "$fail_count" -gt 0 ]; then
    log "result: FAIL ($fail_count failed, $pass_count passed, $retry_count passed-with-retry, $skip_count skipped)"
    return 1
  fi
  log "result: PASS ($pass_count passed, $retry_count passed-with-retry, $skip_count skipped)"
  return 0
}

# Execute only when run directly, so `source tools/gate.sh` exposes
# classify_test_log (and run_self_test) without running any stage.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  main "$@"
  exit $?
fi
