#!/usr/bin/env bash
set -u

if [[ -n "${HOME:-}" && -d "${HOME}/.cargo/bin" && ":${PATH}:" != *":${HOME}/.cargo/bin:"* ]]; then
  PATH="${HOME}/.cargo/bin:${PATH}"
fi
if [[ -d "/opt/homebrew/bin" && ":${PATH}:" != *":/opt/homebrew/bin:"* ]]; then
  PATH="/opt/homebrew/bin:${PATH}"
fi
export PATH

PASS=0
WARN=0
FAIL=0

record_pass() {
  PASS=$((PASS + 1))
  printf "[PASS] %s: %s\n" "$1" "$2"
}

record_warn() {
  WARN=$((WARN + 1))
  printf "[WARN] %s: %s\n" "$1" "$2"
}

record_fail() {
  FAIL=$((FAIL + 1))
  printf "[FAIL] %s: %s\n" "$1" "$2"
}

check_cmd() {
  local label="$1"
  shift
  local out
  if out="$("$@" 2>&1)"; then
    local line
    line="$(printf "%s\n" "$out" | head -n 1)"
    record_pass "$label" "${line:-ok}"
  else
    record_fail "$label" "command failed: $*"
  fi
}

check_cmd "rustc" rustc --version
check_cmd "cargo" cargo --version
check_cmd "cargo-clippy" cargo clippy --version
check_cmd "cargo-fmt" cargo fmt --version

PY_BIN="ml/.venv/bin/python"
if [[ -x "$PY_BIN" ]]; then
  py_ver="$("$PY_BIN" --version 2>&1 | head -n 1)"
  record_pass "python-venv" "$py_ver ($PY_BIN)"
  for mod in torch numpy yaml zstandard pyarrow maturin pytest; do
    if "$PY_BIN" -c "import ${mod}" >/dev/null 2>&1; then
      mod_ver="$("$PY_BIN" -c "import ${mod}; print(getattr(${mod}, '__version__', 'ok'))" 2>/dev/null || echo "ok")"
      record_pass "py-import:${mod}" "$mod_ver"
    else
      record_fail "py-import:${mod}" "missing module ${mod} in ${PY_BIN}"
    fi
  done
else
  record_fail "python-venv" "missing executable ${PY_BIN}"
fi

if [[ -d "assets/tracks" ]]; then
  track_count="$(find assets/tracks -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')"
  if [[ "$track_count" -eq 24 ]]; then
    record_pass "assets-tracks" "24 track JSON files found"
  else
    record_fail "assets-tracks" "expected 24 track JSON files, found ${track_count}"
  fi
else
  record_fail "assets-tracks" "directory assets/tracks missing"
fi

if [[ -f "assets/calendar.json" ]]; then
  record_pass "assets-calendar" "assets/calendar.json present"
else
  record_fail "assets-calendar" "assets/calendar.json missing"
fi

if git check-ignore -q runs/sprint4_5/test.srr; then
  record_pass "gitignore-srr" "runs/sprint4_5/test.srr is ignored"
else
  record_fail "gitignore-srr" "runs/sprint4_5/test.srr is NOT ignored"
fi

KAGGLE_BIN="$(command -v kaggle 2>/dev/null || true)"
KAGGLE_JSON="${HOME:-}/.kaggle/kaggle.json"
if [[ -n "$KAGGLE_BIN" ]]; then
  if [[ -f "$KAGGLE_JSON" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
      perms="$(stat -f '%Lp' "$KAGGLE_JSON" 2>/dev/null || echo "unknown")"
    else
      perms="$(stat -c '%a' "$KAGGLE_JSON" 2>/dev/null || echo "unknown")"
    fi
    if [[ "$perms" == "600" ]]; then
      record_pass "kaggle-cli" "${KAGGLE_BIN} (kaggle.json perms 600)"
    else
      record_warn "kaggle-cli" "OPTIONAL/WARN: ${KAGGLE_JSON} perms=${perms} (expected 600)"
    fi
  else
    record_warn "kaggle-cli" "OPTIONAL/WARN: kaggle found (${KAGGLE_BIN}) but ${KAGGLE_JSON} missing"
  fi
else
  record_warn "kaggle-cli" "OPTIONAL/WARN: kaggle CLI not installed (optional for local mode)"
fi

echo ""
printf "PASS: %d | WARN: %d | FAIL: %d\n" "$PASS" "$WARN" "$FAIL"

if [[ "$FAIL" -gt 0 ]]; then
  exit 1
fi
exit 0
