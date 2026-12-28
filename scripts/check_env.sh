#!/usr/bin/env bash
set -u

# Tambahkan path standar rustup dan Homebrew agar terdeteksi di shell non-interaktif macOS.
if [[ -n "${HOME:-}" && -d "${HOME}/.cargo/bin" && ":${PATH}:" != *":${HOME}/.cargo/bin:"* ]]; then
  PATH="${HOME}/.cargo/bin:${PATH}"
fi
if [[ -d "/opt/homebrew/bin" && ":${PATH}:" != *":/opt/homebrew/bin:"* ]]; then
  PATH="/opt/homebrew/bin:${PATH}"
fi
export PATH

required_missing=0
deferred_missing=0

printf "%-10s %-22s %-8s %s\n" "Tool" "Phase" "Status" "Version / Path"
printf "%-10s %-22s %-8s %s\n" "----------" "----------------------" "--------" "----------------------------------------"

check_tool() {
  local name="$1"
  local phase="$2"
  local is_required="$3"
  local bin_path=""
  local version_line=""

  bin_path="$(command -v "$name" 2>/dev/null || true)"

  if [[ "$name" == "blender" && -z "$bin_path" && -x "/Applications/Blender.app/Contents/MacOS/Blender" ]]; then
    bin_path="/Applications/Blender.app/Contents/MacOS/Blender"
  fi

  if [[ -n "$bin_path" ]]; then
    if [[ "$name" == "ffmpeg" ]]; then
      version_line="$("$bin_path" -version 2>&1 | head -n 1)"
    else
      version_line="$("$bin_path" --version 2>&1 | head -n 1)"
    fi
    version_line="${version_line:-unknown}"
    printf "%-10s %-22s %-8s %s (%s)\n" "$name" "$phase" "OK" "$version_line" "$bin_path"
  else
    printf "%-10s %-22s %-8s %s\n" "$name" "$phase" "MISSING" "-"
    if [[ "$is_required" == "1" ]]; then
      required_missing=$((required_missing + 1))
    else
      deferred_missing=$((deferred_missing + 1))
    fi
  fi
}

check_tool "git"     "REQUIRED (Sprint 0-1)" "1"
check_tool "rustc"   "REQUIRED (Sprint 0-1)" "1"
check_tool "cargo"   "REQUIRED (Sprint 0-1)" "1"
check_tool "python3" "DEFERRED (Sprint 2-6)" "0"
check_tool "maturin" "DEFERRED (Sprint 2-6)" "0"
check_tool "blender" "DEFERRED (Sprint 2-6)" "0"
check_tool "ffmpeg"  "DEFERRED (Sprint 2-6)" "0"

echo ""
if [[ "$required_missing" -gt 0 ]]; then
  echo "ERROR: ${required_missing} tool REQUIRED (Sprint 0-1) belum terpasang. Lengkapi toolchain sebelum memulai Sprint 1." >&2
  exit 1
fi

if [[ "$deferred_missing" -gt 0 ]]; then
  echo "OK: Seluruh tool REQUIRED (Sprint 0-1) tersedia. ${deferred_missing} tool DEFERRED (Sprint 2-6) belum terpasang dan tidak memblokir Sprint 0-1."
else
  echo "OK: Seluruh tool REQUIRED dan DEFERRED tersedia."
fi

exit 0
