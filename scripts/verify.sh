#!/usr/bin/env bash
# Executable local-CI verification gate for deluair/hidalgo.
# Runs hygiene checks, Rust unit tests, Clippy (-D warnings), and Python tests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Ensure user-local Rust/uv toolchains are reachable in non-login shells.
[ -d "$HOME/.cargo/bin" ] && PATH="$HOME/.cargo/bin:$PATH"
[ -d "$HOME/.local/bin" ] && PATH="$HOME/.local/bin:$PATH"
export PATH

echo "==> [1/4] Repository hygiene & workflow cost guard"
if git ls-files --cached --others --exclude-standard | grep -q '^\.github/workflows/'; then
  if grep -rnE '^\s*(push|pull_request|schedule|merge_group):' .github/workflows/ 2>/dev/null; then
    echo "FAIL: billable automatic GitHub Actions trigger found in .github/workflows/" >&2
    exit 1
  fi
fi

# Scan tracked and untracked non-ignored files (excluding this script itself)
# for personal paths, personal emails, or secrets.
CHECK_FILES=()
while IFS= read -r f; do
  [ -f "$f" ] && [ "$f" != "scripts/verify.sh" ] && CHECK_FILES+=("$f")
done < <(git ls-files --cached --others --exclude-standard)

if [ ${#CHECK_FILES[@]} -gt 0 ]; then
  if grep -nE '(/Users/|/home/|@gmail\.com|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})' "${CHECK_FILES[@]}"; then
    echo "FAIL: hygiene violation (personal path, email, or secret pattern) in repository files" >&2
    exit 1
  fi
fi
echo "    hygiene: PASS"

echo "==> [2/4] Rust unit tests (cargo test --workspace)"
cargo test --workspace

echo "==> [3/4] Rust lints (cargo clippy --workspace --all-targets -- -D warnings)"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> [4/4] Python lint & test suite (pytest tests/)"
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/ruff" ]; then
  "$VIRTUAL_ENV/bin/ruff" check python/ tests/
elif [ -x "$ROOT/.venv/bin/ruff" ]; then
  "$ROOT/.venv/bin/ruff" check python/ tests/
elif command -v ruff >/dev/null 2>&1; then
  ruff check python/ tests/
fi
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/pytest" ]; then
  "$VIRTUAL_ENV/bin/pytest" tests/ -vv
elif [ -x "$ROOT/.venv/bin/pytest" ]; then
  "$ROOT/.venv/bin/pytest" tests/ -vv
elif command -v pytest >/dev/null 2>&1; then
  pytest tests/ -vv
else
  python3 -m pytest tests/ -vv
fi

echo "==> ALL GATES PASSED"
