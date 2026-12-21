each_lockfile() {
  local scripts
  scripts=$(grep -lr '^# /// script$' .mise/tasks || [[ $? == 1 ]])
  "$@"
  [[ -n "$scripts" ]] || return 0
  while IFS= read -r script; do
    "$@" --script "$script"
  done <<< "$scripts"
}

release_age() {
  python -c 'import re, sys, tomllib; window = tomllib.load(sys.stdin.buffer)["tool"]["uv"]["exclude-newer"]; days = re.fullmatch(r"P(\d+)D", window) or sys.exit(f"[tool.uv] sets exclude-newer to {window!r}, which the lock tasks pass mise and Bun only when written as whole days, P<days>D"); print(86400 * int(days[1]))' < pyproject.toml
}
