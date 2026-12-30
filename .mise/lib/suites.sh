matching() {
  local listed
  listed=$(
    node_modules/.bin/vitest list \
      --config .vitepress/config/vitest.config.ts \
      --filesOnly \
      "$@" &&
      bun --bun vitest list \
        --config ../tests/scripts/vitest.config.ts \
        --filesOnly \
        "$@"
  ) || return
  [[ -n "$listed" || " $* " == *" --changed"* ]] || {
    echo "No test file in either suite matches: $*" >&2
    return 1
  }
}
