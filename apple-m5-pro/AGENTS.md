# Apple M5 Pro — hardware-specific hazards

Read the repo-root `AGENTS.md` first.

- zsh does not word-split unquoted variables: `EXTRA="--spec-type x"; llama-server $EXTRA` passes one argument and fails with `invalid argument`. Use arrays or `${=EXTRA}`.
- Python `hash()` is salted per process; never use it to compare outputs across runs. Use SHA-256.
- Grammar/JSON-schema sampling roughly halves decode here too (14.6 -> 8.1 t/s single stream).
