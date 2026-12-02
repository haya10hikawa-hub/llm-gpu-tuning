# L40S (AWS g6e.xlarge) — hardware-specific hazards

Read the repo-root `AGENTS.md` first.

- **Only 4 vCPUs.** llama-server samples on one main thread. With a 262k vocab (Gemma 4) and grammar/JSON-schema constraints, that thread hits 100% before the GPU does. Check `top -H` before blaming the GPU.
- **Do not split one GPU into several llama-server processes to spread sampling.** Batching is lost; 3 servers x 2 slots was slower than 1 server x 4 slots (7.5 vs 10.3 items/min, `gemma-4-12b/results/grammar_server_split.csv`).
- **`-c` is the total context.** `n_ctx_slot = c / np`. A long prompt over the per-slot size fails with HTTP 400; catch it per request so one item does not stop a batch.
- **Run the client on the instance.** An SSH tunnel drop closes the HTTP connection and llama-server cancels in-flight generations; long (tens of thousands of tokens) generations were restarted twice this way.
- **`pkill -f llama-server` inside `ssh host '...'` kills the ssh shell itself** (the pattern matches its own command line). Use `pgrep -x llama-server`.
- Spot and on-demand g6e capacity in ap-northeast-1 was repeatedly unavailable; one stopped instance pinned to an AZ keeps the model, build and venv.
