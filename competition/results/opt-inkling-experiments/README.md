# The opt-inkling experiments before the final kit run

The outputs of every experiment in the writeup's tables E1 to E9, in the order they ran, all on one H200 unless
noted. Raw profiler traces (about 60 MB each) and memory snapshots are left out; each profile keeps the profiler's
top-ops table and, from E5 on, our parsed summaries. The kit's launch logs are left out too: each kit launch keeps
its `measure.json` and `recording.json`. The final kit run is in `../opt-inkling-fe5adbe0/`.

| Folder | Table | What ran |
|---|---|---|
| `e1-base-profile/` | E1 | The base at 1k, 4k and 8k tokens, batch 1, three profiled steps each |
| `e2-first-fusions-preview/` | E2 | Fused norm and softcapped SwiGLU against the base: batch 1 (`p1`), larger batches (`p2`, `p3`), two repeats a side; `results.json` holds the losses and step times |
| `e3-first-kit-run/` | E3 | The first full kit comparison, gain 1.167 |
| `e4-fused-loss-preview/` | E4 | The fused loss at 8k, 16k and 32k, and its tests |
| `e5-profile-after-fused-loss/` | E5 | Profile at 8k; `trace_summary.txt` attributes `copy_` and fp32 matrix multiplies to their source |
| `e6-attention-residual-kernel-tests/` | E6 | The kernel's GPU tests (H100). The 2.6 to 4.1x micro-benchmark printed to the console and was not saved |
| `e7-attention-residual-preview/` | E7 | The attention-residual kernel at 8k, 16k, 1k batch 16 and 4k batch 5 |
| `e8-profile-after-attention-residual/` | E8 | Profiles at 1k and 8k; `copies-8192x1.txt` traces each copy to its source |
| `e9-message-gate/` | E9 | The message-gate kernel off (`gate0`) and on (`gate1`) at 1k and 8k, and its tests |
