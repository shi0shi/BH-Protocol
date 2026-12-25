# Speed and size: BHT vs Zstandard, both in C
```
python run_speed.py
```
## What makes it fair
- Same compiler, flags, machine, lines and history. One thread, no disk access while timing.
- Latest zstd (1.6.0) built from source, levels 1, 3, 9, 19, in three setups, with a dictionary trained on lines 1-1000 and zstd's smallest framing.
- BHT's sender and receiver each build their own memory.
- Every message is decoded and compared.
- Four logs BHT was **not** developed on (Zookeeper, Proxifier, HPC, Mac).
- A bulk row, where all lines are sent at once.

## What it still doesn't settle
- Only 2,000 lines per log, one computer, not a sensor chip.
- Log-specific compressors (such as CLP) are not included.
- BHT's memory number counts its model, not the coder's work arrays. zstd's dictionary bytes are not counted in sizes or memory.
- zstd settings could be tuned further (for example `--train-cover`). Suggestions welcome.
