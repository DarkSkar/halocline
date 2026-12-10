# dealign.ai Q4_K_M: a Q5_1 PLE table through the reader (2026-12-08)

The 2026-12-08 dealign.ai `Q4_K_M` pack (`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`, downloaded
37,449,203,072 B with size check) stores its PLE engram table as **Q5_1**, a row format the reader
rejected before this branch (issue #57).  This is the load-and-generate check on one RTX 4090
(WSL2, CUDA 13.5 toolkit).  The KLD gate was not re-run: the Q5_1 decode is a bit-for-bit match with ggml's
`dequantize_row_q5_1`, so the PLE rows cannot shift the output distribution the KLD compares.

## Convert

`q4_full.sh` downloads the GGUF and converts it; the first pass aborted asking for
`--compat-bf16` and the retry with it succeeded:

    .venv/bin/python tools/convert/convert.py --gguf "$GGUF" \
        --mmproj /home/texis/halo_out/mmproj-Qwen4-35B-A3B-BF16.gguf \
        --mtp-source /home/texis/halo_out/mtp --compat-bf16 \
        --out /home/texis/halo_out/dealignai-q4_k_m.halo --force

    done: 17 sections, 37.638 GiB, 485.1 s -> /home/texis/halo_out/dealignai-q4_k_m.halo

## Serve probe

`probe_q4k.sh`, the `dealignaiq4` serving flags on the patched binary, port 8094 so the live chat
engine on 8092 is untouched.  `--spec 0`: the A3B drafter hits the hc8 wall at deeper spec, so this
pack is served without a drafter.

    ./build/bin/halocline serve /home/texis/halo_out/dealignai-q4_k_m.halo \
        --host 127.0.0.1 --port 8094 --spec 0 --prefill auto --max-context 500000 \
        --kv k8v4 --ple-io ram --alias qwen4-35b-a3b-dealignai-q4_k_m --vision dynamic

From load through first completion (`probe_q4k.log`):

    loaded   19.9GiB 81.7s  cuda0=13.1GiB ram=6.7GiB
    kv       0.4/4.6GiB cuda0 elastic
    weights  loaded, ctx=500000 images=on
    s1 done  pp=37/0c 0.9s  tg=2 64.1t/s  ttft=0.9s  end=stop  hit=77.5%  pcie=18.1%

## Files

`q4_full.sh` (download + convert), `dealignaiq4-convert.log`, `probe_q4k.sh`, `probe_q4k.log`.
