# NVIDIA L40S（AWS g6e.xlarge）

```
48 GB GDDR6 (864 GB/s) / Ada / 4 vCPU (g6e.xlarge) / llama.cpp CUDA (sm_89)
```

**decode はメモリ帯域で決まる。** 12B Q4（約7 GB）なら1トークンごとに重み全体を読むので、1本の理論上限は約120 t/s。並列で読み出しを共有すると合計は伸びるが、**4 vCPU のため llama-server のメインスレッド（サンプリング）が先に詰まる**。

| モデル | 結果 |
|---|---|
| [gemma-4-12b](gemma-4-12b/) | 1本 71 t/s、18並列で合計 368 t/s。文法制約ありは複数サーバーに分けると遅い |
