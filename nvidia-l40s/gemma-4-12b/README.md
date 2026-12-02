# Gemma 4 12B（QAT Q4_0）on L40S

llama.cpp `b1b770d90`、`-fa on --cache-ram 0`。単位は t/s。

| 構成 | 1本あたり | 合計 | GPU | メインスレッドCPU |
|---|---|---|---|---|
| 1スロット（文法あり、短い出力） | 71 | 71 | | |
| 4スロット、思考モード | 56 | 225 | 90% | 100% |
| **18スロット、思考モード** | 20 | **368** | 83% | 94% |
| 4スロット、JSON schema制約 | 41 | | 22〜91% | 100% |

prefill は約 2,800 t/s（1,000トークン以上の入力）。根拠：[results/throughput.csv](results/throughput.csv)

- 並列を 4→18 に増やすと合計は **1.6倍** にとどまる。メインスレッドの飽和が原因と見られる。
- **MTP は使えない。** このGGUFに MTP / nextn のテンソルが無い。下書き不要の先読みは [apple-m5-pro](../../apple-m5-pro/gemma-4-12b/) で測定。

## 推論の長さと時間（思考モード、36件）

| 上限 | 正解率（打ち切り→1トークン回答） | 平均時間（71 t/s換算） |
|---|---|---|
| 1,536 | 0.86 | 14 s |
| 3,072 | 0.89 | 20 s |
| 8,192 | 0.89 | 35 s |
| 65,536 | 0.81（打ち切り＝不正解） | 192 s |

8k を超えても正解は増えず、残りはループ。根拠：[results/thinking_latency.csv](results/thinking_latency.csv)。棄却記録：[docs/rejected.md](docs/rejected.md)
