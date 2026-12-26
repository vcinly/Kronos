# Shi 方向优先多周期训练

这套训练代码单独放在 `shi_training/`，不改动 Kronos 上游的 Predictor 和微调接口。它复用 Shi 已有的 10+10 bit tokenizer 与 4×256 Predictor 权重，在新样本上训练两个 Predictor：原规模基线和 6×384 扩容版。

## 实验口径

- 数据：Drive 中通过审计的 Binance 现货与 USDⓈ-M 永续数据，周期为 1m、5m、10m、30m、1h、4h、12h、24h。每个市场×周期组合等额分配窗口，再按有效交易对和月份抽样。
- 样本：32,000 个训练窗口、6,400 个 2025 验证窗口、9,600 个 2026 测试窗口；每个窗口含 512 根连续有效 K 线。若来源文件质量不足以填满某一层，样本构建会报出不足层并停止，不会静默降低配额。
- 标签：每根 K 线的真实收盘到收盘收益符号。精确零收益标记为 0，不进入方向 BCE 或方向准确率。方向头在自回归位置 `t` 只能看到 `t` 之前的 token。
- 目标：离散 token CE 加权重为 5 的独立方向 BCE。每轮训练结束后都评估 2025；先按方向准确率选 checkpoint，同分时比较 balanced accuracy。最多 10 轮。
- 对照：4 层、宽度 256、4 头；扩容：6 层、宽度 384、6 头。两边 context 均为 512，coarse/fine 均为 10 bit，并从相同的 4×256 初始 Predictor 复制可匹配权重。
- 最终测试截止 `2026-12-21T00:00:00Z`（exclusive），覆盖 2026-01-01 至 2026-12-20。该截止匹配合约归档边界。此前其他 Shi/Kronos 评估已查看过部分 2026 行情，所以这项测试是本 run 的留出测试，不是从未暴露的盲测。

方向准确率是主指标；balanced accuracy 用来检查涨跌类别是否偏斜。六维 token 解码方向和交易多数类基线只作辅助对照。该实验不代表 PnL 或投资价值结论。

## Colab 运行

在账号 B 可用的 Colab GPU runtime 中挂载已授权的 Drive，然后克隆 fork 的训练分支：

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone --branch feat/shi-directional-multitimeframe https://github.com/vcinly/Kronos.git /content/Kronos
%cd /content/Kronos
!pip install pyarrow
```

数据清单必须显示两个 1m 归档 `complete=true`、审计 `passed=true`，两份多周期 manifest `status=complete`，且多周期 manifest 记录的源 manifest SHA 与对应 1m manifest 相同。配置见 `shi_training/configs/directional_multitimeframe.json`。

```python
!python -m shi_training.run prepare
!python -m shi_training.run train
!python -m shi_training.run evaluate
```

`prepare` 只生成 2020–2024 训练样本和 2025 验证样本；运行 `evaluate` 前不会读取 2026 数据。若 Colab 中断，原样重跑 `train --resume`，它从 Drive checkpoint 接续；如果样本构建本身失败，先查看 `RuntimeError` 指出的 market/timeframe/month 层，不要跳过该层。

## 产物

所有样本、token cache、逐轮 2025 指标、checkpoint 和最终报告写入配置中的 Drive `run_root`。重点文件：

- `samples/{train,validation,test-2026}/sample_report.json`
- `models/{baseline,expanded}/epochs.jsonl`
- `models/{baseline,expanded}/training_report.json`
- `training_comparison.json`
- `evaluation_2026.json` 与 `evaluation_2026.md`
- `predictions_2026/{baseline,expanded}.jsonl`

只有完成两个模型 2025 验证训练后，`evaluate` 才会构造测试样本。checkpoint 选择过程不读取或评分 2026 标签。
