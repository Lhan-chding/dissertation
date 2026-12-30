# SR-RULE 三来源冻结预实验 v2

首轮在 Qwen3.5-9B 上只生成 384 条回答。B_VALUES 的 b0 START 使用旧 M50 路径第 0 步已提交的策略，M50 使用同一路径第 24 步。两者共享原始 LoRA reference。原生后端冻结为 FP32、关闭 thinking 和 TF32、每条最多 1536 个新 token。本入口没有反向传播或优化器更新。

| 阶段 | 面板 | 生成数 |
|---|---|---:|
| M50 | 同根双源 DEV | 64 |
| M50 | 三源 DEV | 96 |
| START | 三源 DEV | 96 |
| START | 第一步 16 组，每组一次批量采样 8 条 | 128 |

三源题独立抽取各类别报告值，允许同一报告相对图表的偏差异号或恒定。旧生成器要求所有偏差同号且不全相等。评分适配只在私有模块中处理这项差异，检查类别、数值网格、方向、目标和原生 oracle。模型只接收图片、完整公开问题和一次左花括号预填。图表授权时，证书必须在一个完整投影内成立。报告同值的 H 题在换授权和原 D3 上复评，不改变奖励。

## 运行目录

在私有工作目录中放置以下输入。保持旧工程只读。不要将模型、检查点、原始轨迹或执行包提交到 Git。

- `kit/` 是 `SR_RULE_MultiSource_Codex_v2.zip` 的解压内容。压缩包 SHA-256 为 `db364c045139d0b8c4233442e1efc75fac25dc5ef1d6994cbd543e9d412cacbb`。
- `sr_rule_multisource/` 是本目录。`sr_rule_mechanism/runtime/` 包含原工程的 backend、training、training_backend、data、scorer 五个 Python 文件。
- `direct/` 保留原项目相对路径。所需文件为旧 b0 的两份 COMMIT 和 state、parent adapter 的配置和张量、resolved_bindings、原生源码及其运行依赖。路径与校验值见 `pilot_run.assets`。
- `model/` 放置与原始快照逐文件一致的分片、processor、配置和模板。`env/` 是 Python 3.12 环境，依赖版本记录在运行身份中。

## 执行与恢复

先运行 CPU 回归和静态身份检查。四个分片可串行执行，也可在不同空闲卡上各执行一个。每个进程只暴露一张卡。两台阿里云合计最多同时使用 5 张 A100，启动前计入账号在两台机器的其他任务。以下命令在实验目录中运行，GPU 使用外层已分配的单卡环境。

```bash
set -e
bash sr_rule_multisource/run.sh verify
for arm in START M50; do
  for shard in 0 1; do
    bash sr_rule_multisource/run.sh worker --arm "$arm" --shard "$shard"
  done
done
bash sr_rule_multisource/run.sh collect
```

恢复时用相同身份重启未完成的分片。每次生成前记录 intent，生成后校验 token、实际采样 logprob、输入摘要和完整批次，记录原始文件 SHA-256。只有 intent 且没有完成回执时暂停核查，避免重复生成。所有原始批次均存于 `out/raw/`。正式面板 MAIN 和 probes 不进入采样队列。

收集阶段从相同的 128 条 START 轨迹分别计算 ONE 和 BI 的离线组内优势。日志有 256 条掩码记录。双源和三源读数、复评分歧、失败样例、计时、身份、相对索引与中文摘要打包至服务器的 `out/B3_V2_PILOT_RETURN.zip`。不自动回传归档。
