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
- `direct/` 保留原项目相对路径。所需文件为旧 b0 的两份 COMMIT 和对应的 policy.pt、parent adapter 的配置和张量、resolved_bindings、原生源码及其运行依赖。路径与校验值见 `pilot_run.assets`。
- `model/` 放置与原始快照逐文件一致的分片、processor、配置和模板。`env/` 是 Python 3.12 环境，依赖版本记录在运行身份中。

## 仅传冻结策略

在原始资产所在主机使用原生 PyTorch 2.13.0 环境，从两份历史检查点导出。输出目录必须是新目录。

```bash
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="$ROOT/sr_f6_code_b7e7b06/src"
"$ROOT/envs/ssvc-py312/bin/python" -B sr_rule_multisource/policy_only.py \
  "$ROOT/sr_rule_mechanism_20261207/run/paths/B_VALUES/b0/r1/M50" "$EXPORT"
```

导出器先核对固定的 COMMIT 及其记录的原始 state.pt 摘要，再对两份策略分别计算原生摘要。导出内容限于 FP32 策略和 reference 摘要。重新加载后逐项比较 496 个张量的名称、形状、类型和原始字节。两份 policy.pt 分别放入运行目录内相应的 step-000 和 step-024 子目录，与各自的 COMMIT.json 并列。父适配器保持原样。

接收端先核对独立固定的文件 SHA-256，再检查原生策略摘要和 reference。加载到模型后、首条生成前再次比较全部参数字节。任何差异都会停止执行。精简文件可用于冻结推理和从第 0 步重新初始化优化器的新分支。恢复已有训练仍需该分支的完整检查点。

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

## ONE 和 BI 的第 4 步检查

`step4.sh` 在原来的私有实验目录中运行，读取冻结的 `out/` 和 `kit/`，将新结果写到 `step4/`。此入口绑定第 0 步预实验的身份、逐批轨迹索引和两份离线掩码文件。每组实际使用相同的 16 组 START 轨迹作为第一次更新的输入。逐条核对输入、随机种子、实际采样概率、原生奖励及掩码优势。两组均重新初始化 AdamW，使用相同的历史 reference。第 2 至 4 步从各自最近一次提交的策略采样。

训练进程仅接受两张可双向互访的 A100 SXM4 80GB，在进程内将旧版 PRO 6000 型号检查替换为同等的 A100 配对检查。第 1 张卡执行 FP32 模型算术，第 2 张保存反向传播的中间张量。保留原生的 48 GiB 转存上限，并在 AdamW 更新前检查每条轨迹的转存记录、采样概率回算、KL 和梯度。每步 9 组有策略反馈，16 组均计入 KL，每条序列取 token 平均，固定分母 128。

原机复用首批时，先执行 `bash sr_rule_multisource/step4.sh verify`。异机独立生成的流程见下节。两种流程都需要在外层确认配额、设置对应空闲设备的 `CUDA_VISIBLE_DEVICES` 后，分别对 ONE 和 BI 执行以下命令。训练需要双卡，每个 DEV 分片需要单卡。四个分片全部完成再做汇总。

```bash
bash sr_rule_multisource/step4.sh train --arm ONE
bash sr_rule_multisource/step4.sh train --arm BI
for arm in ONE BI; do
  for shard in 0 1; do
    bash sr_rule_multisource/step4.sh dev --arm "$arm" --shard "$shard"
  done
done
bash sr_rule_multisource/step4.sh collect
```

每次训练提交包括状态、原始轨迹索引、评分、转存记录、概率轨迹和更新诊断。用相同参数重启时按 COMMIT 链校验回执、恢复模型、优化器、调度器和 RNG。末步完整重载成功后写入 RESTORED.json。对只有 intent 的未决采样，先核对原记录再决定是否重取。汇总阶段逐条复评 DEV，验证方向覆盖、混奖、H 复评和同题得失，输出 STEP4_zh.md。到第 4 步结束，不读取 MAIN 或 probes 的模型结果。

### 在另一台机器独立准备 START

在没有 `out/` 的新目录中，按上文准备同一份 kit、运行依赖、基座、父适配器和 step-000 的 COMMIT 与 policy.pt。无需 step-024、原优化器或原机轨迹。先在 CPU 上验证输入，再在各自的单卡环境运行两个 START 分片，每个分片生成 8 组。两个进程结束后在 CPU 上执行 seal。若使用 CUDA 兼容库，仅在这些任务的进程环境中指定。

```bash
bash sr_rule_multisource/step4.sh verify --local-start
bash sr_rule_multisource/step4.sh start --shard 0
bash sr_rule_multisource/step4.sh start --shard 1
bash sr_rule_multisource/step4.sh seal
```

分片只读取第 1 步的 16 个训练输入。按 slot 顺序拼接各原始文件的 SHA-256 十六进制字符串，再求 SHA-256。seal 将本机摘要写入注册文件，同时报告与原机首批是否逐字节相同。若跨机摘要不同，保留本机原始观测并明确披露，禁止重采挑选。ONE 与 BI 都必须通过本机同一摘要和逐条概率、种子、输入及策略校验，才能执行第 1 步。
