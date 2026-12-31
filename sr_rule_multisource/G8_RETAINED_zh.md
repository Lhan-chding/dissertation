# 在同一题上检验多来源切换

## 问题和读数

为避免把提示改写的敏感性当作主要问题，分开报告三项冻结测量。一次训练路径只算一次重复，抽样次数和题数分开。原第 4 步的主要比较始终是 BI 相对 ONE 的同题三种授权全对率差。所有新结果仅用于开发诊断。无优化器更新，不触碰 MAIN。

1. **原题的冻结 G8**。在旧三源题中保留训练时的 Report R 和 Report T。复用 START 的 32 组，对两条提交的第 4 步策略各生成 32 组。复用原生一次 8 抽的实际种子、像素、预填和模板。依次看完整图表绑定、出现过正确绑定的底题、组内奖励更集中在正确绑定上的底题、有正确获奖图表且有错选完整报告的底题。必须区分全对或全奖与全错。额外报告逐根变化与来源顺序。此处 F 为 8 乘获奖且命中数减去获奖数与命中数之积，体现组内关联。冻结采样不会产生更新。证据错误中的数值匹配可以重叠，不能由此认定复制。
2. **T 授权回放**。固定 START，在训练前四步的 12 个 D3-T 输入各回放一组。前 3 组沿用首次更新前的记录。比较对象为该次更新前 ONE 与 BI 的实际抽样。重点核实第 2 步第 12 槽。只按协议统计证据字段错误，保留未获奖记录。回放可以定位差异出现在哪条路径，不能单独归因于某组梯度。
3. **保留原称呼的三源面板**。新建 32 个原生 B 世界，每种类别数和聚合操作组合 8 个，与 v2 图像库查重。双源沿用 the chart、the report、REPORT BETA 和 ReportBeta。只为新增的来源使用 Report T。说明明确原报告所指，数量从两种调整为三种，证据限定最多引用一份报告。每题含双源 C/R 和三源两种相反顺序的 C/R/T。每条授权使用由底题与授权派生的原方案种子。每个策略各 256 次单抽。按题核对跨顺序相同数值、原图、授权和采样种子。双源两种授权全对作为基准。三源分别报告两种顺序的三授权全对率、两种顺序都全对的比例、C/R 是否仍能同时完成及错误去向。单种授权或单种顺序的成功不能代替同题全对。每个策略在任一授权下至少 24/32 记为高，至多 8/32 记为低，其余为部分。比较同起点的 M50 第 24 步和 START，只说明双源训练后能迁移多少。START 未训练，不能充当单向反馈对照。

全部保留原有绑定、算术和完整奖励，含无效或截断输出。策略均为 B_VALUES b0，FP32，关闭 thinking 和 TF32，温度与 top_p 均为 1，top_k 为 0，最多 1536 个新 token。若任一组缺失或回执冲突，先查证再汇总，绝不重抽低分项。

## 复现

使用 DEV96_zh.md 中的生成主机和已有第 4 步、START、训练审计回执。保持原 kit 和 dev96/src 不变。将本次新增模块置于 g8run/src/sr_rule_multisource/，将 SR_RULE_Step4_G8_Codex.zip 解压至 g8kit/，核对其 SHA256SUMS。实验包只提供面板与离线分析，模型及其回答均留在原机。已验证的 Python 3.12 环境示例如下。

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/g8run/src:$PWD/dev96/src:$PWD:$PWD/kit:$PWD/g8kit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true
export CUDA_VISIBLE_DEVICES=""
for mod in step4_g8 g8_replay retained; do
    env/bin/python -P -B -u -m sr_rule_multisource.$mod verify
done
```

上述三项独立注册。逐项通过对应核验后，外层分配单张空闲 A100，并根据主机需要设置 CUDA 兼容库。两机合计不超过 5 张。下列命令为单个分片的调用方式。step4_g8 取 ONE_4 和 BI_4，retained 取 START 和 M50，分别取分片 0 和 1。g8_replay 只启动一次。若已有 intent 而没有 complete，先人工核查中断点。

```bash
CUDA_VISIBLE_DEVICES="$GPU" env/bin/python -P -B -u -m sr_rule_multisource.$mod generate --arm "$ARM" --shard "$SHARD"
CUDA_VISIBLE_DEVICES="$GPU" env/bin/python -P -B -u -m sr_rule_multisource.g8_replay generate
```

各项分片完成后单独执行对应模块的 collect，再用 g8_report 核验逐类别证据。g8kit/g8.py 可独立从 scores768.jsonl 复算 paired.json。START 原始路径相对 dev96/start，ONE_4 与 BI_4 相对 g8run。T 回放和新题分别在 g8run/replay 和 retained。旧记录保持原位。

```bash
env/bin/python -P -B -m sr_rule_multisource.step4_g8 collect
env/bin/python -P -B -m sr_rule_multisource.g8_report
env/bin/python -P -B -m sr_rule_multisource.g8_replay collect
env/bin/python -P -B -m sr_rule_multisource.retained collect
```

最后运行 `env/bin/python -P -B -m sr_rule_multisource.g8_tables` 汇总三臂覆盖和新题顺序对照。按同一根、同一抽号检查与 START 的重合，只用于轨迹描述。
