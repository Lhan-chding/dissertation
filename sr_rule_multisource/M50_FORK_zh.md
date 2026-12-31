# 从双源 M50 出发的三源反馈比较

## 预先固定的比较

B_VALUES b0，Qwen3.5-9B。将 M50 第 24 步已提交的策略参数加载到两个全新分支，保持原 b0 KL 参考和原生 FP32 训练设置。每臂新建 AdamW 与调度器，固定 4 次更新，不恢复旧 M50 优化器。主读数为第 4 步后 BI 减 ONE 在 32 道独立新题上两种顺序均三种授权全部绑定正确的比例差。每题 6 个判定，少一个都不算该题成功。另报 M50 起点、完整奖励、分授权正确率、报告摆放顺序、原图表与原报告共同保留率、配对得失。配对精确 p 只作描述。只有一条训练路径每臂，不能估计训练重复间方差。

保留上次 retained.extend 的公开题面，图表为 the chart，原报告为 the report，标题 REPORT BETA，新增 Report T，证据字段为 ReportBeta。所有训练和评测题都为三源全冲突。用原生生成器和渲染器建立 24 个新训练底题、32 个不同的评测底题，检查与前两轮材料的图像及已用图表值重叠。评测中对每题交换报告块，保持两份报告各自数值及同角色种子不变。每个授权和顺序只抽一次。不得用这 32 题选训练步数或改写提示。

每步 6 个训练底题。每个底题均采 R 和 T 授权，前 4 个另采图表授权。其中前 3 个图表组保留策略反馈，第 4 个只参与 KL。每步 16 组 × 8 条，原始分母 128，9 组保留策略反馈，16 组都保留 KL。两组逐题的图表掩码相同。ONE 让 6 个 R 组保留策略反馈，BI 在编号 0、2、5 的底题上改为保留 T、关闭 R，其余保持 R。两臂每题开放一个报告方向，BI 在四步合计的两种顺序下各有 6 个 R 和 6 个 T 机会。实际的非零反馈可能少于名额，单独统计同组有获奖目标与错误竞争来源的组数。

首步共用同一批 128 条 M50 原生生成。第二至四步按各自最新策略采样，复用相同输入、种子和抽样算法。保持原生 J_train、组内标准化、学习率、梯度裁剪和数值检查，按旧 step4.advance 逐条前后向。保存每步完整状态及原始记录，原子提交，终态重载校验。未完成记录不能自动重抽。旧 v2 第 4 步未继续训练。

## 执行

在曾执行 G8_RETAINED_zh.md 的生成主机使用既有环境和源文件。将本次 m50 脚本放在 m50fork/src/sr_rule_multisource/。从实验顶层运行。外层先检查两机账号总数和设备空闲。训练每臂占独立的一对 A100 SXM4 80GB，采样与评测各分片占一张，两机合计最多 5 张。不得用空闲利用率代替显存与进程检查。

```bash
run=m50fork/src/sr_rule_multisource/m50.sh
bash "$run" verify
CUDA_VISIBLE_DEVICES="$GPU" bash "$run" shared --shard "$SHARD"
# 四个共享分片全部完成后
bash "$run" seal
CUDA_VISIBLE_DEVICES="$PAIR" bash "$run" train --arm "$ARM"
CUDA_VISIBLE_DEVICES="$GPU" bash "$run" eval --arm "$POLICY" --shard "$SHARD"
# 两臂完成后，用独立读取入口处理原生布尔型截断标记
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export SRRM_BUNDLE="$PWD/direct/sr_rule_mechanism_20261207/SR_RULE_MECHANISM_CODEX_20261207"
export PYTHONPATH="$PWD/m50fork/compare/src:$PWD/m50fork/src:$PWD/g8run/src:$PWD/dev96/src:$PWD:$PWD/kit"
env/bin/python -P -B -m sr_rule_multisource.m50_compare
```

SHARD 取 0 至 3，ARM 为 ONE 或 BI，POLICY 为 M50、ONE 或 BI。M50 评测依赖 seal，另两者还要求对应分支已完成 RESTORED。每臂每个评测分片 48 条。全部 12 个评测分片完成后再汇总。只把汇总数字写入对外报告，原始轨迹和所有检查点留在原机。

将 m50_compare.py 和 m50_observe.py 放到 m50fork/compare/src/sr_rule_multisource/，同时保留原注册的 m50_fork.py、m50_report.py 和所有训练代码。原 collect 直接读取的布尔型 truncated 无法通过整数标记检查。独立入口将该标记无损映射为 0 或 1，核对共同初始化、首步逐抽一致性、每步训练记录与实际优势、评测图像和配对，再调用原注册的 train_summary 和 summarize。结果保存在 m50fork 的 training.json、scores.jsonl 和 results.json。温度探索产生的回答不参与对照。
