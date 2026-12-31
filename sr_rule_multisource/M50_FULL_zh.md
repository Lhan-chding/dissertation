# M50 三源双向反馈训练至第 24 步

延续 [三组训练采样重复](M50_REPEATS_zh.md) 的 r1、r2、r3。每组 ONE 与 BI 均从该臂自己的第 4 步完整检查点接续第 5–24 步。双源 M50 第 24 步为三源训练的第 0 步。最初单独观察到 25 个百分点提升的原始实验保留为参考，不计入三组均值。延长训练的决定在已看到原始四步结果及 r1 四步结果之后做出。所有三组采用同一终点，不按开发集表现调整步数。

## 固定条件

- 每个分支共 144 道训练底题，原 24 道完整保留，另生成 120 道。原题面、称呼、预填、评分及授权不变。每步继续沿用 6 道全冲突三源题、16 组原生 G8、128 条更新分母。每步开放的 C/R/T 组数为 ONE 3/6/0、BI 3/3/3，所有组保留 KL。24 步两种顺序的预算相等。
- 组内两臂使用同题、同图、同组种子。三组训练采样种子不同。保持 FP32、温度 1.0、学习率 1e-5、原 b0 参考。先核对历史提交链和起点，再恢复参数、AdamW、调度器及随机数状态。每步独立保存轨迹、更新和检查点，第 5 步提交引用该臂第 4 步的摘要。第 24 步重新加载终态，校验通过后才允许评测。
- 仍按同一批独立于训练的 32 道开发题、原评测种子、两种报告位置、三种授权计算六次来源绑定均命中的比例。各组按同题计算 BI 减 ONE。完整奖励单列。沿用原评测的逐题配对逻辑，允许答案与证据获奖但来源绑定未命中的情形，并记录数量。固定的开发题已在四步结果分析中使用，只检验这组题上训练采样和步数的影响。三次重复不能视为 96 道独立题。

## 运行与核验

在已有四步重复的生成主机上，原 m50repeat 与 m50fork 的所有代码、输入和结果保持原样。将 m50_full.py、m50_full_panel.py、m50_full_report.py 及新版 m50_queue.py 放在 m50full/src/sr_rule_multisource/。保留原 m50.sh 的运行环境、离线环境变量及 CUDA 兼容库路径，在原三组重复的 PYTHONPATH 前加上 "$PWD/m50full/src"。以下为首次运行入口，工作目录为实验顶层。

```bash
umask 077
export CUDA_VISIBLE_DEVICES=""
env/bin/python -P -B -u -m sr_rule_multisource.m50_full_panel
mkdir -p m50full/queue
test ! -e m50full/queue/main.log && (
  nohup setsid -f env -u SSH_CLIENT -u SSH_CONNECTION -u SSH_TTY -u SSH_AUTH_SOCK \
    env/bin/python -P -B -u -m sr_rule_multisource.m50_queue --full \
    </dev/null >m50full/queue/main.log 2>&1
)
```

调度器等待四步队列 COMPLETE.json 和六份终态回执，再启动 6 个双卡续训作业、24 个单卡评测分片、3 次分组汇总和 1 次总汇总。仅在第一台机器调度，另一台不启动本实验。总上限 5 张 A100。状态位于 m50full/queue/status.json。每个阶段保留日志和回执，失败时阻止依赖作业，不自动重抽。机器重启或进程被终止需要现场核查。全部结束后检查 m50full/queue/COMPLETE.json、m50full/SUMMARY_zh.md、m50full/summary.json 及各组的 results.json 与 training.json。所有原始记录与权重留在生成主机。
