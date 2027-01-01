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

## 第 24 步之后的 256 道新题冻结评测

2027 年 1 月 1 日，在已知 r1 的 32 题 DEV 结果、r2 正在训练、r3 尚未续训时锁定。该面板检验同一任务分布中的新题。固定同一个 b0 M50，三组训练种子，每组对比 ONE 和 BI 的第 24 步。独立的底题数为 256，三组共享题目，统计时不扩增样本量。主指标 Q3 要求同题三种授权、两种顺序的来源绑定全部正确，完整奖励单列。保留无效回答，按同题报告新增、丢失和两臂之差，三组差值等权平均。原 32 道 DEV 另表报告。没有模型分数参与选题。

沿用原生成器和称呼。k 取 2 或 3，聚合取求和或均值，各组合 64 题。按题核对与 20 份既有材料的底题标识、PNG、两序列及 Beta 序列和随机种子。仅在结构歧义或碰撞时按确定顺序更换候选，本次剔除 0 题。256 张图复绘一致并逐柱检查 4096 根柱。独立解析两个报告、题面和图表，复算 1536 行的 4608 个来源答案。原评分器对 1536 份标准证书全部给奖，对 3072 份错源证书全部拒奖。检查只用 CPU，不涉及模型回答。行集摘要为 `26069ada6da332aa303d80117eea5c541ffcf587a9f0af73e13cf04f3caf06aa`。

在原生成主机用上文的离线环境和完整训练环境，将新增模块放在 m50test256/src/sr_rule_multisource 下。在 PYTHONPATH 最前面依次加入 m50test256/src 和 m50full/recovery 的绝对路径，沿用已核对的 m50_queue。以下为首次准备命令，已启动的队列无需重复执行。

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/m50test256/src:$PWD/m50full/recovery:$PYTHONPATH"
env/bin/python -P -B -u -m sr_rule_multisource.m50_test_panel
env/bin/python -P -B -u -m sr_rule_multisource.m50_test seal
env/bin/python -P -B -m unittest sr_rule_multisource.test_m50_test{,_panel,_qa,_report}
mkdir m50test256/queue
nohup setsid -f env -u SSH_CLIENT -u SSH_CONNECTION -u SSH_TTY -u SSH_AUTH_SOCK \
  env/bin/python -P -B -u -m sr_rule_multisource.m50_test supervise \
  </dev/null >m50test256/queue/main.log 2>&1
```

m50test256/SEALED.json 绑定代码、题面、质检和温度 1.0 的原采样配置。监督进程每 30 秒检查 m50full 队列。全部 34 个任务成功、三组汇总和 6 个第 24 步重载回执核验一致后，生成 queue/READY.json。7 个状态各 1536 次独立单次推理，共 10752 次。同一底题和授权在两种顺序和所有模型间共用评测种子。每个状态分成 5 个分片，仅在本机运行，另一台保持无本实验作业。分配前两次检查空闲卡，并发至多 5 张 A100。仅在载入前发现卡被占且尚未开始抽样时重新排队。已写入抽样意图的任务禁止重抽。

在 m50test256/queue 检查 supervisor.json、status.json、分片日志和 COMPLETE.json 或 FAILED.json。终态汇总在 m50test256/results.json 和 SUMMARY_zh.md。SSH 断开后独立运行，机器重启或监督进程被终止需检查回执。原始回答、图像和权重留在原机。
