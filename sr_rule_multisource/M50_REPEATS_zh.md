# M50 三组独立训练采样重复

原对照见 [M50_FORK_zh.md](M50_FORK_zh.md)。新增 r1、r2、r3 三组，每组从同一 b0 M50 第 24 步开出 ONE 和 BI，各训练四步。两臂同组共用首步 16 组原生 G8，随后独立按各自当前策略采样。不同重复独立更换所有 64 个训练组的采样种子。使用固定版本标记、重复编号、组键和原组种子生成确定性整数，检查低 32 位也不重叠。训练引擎初始化、原始模型身份种子、原 24 道训练题、32 道开发题、所有评测种子、采样算法、温度 1.0、称呼、掩码、图像、预填、奖励、优化器和 KL 均沿用原设置。训练每步 9 组开放策略反馈，所有 16 组参与 KL。ONE 的 C/R/T 名额为 3/6/0，BI 为 3/3/3。

主指标保持为同一底题两种报告顺序、三种授权全部绑定正确的比例。每组分别给出 BI 减 ONE 的百分点差、同题新增和丢失。汇总时以新增三组的差值等权平均，并列出范围、样本标准差、正向及达到 25 个百分点的次数。原来的 25 个百分点单列。每次都是相同 32 道开发题，无法按 96 道独立题计算显著性。该重复仅考察固定 M50 和固定面板下的训练采样稳定性。结果不用于选择种子或训练步数。

## 运行

在原生成主机上，从实验顶层使用 m50.sh 的同一环境。把 m50_repeat.py、m50_repeat_report.py 和 test_m50_repeat.py 放入 m50repeat/src/sr_rule_multisource/。设置 GPU 前，先核对两台机器的 GPU 进程和显存，确保合计不超过五张空闲 A100。各阶段在 m50repeat/r1 至 r3 下独立保存。运行时使用固定的原 m50fork 代码和 m50fork/compare 下的汇总代码。

```bash
export PYTHONPATH="$PWD/m50repeat/src:$PWD/m50fork/compare/src:$PWD/m50fork/src:$PWD/g8run/src:$PWD/dev96/src:$PWD:$PWD/kit"
py=(env/bin/python -P -B -u -m)
mod=sr_rule_multisource.m50_repeat
CUDA_VISIBLE_DEVICES="" "${py[@]}" "$mod" freeze
# 四个分片各分配一张空闲卡，每个分片依次生成三份 M50 首步采样
CUDA_VISIBLE_DEVICES="$GPU" "${py[@]}" "$mod" shared --shard "$SHARD"
# 三组共 12 个分片回执齐全后
CUDA_VISIBLE_DEVICES="" "${py[@]}" "$mod" seal
# REP 为 1 到 3，ARM 取 ONE、BI，SHARD 为 0 到 3
CUDA_VISIBLE_DEVICES="$PAIR" "${py[@]}" "$mod" train --rep "$REP" --arm "$ARM"
# 对应分支完成重载后，每个评测分片需一张空闲卡
CUDA_VISIBLE_DEVICES="$GPU" "${py[@]}" "$mod" eval --rep "$REP" --arm "$ARM" --shard "$SHARD"
CUDA_VISIBLE_DEVICES="" "${py[@]}" sr_rule_multisource.m50_repeat_report --rep "$REP"
# 三组全部完成后
CUDA_VISIBLE_DEVICES="" "${py[@]}" sr_rule_multisource.m50_repeat_report
```

汇总在原机核对共同初始化、首步逐抽一致、原始与实际优势、提交链、评测像素、种子和提示词张量。固定的 M50 对照直接读取原评测并与上次评分逐条校对。各组沿用原 results.json 和 training.json 结构。summary.json 仅汇总三组新增数据。原始输出和检查点留在生成主机。

## 服务器独立调度

在共享采样进程已启动或分片回执齐全时，可用 m50_queue 接管后续工作。运行前按上文检查两台机器，另一台不运行本实验。使用 m50.sh 同一环境和上文的 PYTHONPATH。该入口和手工调度互斥，不重复启动。

```bash
umask 077
mkdir -p m50repeat/queue
test ! -e m50repeat/queue/main.log && (
  nohup setsid -f env -u SSH_CLIENT -u SSH_CONNECTION -u SSH_TTY -u SSH_AUTH_SOCK \
    env/bin/python -P -B -u -m sr_rule_multisource.m50_queue \
    </dev/null >m50repeat/queue/main.log 2>&1
)
```

调度器核对 12 份共享采样回执，依次完成封存、6 次双卡训练、24 个单卡评测分片、3 次逐组汇总和最终汇总。所有作业仅在本机运行。分配时检查预留卡和本机同账号计算进程，连续两次确认 A100 空闲才启动。并发上限 5 张。队列位于 m50repeat/queue。supervisor.json 保存 PID，status.json 记录最近心跳，main.log 和各阶段日志保留在本机。非零退出或缺回执会阻止依赖任务，其他组可继续。COMPLETE.json 代表全部完成，FAILED.json 或阶段 failed.json 表示需要检查。断开 SSH 不会中断运行。主机重启或进程被终止时不会自动重新采样。最终结果见 m50repeat/SUMMARY_zh.md 和 summary.json。

### 空闲卡检查失败后的恢复

2027 年 1 月 1 日，r3 的 ONE 和 BI 各有两个评测分片在生成前未通过空闲卡检查，四步汇总和后续续训因此暂停。恢复时沿用已完成的 192 条评测，只补两臂各自缺失的分片 2、3。原日志和失败回执保存在各自 queue/incident-*，恢复日志为 queue/recovery.log。

新调度器仅对明确的 GPU 空闲检查错误自动重新排队，重新检查卡的可用性。训练目录必须为空，评测分片不得已有回执、工作目录或该分片任何抽样目录，即使只写入 intent.json 也禁止重试。旧队列已退出并留下 FAILED.json 时，在相同环境中使用 `m50_queue --resume`，完整训练对应 `m50_queue --full --resume`。恢复时核对原计划、已完成依赖和输出，只保留核验通过的成功任务。其他异常需单独检查，禁止按得分重抽。
