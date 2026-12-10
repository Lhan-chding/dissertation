# SR-RULE-MECHANISM-20261207

本轮使用用户提供的 2026-12-07 执行包，归档 SHA-256 为 `00ebd0fbabd5c1190f6747d108b1a35cc9a601a51f92f1412171a88829655b1a`。生产环境使用集群已有的 `ssvc-py312`。数据、提示、候选和对照的定义在执行包内。

在专用目录解包后，可使用以下入口。资产绑定和面板生成可以同时运行。相同运行目录中的既有科学结果由 worker 按 COMMIT 恢复。

```bash
BUNDLE="$PWD/SR_RULE_MECHANISM_CODEX_20261207"
RUN="$PWD/run"
python -m sr_rule_mechanism.runtime.registration --bundle "$BUNDLE" --run "$RUN"
python -m sr_rule_mechanism.runtime.panels --bundle "$BUNDLE" --run "$RUN"
python -m sr_rule_mechanism.runtime.campaign prepare --bundle "$BUNDLE" --run "$RUN"
python -m sr_rule_mechanism.runtime.queue status --run "$RUN"
```

本次部署使用三个 `lhan-srrm-` 作业，每个作业申请两张 Pro 6000，共用一个可恢复的任务队列。两个父模型各自通过 FP32 训练、1,536 token 容量和恢复检查后，独立槽位可复用相应回执并领取任务。训练使用双卡，两个独立推理任务可以各用一张卡。正式训练按各路径已提交的检查点续跑。作业接近时限时通过 Slurm 重排。达到重试上限的技术错误列入 `run/queue/failed`。所有任务完成后，最后一个 worker 提交 `lhan-result-` CPU 作业做统计和打包。

性能优化按新子任务启用。调度器从 `run/speed/ACTIVATION.json` 与卡型回执读取实测通过的实现。单条评测按独立随机种子复用相同 token 前缀，探针复用候选共享的视觉与文本前缀，正式训练可集中计算冻结参考模型的概率。每项的计时和数值对照由对应回执给出。

`run/resolved_bindings.json` 存放起点和 reference 的实测身份，`run/DESIGN_FREEZE.json` 绑定源码和队列。运行进度见 `run/PROGRESS.md` 和 Slurm。最终结果位于 `run/analysis/`。关键检查点为 0、2、8、16、24，临时 G8 副本、技术试跑状态和已被关键检查点覆盖的中间完整状态在完成用途后删除。

本次集群部署位于 `/projects/_ssd/varunssd/louis-ssvc/sr_rule_mechanism_20261207`。新增的 `run/paths`、`run/mechanism`、`run/probe_cache`、`run/evaluation/A_TIES`、`run/evaluation/B_VALUES` 和 `run/analysis` 分别链接到 `/projects/_hdd/varunhdd/louis-ssvc/sr_rule_mechanism_20261207` 内的对应目录。每份产物直接写入私有 HDD 项目目录，SSD 承载模型、冻结输入和调度元数据。

## 第 8 步阶段实验

2026-12-08 将当前执行范围收窄到任务 A 的两个起点、首个预设种子 2026120711 和 C100、M50、MZERO_L 三组。原设计和已写入的检查点继续用于这六条路径。运行目录内的 `phase8/REQUEST.json` 固定本阶段范围及代码摘要，作业重排后也按该范围恢复。

每个双卡作业领取一条可执行的训练路径。训练到第 8 步后，对应的单卡 DEV 评测即可执行。六个端点使用同样的 32 道题，每题分别按图表和列表作答。调度器核实全部 24 个训练段和六个评测端点后，将按图表选对、按列表选对和同题两次均选对的计数写入 `run/analysis/PHASE8_DEV_zh.md`，并生成 `run/phase8/COMPLETE.json`。阶段完成即释放计算资源，后续扩展取决于对开发集结果的判断。

## 从第 8 步续训至第 16 步

第 16 步沿用上述六条路径、训练种子和开发集。以 `sr_rule_speed/phase16.sh PYTHON RUN` 启动独立双卡作业，三个作业共享原冻结队列中的第 10、12、14、16 步训练段和第 16 步 DEV 评测。每个训练段包含两次更新。第 8 步检查点提供模型、优化器和随机状态。阶段报告 `run/analysis/PHASE16_DEV_zh.md` 比较第 8 和第 16 步的图表正确数、列表正确数、同题双对数以及 M50 相对两组对照的差值。是否继续第 24 步由本阶段结果决定。

## 第 24 步独立主评测

`sr_rule_speed/phase24.sh PYTHON RUN` 从上述六个第 16 步检查点继续训练，各增加八次更新。每个第 24 步检查点可独立启动任务 A 的 AUTH_MAIN 评测。每组使用冻结的 256 道题，每题按图表和列表各采样四次，六组共 12,288 个回答。每组分八片，作业共享剩余任务。原始输出位于 `run/phase24/main`，本次部署将其直接写入该项目的私有 HDD 目录。

`run/analysis/PHASE24_AUTH_MAIN_zh.md` 分别报告 b0 和 b1 的两种授权正确率、主指标 Q_ind 和按抽样序号配对的同题双对率 Q_pair。M50 对 C100 是主要比较，M50 对 MZERO_L 检验列表反馈的作用。第 16 步 DEV 和第 24 步 AUTH_MAIN 使用不同题目，跨面板只比较优势的方向。

## 单个训练种子的完整实验

本轮采用固定种子 2026120711，保留两个起点、任务 A 的五组和任务 B 的三组，共 16 条训练路径。启动时已有六条训练至第 24 步，其余路径合计还需 226 次更新。队列沿用原计划的 E0 探针、历史 E1 的 12 批数据与 72 次干预、干预后探针，以及相应的 DEV、共同 START、完整终点评测和迁移题。

在集群项目根目录运行 `python -m sr_rule_speed.single_eval --run RUN`，把已完成的六组 AUTH_MAIN 回答接入正式终点。以 `sr_rule_speed/single_seed.sh PYTHON RUN` 启动三个共享队列的双卡作业。GPU 完成回执位于 `RUN/single_seed/GPU_COMPLETE.json`。CPU 汇总入口为 `sr_rule_speed/single_delivery.sh PYTHON RUN`，分析和交付文件写在 `RUN/analysis/single_seed/`。训练种子固定，效应区间基于题目抽样，历史干预另按冻结的锚点报告。

第三个作业（名称以 `-extra-0` 结尾）也可申请单卡，只领取计划中标为单卡的评测和探针任务。其余两个双卡作业可继续并行执行正式训练和 E1 干预。GPU 任务全部完成后，工作进程自动提交一次 CPU 汇总作业。如果调度器拒绝提交，工作进程用当前节点的 CPU 完成汇总。
