# SR-RULE-FEEDBACK-20261215 实现与验收

只读引用 12 月 7 日的单种子生产目录。新包的 SHA-256 为 `d4e20bc07d497c8f864830fea8102ae532f0b03f673e2ef003ed35741d1e0841`。随包的历史说明仅用于核对。数据目录与代码分离，以下相对路径均从新部署根开始。

| 新入口 | 复用实现与边界 | 产物 |
| --- | --- | --- |
| `assets`、`audit` | registration 重新验证基础快照、父适配器、R24 与历史档，scorer 按请求复核旧答 | resolved_bindings.json、ASSET_AUDIT.json |
| `inputs` | runtime.data 按生产槽构造 D/E/P 并单独记录策略与 KL 掩码，保留 G8 流 | training_design |
| `panels` | 冻结 DEV、MAIN2、代号、映射、桥接和干预题，核对去标签后的世界和查询 | panels |
| `train` | 复用 training_backend 和原生优化器，首批回放、原子提交、缺失历史状态重放 | paths、restored |
| `evaluate` | 复用生产生成与解析，独立记录内容失败与技术缺失 | evaluation |
| `mechanism` | 复用候选概率与探针，按同一 M50 前态分叉，TRUE 先核验 | mechanism |
| `dispatch` | 读取本轮 CSV，锁定依赖、预算与阶段，整对 GPU 训练，单卡分片评测 | queue |

所有命令在新部署根执行，使用原 ssvc-py312 解释器和旧部署根的 PYTHONPATH。旧代码、输入和历史结果禁止原地修改。新运行目录只绑定同一基础快照、两个 11031-R 起点、训练种子 2026120711。分支 11032 只出现在历史桥接。实际验收以各阶段机器回执为准。

## 部署和阶段交接

集群根目录为 `/projects/_ssd/varunssd/louis-ssvc/sr_rule_feedback_20261215`，权重、恢复状态、评测与机制输出位于同名的 HDD 项目目录。使用 `sr_rule_feedback/launch.sh` 进入集群已有的运行环境。新执行包解压在 `SR_RULE_Codex_20261215`。原生产实现仍在同级 `sr_rule_mechanism_20261207`，无需复制模型和旧实验。若另建新部署，先建独立的 run 目录，按以下顺序执行。勿在已完成的运行上重复初始化。

1. 在独立 CPU 作业上分别执行 `assets`、`inputs`、`panels`、`audit`。面板完成后执行 `mechanism freeze`。这五项的回执齐全后执行 `registry`，冻结 1,930 个可调度任务及科学定义。配置与协议均来自原包。
2. `cache` 导入已验证的 DEV 和 A 任务部分 PRE。用 `precompute` 准备旧训练的分批统计并验证 E1、策略掩码与历史缓存的接口。实际恢复始终读取相应的完整状态。没有可用的完整中间权重时，按相同路径从上一个完整权重恢复偶数步。恢复成本独立于 1,216 步正式训练预算。
3. 用 `submit` 申请三个双卡作业。第四个作业仅申请单卡做评估和测量。在队列有余量且有对应真实回放通过时，单卡可先为同任务、同父、同臂的已冻结旧 24 步状态做 MAIN2。早期调度记录在 `EARLY_EVAL.json`，其他任务仍等待全部回放及中断对照。上限为 2 + 2 + 2 + 1。提交按工作目录、槽位、QoS 和 GPU 数识别现有作业。共享文件锁保护任务权，训练每步原子提交，分支恢复 AdamW、调度器和 RNG。已有锁的单元不会重复启动。
4. 三个双卡槽中的前两个优先训练，第三个优先恢复和 E1 更新。单卡任务可在双卡槽并行领取。任务按可执行依赖分配。第一阶段的 8 次回放是新增训练的必要条件。两次尝试均失败的单元连同依赖它的单元隔离，原始记录保留。成功完成的单元无需再次提交。P2 阶段进度回执写入后转入后续阶段，报告使用独立 CPU 作业。
5. 作业最长 72 小时。到期前由 Slurm 发送 USR1，停止子进程，重排原作业并从持久化进度接续。节点抢占另由集群 REQUEUE 机制处理。控制器会在任务交接时检查缺失的槽位，通常间隔至少五分钟。全部任务完成后自动提交 `delivery FINAL`。控制器在一小时内最多尝试两次异常重启。全部控制进程丢失、配额不足、硬件长期不可用或科学验收失败时，记录保留，不能保证无人值守修复。

运行 `bash sr_rule_feedback/launch.sh progress` 查看已落盘计数，同时用 `squeue --me` 确认实际队列。看 `run/queue/logs` 的单元日志和 `run/queue/failures` 的重试记录排障。确认没有活跃执行进程后，可在原目录用 `submit` 补齐双卡槽，回放通过后可用 `submit --full` 补齐评估槽。此操作不清除既有失败和完成记录。不得通过伪造完成文件越过回放。

本次首批 GPU 分配前，按用户补充的无人值守需求增加了自动接续模块。原设计文件保留，`CONTINUATION.json` 绑定调度器变化及后续统计模块。生成数据的代码、计划、请求、历史引用和训练矩阵均不变。新部署在 `registry` 时已使用更新后的调度器，不需要再做这次部署的版本衔接。

## 验证和交付

设置 `SRRF_PLAN` 和 `SRRF_BUNDLE` 分别指向两个解压包的根目录，运行 `python -B -m pytest --import-mode=importlib sr_rule_feedback sr_rule_speed`。本地合成数据只检验数据流与统计过程。集群 CPU 作业 `requeue_check` 仅对其自身做一次重排，验证同一作业号的持久化游标能否恢复。真实 GPU 回放另以八个 `queue/done/replay-*.json` 为准。

阶段压缩包 `PREVIEW_PROGRESS.zip`、`P2_PROGRESS.zip` 与最终 `SR_RULE_FEEDBACK_RESULTS.zip` 分开生成。仅完整结果可生成最终版。包内保留注册表、程序、评分及原始定位信息，权重和原始 token 文件继续保存在服务器。使用统计结果时以共同 MAIN2 面板为准，旧实验的结果只用作历史参照。
