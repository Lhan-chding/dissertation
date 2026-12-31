# 第 4 步后的冻结诊断

这次比较只使用旧 DEV 与已执行的训练输入。原 v2 训练计划和模型保持冻结。MAIN 与正式探针不参与诊断。所有 worker 各用一张独立的 A100 80GB。由外层启动器在两台机器上核对账号已用卡数、确认卡空闲后设置 CUDA_VISIBLE_DEVICES，两端合计最多 5 张。

## 固定比较

第一项诊断复用 M50 第 24 步在三源图表授权的 32 条记录作为 D0。D1 删除证据段中的一句 “Use ReportBeta for cells of the requested report.”。H0 把 T 全表改成 R 的副本。H1 同时做以上两项。共新增 96 条，主读数是 D1 减 D0 的同题图表绑定命中率，另报显式图表证据、完整奖励和顺序分层。预设资源判断规则为 D1 净增至少 8 题且两种顺序各恢复至少 2 题，才将这一短句列为后续复核候选。三格均恢复 0 至 2 题时停止对这两项的局部试探。其他情形保留全部结果和原条件，按交互及证书情况解释。

第二项诊断以旧双源图表授权为 V0，三源原题 D0 为 V5。V1 只替换来源说明的最后一句。V2 只替换完整证据说明段。V3 将唯一报告在说明和标题中命名为 Report R。V4 直接使用原三源的两个带名报告块，其余从双源原题出发，将说明中的单份报告换成两份、Both 改成 All three，保留原证据说明。四种编辑各从双源起步，V1 至 V4 不逐级累加。共新增 128 条。以绑定数 ≥24、≤8 和中间值描述保持、低命中和部分保持。V4 同时改变标题、长度和报告数，不能单独识别来源数量。中间题面的完整证书奖励只作原评分器下的辅助读数。

两个诊断共用一次 M50 加载和同一份预先生成的 224 行清单。只在每道底题的图表授权下按原种子生成一条。程序先把 SHA-256 固定的原输入与诊断包核对，生成前逐位核验模型策略。各批次保留 intent 和 complete 回执。只有 intent 时先调查执行状态。失败回答保留，不按结果重抽。

第三项单独冻结 START。原双源与三源图表授权在同样的 32 个 DEV 根上各运行一次 G8，用每根原图表授权的 seeds[0] 作为组种子，共 512 条。旧单抽与新批量采样分别保存。另取前四步训练中 D3-C 的 12 组，复用第 1 步 3 组，补采其余 9 组共 72 条，按原 group_seed 与两臂的同一输入比较。DEV 按底题、训练按组报告，不把 8 抽视为独立底题。与旧 M50 单抽分开分析。

## 目录与回放

原目录结构见 README.md。另解压 SR_RULE_Step4_Codex_DEV96.zip 至 dev96kit，清单已固定。新增文件和本版 step4.py 放在 dev96/src/sr_rule_multisource/。Python 3.12 用 -P 和显式 PYTHONPATH 读取隔离模块。历史机保留原 pilot_run.py，生成机使用支持 start_only 的版本。两个 bridge.py 必须字节相同。审计和复核命令只用 CPU。模型、原始记录和完整产物保留在各自主机。

1. 在历史机执行 bash dev96/src/sr_rule_multisource/dev96.sh archive。回放 256 条旧 DEV 记录，核对首轮的身份、轨迹索引、输入和评分。完整旧复评分保存在 archive_rescored.jsonl。跨机只使用本次明确获准的匿名评分位与分类，按 reference32 顺序传入生成机的 dev96/anonymous.json。每行依次为 D0 评分数组、双源图表命中位、START 图表来源类别、START 的 T 命中位。D0 数组按 dev96.BITS 后接来源类别。两端校验固定摘要，拒绝截断、错位或意外字段。
2. 在生成机用原 kit 执行 CPU 训练复核。核验已提交的 8 次更新、1024 条训练评分和 192 条 DEV，输出 dev96/train_audit。各方向名额、开放的正关联组与实际同时采到两种来源且目标获奖率更高的组分别计数。各方向有重叠。
3. 先分别执行 verify，按照外部分配的单卡环境分别运行每个分片一次。四个分片都退出并完成后再执行 collect。完成 M50 分片后复查配额再启动 START。生成机如需 CUDA 兼容库，在实验进程单独设置 LD_LIBRARY_PATH。

```bash
export PYTHONPATH="$PWD/dev96/src:$PWD:$PWD/kit"
CUDA_VISIBLE_DEVICES="" env/bin/python -P -B -m sr_rule_multisource.dev96_train
bash dev96/src/sr_rule_multisource/dev96.sh verify
bash dev96/src/sr_rule_multisource/dev96.sh generate --shard "$SHARD"
bash dev96/src/sr_rule_multisource/dev96.sh collect
bash dev96/src/sr_rule_multisource/dev96_start.sh verify
bash dev96/src/sr_rule_multisource/dev96_start.sh generate --shard "$SHARD"
bash dev96/src/sr_rule_multisource/dev96_start.sh collect
```

SHARD 取 0、1、2、3。主诊断的 scores128.jsonl 由已核验的 32 条旧匿名评分和 96 条完整新复评分组成。effects.json 使用原包 readout.py 的 analyze 函数。new224.jsonl 包含全部新 M50 评分，vs_dual.json 与 step4_paired.jsonl 保存配对表。START 结果分开存入 dev96/start。开发集诊断不用于挑选正式端点。
