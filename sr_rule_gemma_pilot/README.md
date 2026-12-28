# SR-RULE Gemma 单种子预实验

在集群原工程旁使用独立目录 `sr_rule_gemma_20261228`。以下所有命令从新目录执行。勿在历史目录运行或写入。冻结输入、模型和生成数据留在项目内部，不进 Git。

| 资产 | 处理 |
|---|---|
| 12 月 28 日执行包 | 原样使用 SHA256SUMS、locked、pilot、run_pilot、check_masks、budget。只调用 166 个 pilot 请求，不导入历史任务图。 |
| 原训练工程 | sr_f6 的 FP32 批采样内核、前缀停止、逐 token 原始与采样分布对照、sequence_loss，旧评分器和来源分类，原生优势、掩码、数值检查、优化器和 RNG。 |
| 新接口 | preflight 对照 b0、实际图文编码和 CPU 回归。backend 固定 Gemma 快照、模板、LoRA 和轨迹身份。step 逐条回算及独立分叉、恢复。 |
| 调度与交付 | 旧 QoS 与单卡资源设置，使用 kit 的独立文件锁和阶段门槛。diagnostics、collect 核对轨迹、评分和单步凭据。 |

## 首次部署

需要原集群的同级 envs/ssvc-py312、sr_rule_feedback_20261215、sr_rule_mechanism_20261207 和 sr_f6_code_b7e7b06。当前目录应有本代码目录、kit.zip、logs/、snapshot/。模型为 google/gemma-4-E2B-it 的 4adf15748de9e1a0097b6274cee9c15836c41c37，七份运行文件的 SHA256 见 backend.SEAL。勿复用其他模型或版本。部署时只取这七个文件。

```bash
set -eu
umask 077
py="$PWD/../envs/ssvc-py312/bin/python"
echo '12e25b7e762b6fdce227d6164c224890bcf83b5944a17796af83a502f108a282  kit.zip' | sha256sum -c -
"$py" -B -m zipfile -e kit.zip kit
(cd kit && sha256sum -c SHA256SUMS > ../logs/integrity.log &&
 "$py" -B tools/locked.py && "$py" -B tools/test_offline.py &&
 "$py" -B tools/pilot.py prepare --out ../prepared)
bash sr_rule_gemma_pilot/launch.sh cpu
```

离线测试中的模拟答案不参与分析。项目已运行时，优先查 `squeue --me`、`logs/`、`pilot/parts/` 及 `pilot/audit_*/errors.json`，不再提交成功位置。首次运行使用 `sbatch --parsable sr_rule_gemma_pilot/launch.sh`，只启动一张卡。中断后仅在作业已退出且协议完全相同的情况下，同一命令可读取原子提交的 parts、traces 和 U 的 COMMIT。存在未提交的 ADAM 标志时停止，禁止再次优化。若原始样本因设置变化须作废，须先回报。

## 验收和归档

在 launch.sh 相同的 Python 环境和 PYTHONPATH 中执行。用新路径接收紧凑回传内容。单卡、六卡、七卡仅是成本敏感性场景，不会新增作业。

```bash
"$py" -B -m pytest -p no:cacheprovider --import-mode=importlib -q sr_rule_gemma_pilot
"$py" -B -m sr_rule_gemma_pilot.collect "$AUDIT" "$RETURN"
```

AUDIT 指向驱动生成的单个 audit 目录。核对缺失键、D0 门槛、每项技术证据、两侧原答和 Slurm 账单，另附中文报告、实际成本和问题记录。大文件按 ARTIFACTS.csv 逐项取回并复算 SHA256。g0.pt 只有初始 LoRA，U 的 state.pt 含独立策略、冻结参考、Adam、scheduler、RNG 和步号。服务器保留原始图文张量，回传记录保留原文和 token。预实验终点不自动进入正式训练。

### 断开本机后的自动归档

将 GPU 作业号追加到 `logs/submissions.txt`，核对没有重复依赖后执行一次
`sbatch --parsable --dependency=afterany:$GPU_JOB sr_rule_gemma_pilot/return.sh "$GPU_JOB"`。
CPU 作业沿用老师的特殊 QoS 和 lhan- 前缀。输出位于 `return_<CPU 作业号>/`，
包含 ZIP、SHA256 和 evidence 目录。若有 failure.log，归档仅用于排错。
CPU 作业没有采样、优化或提交下一轮的入口。服务器作业不依赖本机保持在线。
后续正式训练须另行授权，优先考虑每作业双卡并行独立分支，按实测吞吐和实时额度排程。
