# Gemma B 双臂正式实验

2026-12-30 按研究者授权执行 24 步。仅 B，google/gemma-4-E2B-it，revision 4adf15748de9e1a0097b6274cee9c15836c41c37，训练种子 2026120711。计划 SHA256 为 7162a3c7e59ddf26544d349dbe628a23dc1ebaf925dbe4a5c861a12110561f43。工程目录为 sr_rule_gemma_b24_20261230。原始 v2 两任务预检 HOLD 单列保留。沿用随后通过 BILATERAL 与单步工程验证的 G4F 公开输入适配（完整图表加数值标注，公开 JSON 模板标明系列），保留原冻结题位、图中数值、冲突、随机流、原生评分与自由生成。与 Qwen 输入呈现有差异，结论限定在该接口。无 G6 选择器或探索混合。

按 v2 事前规则，G4F DEV 图表与报告各命中 26/32、6/32，相差至少 4 题，因此单侧为 MZERO_C（只保留报告侧策略项）。两臂同一 g0 及冻结参考，同一 b0 输入表；每步 16 组，每组 8 答，全保留 KL，除数 128。首批使用身份已核验的 G4F 实际 128 答及原生轨迹，各自全新 AdamW，不使用预实验更新后的任何模型状态。每步按该臂最近的参数采样，保存与复载验证完整状态。单侧与双侧开放名额不同，解释为增加图表侧反馈的联合效应。

START、M50@24、MZERO_C@24 使用 v2 分层固定 MAIN2 128 根题，两侧各独立两抽。唯一主比较是 M50 减 MZERO_C 的 Q_ind（逐题两侧绑定命中率相乘再平均）。同根题跨臂配对，四层内重抽 10000 次，统计种子 2026120791。95% 题间区间下界大于零支持正效应。同步报告相对起点、Q_pair、方向、偏好、指令敏感性、严格全对、格式和未分类。单种子，不作多次训练推断。保留负面结果，不按中途分数改变实验。

## 执行与恢复

- 在新目录复制只读 G4F kit，复用受校验的 snapshot。prepare.py 消费原始 v2 kit、G4F 回执和 v3 plan.py，生成独立 plan。补充 plan/img 到本次 kit/locked/data/img，同名逐字节核对。
- 启动前锁定代码 CODE.sha256，运行 bash sr_rule_generalization/formal/run.sh register 完成 CPU 测试、原生评分回归及全部编码核验。将 CODE.sha256、plan/plan.json、registration.json 三项登记为 REGISTER.sha256，外部留存。submit.sh 只提交两臂并行与独立 START 评测，不触及旧矩阵。
- 单卡每次只运行一个 worker。首次 16 组的历史 trace_file 指向原始生成证据，本次按原 SHA 复制并复算。之后保留每个键的张量、原始采样与评分。重启前先查作业和锁，已完成的回答按键恢复。发现未提交的 Adam 意图则停在该步核对，禁止重复优化。
- 终点评测完整后运行 bash sr_rule_generalization/formal/run.sh audit 新结果路径，执行原 verify_slots、gemma.py analyze 及分解。模型和私有数据留在项目内。
