# Aurora V2 — 独立开发总控

2026-12-12：作者确认恢复新模型开发。V1 R01–R07 内容及文件整合完成，实际投稿条件仍由作者落实。V2 不修改 V1 模型、权重、归一化、实验或稿件。诊断证据见 [D0–D8 与 Stage 5a](../paper_modif/Second_revision/Model_Diagnostic/DIAGNOSTIC_PROGRESS.md)。

## 当前阶段：5b.1 数据试生产

| 阶段 | 目标 | 状态 |
|---|---|---|
| 5a | 数据可行性 | 已完成 |
| 5b.1 | SSUSI 原生支持网格、几何留出、原始 OMNI 配对；检查产品元数据 | 代码已提交，待服务器试生产 |
| 5b.2 | 依据试生产结果固定原生 QC/单位，建立全量开发数据，认证或生成对应 OVATION 先验 | 待5b.1 |
| 6 | 最小真实域直接通量 U-Net、残差 U-Net及简单基线 | 待数据门槛 |
| 7 | 无旧硬上限的通量表示、峰值/差分损失控制对照 | 待6 |
| 8 | 同数据/同预算 FiLM 有无条件对照 | 待7 |
| 9 | 显式观测条件扩散及概率预测检验 | 待确定性基线 |
| 10 | 冻结模型后2008独立评价，2009后备 | 未开启 |

预定时间划分：2006-02–12 train（4497候选）；2007 validation（5003）；2008 reserved test（5039）；2009 reserve（4910）。2005及2006-01排除训练和调参；2008/2009不读取通量或统计。候选数不是最终合格样本。Stage5a 抽查69次通过基础网格检查，23开发月预期NPY缺失，不能当作原始CDF不存在。

## 5b.1 实施

脚本 [scripts/stage5b_prepare.py](scripts/stage5b_prepare.py)，初始提交 edbb075e25d58e10672cf5c9cff9fcdf2a4769aa，最终代码提交 8cf6cdc577c9352154b5c575255c9fd8b2860cd0，blob a39c24e156dd59b0bfefb7eccf39c45bbf16be37，读回一致。逐样本NPZ落盘前验证flux/observed/native_count/holdout/solar往返一致，元数据签名包含产品版本相关属性。默认23个月每月最多6次、按时间选取、间隔至少24h（最多138次），不按通量挑选；不是重新做5a盘点，而是保存真正的训练候选数组。只读取2006/2007开发月份通量。复用已经验证的SSUSI中心格网及 acquisition 去重/时间解析；对 masked/fill、有限性、UT_N>0、非负和坐标做基础筛查，原生负值在聚合前排除，真实零值保留。对有效原生像素平均，未观测为NaN，保存 count 和 S。产品单位、版本和质量旗标属性记录供下一步解释；未擅自猜测未知旗标的含义。未经此检查不得声称最终科学QC通过。高通量不因旧归一化上限被剪裁。

固定几何留出：60–80 MLAT、1/2/4 h MLT，周期边界、覆盖至少50%、目标至少20格且保留至少20格；SHA256 case/width 固定随机种子，按覆盖选取，不用目标亮度。每次训练后续动态掩码，试生产固定掩码用于确定数据接口与评价复现。S和Q只作构造/监督，模型仅输入 K=S&~Q 和 where(K,flux,0)；原生未测不作为0标签。没有合格宽度的观测仍保留并记录，不冒充成功样本。

OMNI：从本地 HRO2 5min 原始CDF读取 Bx=BX_GSE、By=BY_GSM、Bz=BZ_GSM、V=flow_speed或V、P=Pressure。按真实Epoch对齐完整日历5min格，检查非重复、严格单调、UTC对齐；原始缺失保留NaN，使用CDF validity/fill属性及宽物理边界，不插值。每个EDR只在闭区间内所有期望tick五字段有效才记录配对均值（至少2 tick）；缺CDF/多版本/无效/缺tick记录明确状态，不用假条件。配对失败样本可为无外部条件直接模型候选，不能直接用于FiLM/依赖OVATION分支。OVATION旧月数组只核对头信息，尚不认证时间轴、方向或生成协议，不作为V2先验；下一步确定逐事件时间平均并验证统一网格。无网络下载、无训练、无scaler拟合。

## 运行与交付

从项目根运行：

```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage5b_prepare.py --self-test
python -B aurora_v2/scripts/stage5b_prepare.py
```

默认输出 /home/docker/data/private/AuroraData/aurora_v2/5b_pilot/，分 train/validation 和月份保存逐观测NPZ、omni_raw.npz、单个stage5b_summary.json。只返回该JSON，不上传NPZ或完整源数据。输出目录必须新建，拒绝覆盖历史目录；中断后选新 --output-root；默认未实现断点续跑。若Stage5a报告迁移可用 --stage5a 指定原文件（SHA必须一致）；--cdf-root/--edr-root支持明确路径。不要现在运行 --full；先核查pilot质量和配对成功率。全量选项是后续扩展接口，不等于训练授权。

验收：合成自测成功；候选计数与5a核对；两split成功落盘；验证S/Q/K及原生未观测NaN；检查产品单位/旗标、失败原因、23月CDF源和配对覆盖、OVATION先验候选。pilot_complete只代表试生产流程完成，不能证明产品QC和数据域适应已完成。代码读回核验；本地尝试下载精确提交源文件时DNS解析raw.githubusercontent.com失败，未执行Python自测。当前尚未在真实服务器或NPU执行，无新结果；必须先运行服务器自测。V2所有结论以服务器报告为准。
