# Aurora V2 — 独立开发总控

2026-12-12：作者确认恢复新模型开发。V1 R01–R07 内容及文件整合完成，实际投稿条件仍由作者落实。V2 不修改 V1 模型、权重、归一化、实验或稿件。诊断证据见 [D0–D8 与 Stage 5a](../paper_modif/Second_revision/Model_Diagnostic/DIAGNOSTIC_PROGRESS.md)。

## 当前阶段：5b.2 全量数据构建

| 阶段 | 目标 | 状态 |
|---|---|---|
| 5a | 数据可行性 | 已完成 |
| 5b.1 | SSUSI 原生支持网格、几何留出、原始 OMNI 配对；检查产品元数据 | 实际138/138试生产完成，通过 |
| 5b.2 | 依据试生产结果固定原生 QC/单位，建立全量开发数据，认证或生成对应 OVATION 先验 | 代码已提交，待服务器执行 |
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


## 5b.1 实际试生产验收及 5b.2 实施（2026-12-12）

实际报告 stage5b_summary.json：369677 bytes，SHA256 b3b34643a53067eefb577e2d9ae191509f5cdc9b0c1c98ffd7dc7314025623ff；UTC 2026-12-12T03:32:52.715557+00:00；script SHA256 4e50303ef84d9d8247d3132911bc8604de98b33116e85d4a232f6db3ff51f7a9；Stage5a SHA匹配。完整JSON已读取并逐记录重新聚合。status pilot_complete、errors=[]、23月、138个不同case/source SHA/NPZ SHA、reserved_years_opened=false。试生产计数与5a候选4497/5003一致。服务器报告包含NPZ读回检查后成功记录，不等同于本地重开原数组或所有科学质量已认证；自测终端未单独返回。

| 指标 | train 2006-02–12 | validation 2007 |
|---|---:|---:|
| 试生产 | 66/66 | 72/72 |
| 三种几何Mask均合格 | 65 | 72 |
| 原始OMNI完整配对 | 42 | 49 |
| 两者同时合格 | 41 | 49 |
| 共同原生支持有效网格像素 | 244431 | 273411 |
| 有效零值比例 | 83.9660% | 85.8045% |
| flux>=1 比例 | 6.5524% | 5.1999% |
| 超旧cap像素数 | 969 | 862 |
| 超旧cap比例 | .3964% | .3153% |
| 最大通量 | 145.81442 | 75.85554 |
| OMNI全五字段有效ticks | 88398/96192 | 97459/105120 |

23/23原始HRO2 CDF均成功解析；全部月份Epoch计数与完整5min日历一致，但值有缺测（91.90%/92.71%五字段tick有效）。47个acquisition因原始tick无效未配对，不插补。一个低支持129格、全零的acquisition无任何合格Mask；保留盘点，排除监督（不按强度筛选）。其他137个各3固定目标。训练66个均为F16软件rel_8_2_0、产品0106、文档0124；revision000 65个、001 1个；验证72个revision000。训练抽查校准表V02R06、验证V02R07，均E0019：年度与校准版本差异可能混杂，不称完全同一校准；全量记录版本并报告各组。能量通量单位均ergs/s/cm2；UT_N标题证实非零代表swath支持；原生负值/MLT异常排除计数0。元数据有DATA_QUALITY_GLOBAL、PROTON_FLAG_NORTH及NORTH_DATA_QUALITY（边界质量，不是像素通量旗标）。本轮报告只含旗标元数据，不含实际旗标值。较旧APL EDR格式说明v1.4.8（镜像 https://studylib.net/doc/6773111/edr-aurora-data-file ，Aurora表）说明质子标记0/1和global bit9 pointing unknown；不能冒称已核对精确0124完整文档。

OVATION：2006开发月10个旧数组头可读，3月无数据；2007年12个月缺旧月数组。旧数组没有完整认证UTC/MLT坐标，不沿用作V2先验。

**5b.1通过，开始5b.2全量构建，不再重复试生产或历史审计。** 新脚本 [scripts/stage5b_full.py](scripts/stage5b_full.py) 提交 e562222cdfdf313c6b8724bff78f3b06526e6958，blob f969b9892b5d3fcd551278e15423fbc3f4ec60e4；代码读回一致，尚未在真实服务器执行，需先自测。单独输出 5b_full_qc，不使用旧 --full 原型。校验pilot SHA，完整候选数与5a一致才读通量；不打开保留年度。SSUSI每条读取产品/单位、起止时间及orbit metadata、实际global flag，保守选global=0；原生有效电子通量仅保留proton=0，1或未知标记排除，按原native中心格聚合；边界质量不用于通量过滤。不声称所有proton=1电子反演必然无效，这是V2保守电子目标定义，记录排除数量、产品校准版本、异常原因。要求产品0106、文档0124、软件rel_8_2_0、原单位及时间/orbit一致，未见版本不自动接受；保留高值而非按峰值删除。每条至少一个几何合格Mask才落盘；按宽度分别记录可用数，不要求全部3宽才能成为训练候选。固定Mask用于验证/后续训练动态构造。S/Q不直接输入模型。OMNI沿用原始严格配对，不填缺。

V2新先验：对所有严格OMNI配对且有合格Mask的开发acquisition，计算区间内每个有效5min tick的瞬时Newell Ec，再取均值，以acquisition midpoint及该Ec调用仓库现有diff+mono electron energy flux OVATION模型生成一张图。不是逐时地图的平均、不是历史4h加权先验或V1原结果复现；这是新开发初始基线，避免重建多年分钟级cube。通过返回MLAT/MLT坐标验证纬度方向；当前实现mlts=linspace(0,24,96)，含重复周期端点，合并首尾均值后周期插值至0..23.75h每0.25h，记录接缝差和非负处理；不直接把同形状数组当成同坐标。只用可信服务器现成premodel pickle，记录系数/实现SHA；若不存在/失败不生成旧目录文件、不用假的先验，prior为NaN且状态明确，直接观测模型仍可使用。太阳风/先验依赖的对照必须在同一配对子集上重评。该协议没有4h历史记忆，属于候选先验设定而非最优物理模型。

运行（项目根）：
```bash
git pull --ff-only origin main
python -B aurora_v2/scripts/stage5b_full.py --self-test
python -B aurora_v2/scripts/stage5b_full.py
```
输出默认 /home/docker/data/private/AuroraData/aurora_v2/5b_full_qc/。只返回 stage5b_full_summary.json；manifest.jsonl（每候选一行，包括拒绝项）、每月原始OMNI NPZ和逐观测NPZ留服务器。缺失prior/solar用NaN和manifest状态标识，不作为模型实际数值输入。输出不可覆盖，磁盘门槛3GiB，未实现断点续跑；若中断用新 --output-root。暂不训练、不拟合scaler、不自动下载、不改V1。收到报告后优先核对QC排除比例/异常、可用Mask、先验成功数及校准版本，直接构建Stage6数据加载/模型，避免无目的反复审计。若完整先验未就绪，可先推进不依赖先验的直接U-Net；不能以不同数据子集比较残差和直接模型。full_complete仅表示全量构建完成，不代表最终模型有效或全部数据已完成独立科学校准。
