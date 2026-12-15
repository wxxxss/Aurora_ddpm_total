# Aurora V2 — 独立开发总控

2026-12-12：作者确认恢复新模型开发。V1 R01–R07 内容及文件整合完成，实际投稿条件仍由作者落实。V2 不修改 V1 模型、权重、归一化、实验或稿件。诊断证据见 [D0–D8 与 Stage 5a](../paper_modif/Second_revision/Model_Diagnostic/DIAGNOSTIC_PROGRESS.md)。

## 当前阶段：Stage 10通过，第一版V2冻结；转入证据与论文整理

| 阶段 | 目标 | 状态 |
|---|---|---|
| 5a | 数据可行性 | 已完成 |
| 5b.1 | SSUSI 原生支持网格、几何留出、原始 OMNI 配对；检查产品元数据 | 实际138/138试生产完成，通过 |
| 5b.2 | 依据试生产结果固定原生 QC/单位，建立全量开发数据，认证或生成对应 OVATION 先验 | SSUSI构建通过；84行身份隔离，6456先验全部修复通过 |
| 6a.1 | 首个真实域直接U-Net及同样本插值基线 | 88轮完成，最佳68轮，开发验证通过 |
| 6a.2 | 多年度真实观测扩容 | 29640新增观测，验收通过 |
| 6a.3 | 扩容训练及等预算对照 | 88+20轮完成，2015改善，结构瓶颈仍在 |
| 6b.1 | 新年度先验及同配对基线 | 15097新增先验及基线评价全部完成 |
| 6b.2 | 先验/残差U-Net配对子集严格比较 | 三组均完成，当前先验无稳定收益 |
| 7 | 物理通量与空间差分损失四组消融 | 四组完成，C1结构候选，收益有限 |
| 8 | 同配对FiLM条件及常数控制 | 两组完成，微弱收益，暂不强制输入 |
| 9.1–9.2 | 显式查询掩码真实域残差扩散训练与采样 | 30轮完成，CRPS和高值改善，点RMSE及覆盖不足 |
| 9.3 | 概率校准、采样敏感性、独立点产品 | 完成，冻结10步64成员与校准参数 |
| 10 | 冻结2016部分年度及2008历史未见年评价 | 双年度完成：480次/1440扇区；2009保留 |

当前冻结时间划分：2006-02–12、2010–14 train（29145合格观测）；2007/2015 validation（4895/4924合格观测）；2016年1–8月时间外推测试（192次）、2008历史未见年度测试（288次）已完成冻结评价，2009后备仍未开启。2005及2006-01排除训练和调参；2008/2016仅冻结测试访问，不再用于调参。原始候选数不是最终合格样本。Stage5a 抽查69次通过基础网格检查，23开发月预期NPY缺失，不能当作原始CDF不存在。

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


## 5b.2 全量报告验收与 Stage 6a 实施（2026-12-12）

服务器返回 stage5b_full_summary.json（106271 bytes，SHA256 fd53b43fbbac46df0ac206d6eb04d1e63e9908f2c471a4faa1f52a3ae50133f0），UTC 2026-12-12T06:18:14.947504+00:00，script SHA256 2fd0b64e249883e55eea10ecb5877d66f793515fb8dc4ba1354e9c07ae082d3d；manifest 9500行、SHA256 46f290887f2af957c46a1755fe8e8c3b023e0a665686c1dc348202df5426278e，NPZ总81240111 bytes。已读取完整报告并重聚合23月计数。status full_complete、errors=[]、reserved_years_opened=false。实际通过的只是预设数据筛选及NPZ构建，而不是已经认证所有极端通量或先验。

| 指标 | Train | Validation |
|---|---:|---:|
| 候选 | 4497 | 5003 |
| prepared | 4465 | 4943 |
| all three masks | 4463 | 4942 |
| 1/2/4h | 4465/4464/4463 | 4943/4942/4942 |
| 无电子支持 | 10 | 8 |
| 无合格Mask | 22 | 52 |
| 完整OMNI配对 | 3140 | 3382 |
| prior failed | 3140 | 3382 |
| native basic | 167684140 | 185621667 |
| native proton one removed | 13780208 | 13397404 |
| native retained | 153903932 | 172224263 |
| supported grid pixels | 16209783 | 18081433 |
| zero pixels | 14083282 | 15926872 |
| flux>=1 pixels | 778801 | 725544 |
| >V1 cap pixels | 18313 | 13576 |
| max flux | 258.365753 | 78.586365 |

9500个global flag均0；无processing_error；共9408 acquisition及28219个固定有效扇区，扇区不是独立观测。训练/验证校准V02R06/V02R07，不更改年度划分。以上为报告重聚合，未直接重开服务器9408 NPZ。**SSUSI监督数据门槛通过；OVATION先验未通过**，不能把full_complete解释成6522先验成功。保留既有数据，不重跑NetCDF或CDF，不重写历史manifest。

### 先验专项修复（5b.2补项，与6a独立）

源码确认 auroramaps/ovation.py interp_wedge 的 this_mlt 是 mltgridN 行视图，对>12h原地减24；不同纬度行会出现不同表示，旧V2 regrid要求全行完全一致/单调，存在确定的兼容性缺陷。原始每条prior_error仅在服务器manifest，不在本次汇总，故实际6522失败是否全为该原因尚需日志验证。新 [scripts/stage5b_repair_prior.py](scripts/stage5b_repair_prior.py) commit 4c974cd274c34686da14b2678674d035b8b09862，blob 376d4a5f88ccd10e2f47adb3dc9351feeff1a8ac：按行验证坐标与已声明列顺序在模24下等价，接受精确0..24重复端点或标准0..23.75网格，旧端点合并协议不变。不修改V1 OVATION源码；仅进程内替换V2 regrid helper。固定现有系数SHA及实现SHA；读取原manifest失败直方图、检查原始NPZ SHA及重配对均值，用保存的原始月OMNI NPZ；每split首/中/末3个共6探针全部成功才生成全部6522 prior sidecar。独立目录5b_prior_repair，保存prior_manifest.jsonl及prior_repair_summary.json，绝不覆盖原NPZ。若探针失败记录traceback，不重复全量尝试。直接U-Net不依赖此补项，可以继续。

### 6a 首个真实观测域直接模型

新 [scripts/stage6a_direct.py](scripts/stage6a_direct.py)，初始commit 474e1ae0d502ccadba35e0aad0a27d579912cd25，最终commit a3dcb9b1c0dcfaac58924eb95c99744c777f1f17，blob d0f44cad167a4f9c7f56f208a0b3343de0607de9，读回一致。当前只训练direct，不假装已有残差模型或独立测试结果。无solar/prior输入。模型5通道：log1p(known flux/1物理单位)、K、MLAT归一化坐标、sin/cos MLT；32/64/128/256 U-Net，两层3x3卷积每块、GroupNorm8、SiLU、三次2倍平均池化及nearest上采样+skip，MLT卷积用末首列拼接周期padding，MLAT零padding。输出softplus得到非负log通量，物理反变换expm1，无旧8.94硬上限、无拟合scaler。每epoch每acquisition在有合格宽度中等概率选宽度、在合格center中等概率选center，seed由epoch/case哈希固定，目标几何不看亮度。模型只见K与已知值、坐标；原生未测用0作计算占位但无监督；Q-only per-acquisition mean log-MSE。先用简单损失，Stage7才控制比较物理/差分损失。AdamW lr3e-4 wd1e-4，batch16，20epochs，float32，grad clip1，seed20261212，非有限损失/梯度/预测失败退出；NPU确定性不保证逐位复现。

数据加载先认证冻结summary/manifest、每个NPZ SHA、S/count/NaN/坐标、固定mask几何及动态候选可用性；内存缓存仅必要数据，严格隔离2008/2009。验证按2007每月24个满足三宽的观测等间隔序号选取，共288acquisition/864扇区，固定用于epoch selection与同样本零值及周期MLT linear interpolation+nearest fallback对照。最佳epoch按物理RMSE（acquisition等权）选取。输出全288的逐扇区数据、按宽度及总体RMSE/MAE/bias/peak error/peak ratio/strong RMSE/within-Q edge MAE/edge ratio及指标可用样本数。5000次acquisition级bootstrap对direct-minus-interpolation作描述性区间，验证集也用于模型选择，不是独立或storm-cluster推断。最佳权重另评价全4943验证观测14827固定扇区（model-only，不与小子集插值平均直接比较）。原V1不参与新模型训练；其历史RMSE不能与新年度直接比较。残差/先验模型待先验验收后用同训练预算、同配对子集比较；不提前启动Stage7–10。

运行（项目根）：
```bash
git pull --ff-only origin main
python -B aurora_v2/scripts/stage5b_repair_prior.py --self-test
python -B aurora_v2/scripts/stage5b_repair_prior.py
python -B aurora_v2/scripts/stage6a_direct.py --self-test
python -B aurora_v2/scripts/stage6a_direct.py --smoke --device npu:0
python -B aurora_v2/scripts/stage6a_direct.py --device npu:0
```
prior修复失败仍可运行6a，但必须先通过6a自测和smoke。smoke默认独立stage6a_smoke目录，仅8+8样本1epoch，不能当科研结果。正式输出stage6a_direct/stage6a_summary.json，自动纳入同corpus prior_repair_summary（若存在），只返回这一个JSON；权重及逐扇区记录留服务器。若smoke失败返回smoke的summary，不启动全量；若自测失败无JSON则返回报错。输出不覆盖，暂未实现断点续训，需新--output-root。所有代码经GitHub读回，当前本地DNS无法下载精确源（curl raw.githubusercontent.com失败），未实际执行Python自测或NPU训练。后续以服务器真实结果决定，不宣称新模型已改善性能。


## 6a 首次运行阻塞、身份保护修复及扩大训练预算（2026-12-12）

收到 stage6a_summary.json SHA256 d232166c7f5990d5cf5dcf6d0c76e2e959e3b17c9b2e9fbbe01d8777036bcbad：blocked，history=[]，0 epoch；prior_repair_summary.json SHA256 a57bbbcb8eef98e2607b97dd4fef8bbf54d13692a1cbbe01306bc1b9df4cba05：blocked，probes=[]，0 probe。两者通过原summary/manifest SHA校验，但均在9500行且case唯一的组合检查失败。实际manifest未返回，不能确认冲突数或具体原因。源码中catalog以(start,end,orbit)区分采集，而case_name只以(start,orbit)命名，存在不同end共享case及NPZ路径、后写覆盖风险；此前未检查这一点是V2构建代码缺陷。不得单纯取消唯一性检查或随意选其中一个覆盖文件。

新增 corpus_identity.py commit 82adef4ff4dcdf6a08854425666b575196ee7a81，blob 4c6f4f4db2f56e596aea52b931b575529a971726。保留原冻结manifest和NPZ，不重跑5b.2。严格检查9500行、split候选4497/5003、prepared4465/4943、paired3140/3382、原SHA、时间/路径隔离；同case所有冲突行整体隔离（包括未prepared行），记录原始source、起止、SHA、冲突组、排除后各split数量，不读取歧义NPZ。跨split/month冲突或隔离超过95行（1%候选，初始保守安全门槛）仍阻塞；其余数据由下游逐NPZ SHA检查。保留原始数据并不意味着9408份文件均有唯一身份，实际保留数以本次新报告为准。后续如确有需要，只从相关原NC重建少数冲突样本，用包含end的新ID，不再重跑全量。

作者指出11个月与20epochs可能不足。20轮只是初始基线预算，不足以预先认定收敛。保持当前2006-02–12训练、2007验证、2008测试/2009后备冻结（均未读通量），避免一次改变训练域和模型预算。修订6a上限100epochs，至少40轮（若显式设更小上限则取较小值），ReduceLROnPlateau：验证物理RMSE相对改善阈值0.1%，patience8，factor0.5，minLR1e-6；early stop：至少40轮且连续20轮未达到0.1%相对改善；最佳checkpoint始终按精确最低验证RMSE，不以末轮替代。保存实际epoch、optimizer_updates、sample_presentations、lr和stop_reason。原batch16/AdamW/FP32/架构、动态geometry Mask、288验证观测及同样本插值对照不变。按隔离前4465计，20轮5580 updates/89300 presentations；100轮27900 updates/446500 presentations（动态重复遮挡，非独立观测）。这些是预算，不是训练结果。训练报告额外盘点本地F16目录中2003–04与2010–2026已有EDR-Aurora NC路径数，只看文件名，不读通量，不访问2008/2009目录内容；不保证数据存在或通过QC。多年度扩容待盘点和6a学习曲线决策，不将验证或测试年度挪入训练；后期如用2010+训练则2008/09为未见历史年份而非严格前向外推测试，另需更晚冻结测试期。建议后续固定验证集比较同训练预算、至少2–3个训练种子与学习曲线，再决定扩容和Stage6b。当前未认证最优epoch/数据规模。

修复6a commit af822655156e33c4ed71441a9713e4d181eb01c5，blob 843c467492bef3ceaa6b5b624d99f15cabec537f；prior修复 commit 2961a50795f48cb405e4bf82e213e4fc8d697de1，blob 5e67fd00091ee9550f7668f9f21ad252a6602bbf；两者共用身份保护，prior仅对保留的配对样本执行6探针后构建，不修改V1源码或原数据。默认新目录5b_prior_repair_v2、stage6a_smoke_v2、stage6a_direct_v2，保留旧失败日志，不覆盖。不支持断点续训。所有代码读回核验，未在本地/服务器执行新版本，自测及smoke为必要门槛。

```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage5b_repair_prior.py --self-test && python -B aurora_v2/scripts/stage5b_repair_prior.py
python -B aurora_v2/scripts/stage6a_direct.py --self-test && python -B aurora_v2/scripts/stage6a_direct.py --smoke --device npu:0 && python -B aurora_v2/scripts/stage6a_direct.py --device npu:0
```

先验失败不影响6a。正常只返回 /home/docker/data/private/AuroraData/aurora_v2/stage6a_direct_v2/stage6a_summary.json（自动附新prior报告）；若smoke失败返回stage6a_smoke_v2/stage6a_summary.json及必要终端错误，不启动正式训练。若身份保护仍阻塞，报告会包含实际计数及冲突详情，针对明确问题处理，不放宽数据隔离。模型未训练，V1及保留年份冻结。


## Stage 6a.1 基础模型验收，6a.2 多年度扩容启动（2026-12-12）

已读取完整成功报告 stage6a_summary(1).json，SHA256 9c2e2f196d5899764c6544b8e8e116c61139f03ffc2f9996cd48c0ced3c477b7。原报告在服务器 stage6a_direct_v3/stage6a_summary.json；direct_complete，errors=[]，reserved_years_opened=false。此处只公开技术汇总，不上传逐记录详细报告、服务器路径清单或权重。身份冲突确认42组、84行（同start/orbit，不同end），train36/validation48均为prepared，配对损失28/38；整体隔离0.8842%候选。保留4429 train、4895 validation、3112/3344完整配对；其余NPZ经加载SHA/geometry检查。训练1,948,865参数、seed20261212、88 epochs、24376 optimizer updates、389752 presentations，best epoch68，checkpoint SHA256 d6ff78ff5c632e172e40e249436d727cde95e16aed518f48792f4117041d599e。学习率调度与早停按预定执行。前20轮最佳.501315、最终.490612，继续堆epoch边际收益有限。

同一288 acquisition /864扇区验证：
| 方法 | 1h RMSE | 2h RMSE | 4h RMSE | 总体RMSE | MAE | peak abs error | peak ratio | strong RMSE | edge MAE | edge ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | .630427 | .683635 | .690566 | .668209 | .247990 | 4.805137 | 0 | 2.470736 | .207109 | 0 |
| periodic interpolation | .549201 | .638702 | .696668 | .628191 | .273855 | 2.596380 | .691749 | 1.960348 | .257444 | .738896 |
| direct U-Net | .433596 | .498215 | .540024 | .490612 | .199328 | 3.034032 | .441627 | 1.762692 | .207461 | .343317 |

总体对插值RMSE降低21.9008%，各宽21.05/22.00/22.48%，268/288 acquisition wins，mean delta -.1375789、描述性acquisition bootstrap95% [-.1550092,-.1202485]。模型全4895 validation /14683扇区RMSE .503026，MAE .203190，bias -.046746，peak ratio .440090，edge ratio .356535；仅模型自身评分。验证也用于模型选择，不是独立测试、非storm-cluster推断。V2真实域direct基线通过工程和开发验证，不证明V2已全面胜过V1、OVATION或残差插值；峰值误差大于插值，差分幅度仍明显偏低，edge MAE改善不等于结构完整恢复。保留最优checkpoint，暂不重新训练同规模、暂不加扩散。后续物理/差分损失对照应保留同样本基线及控制预算，不能把ratio接近1单独当成准确度。

5b.2先验修复完成：原保留6456个失败均为 ValueError: Unexpected OVATION coordinates；6/6 probes pass，3112 train、3344 validation全部生成，errors=[]。prior_manifest SHA256 53c5cbe019e9b789c7dc5ea59dfa59b292fea75cc42b23894f2a15bd4df4e557。原始坐标首尾通量差最大4.149326，采用既定端点合并并周期重网格协议；成功生成并不认证先验精度。原先验和SSUSI数据未覆盖。

### 6a.2 扩容
额外年份NC路径（非合格样本）2010 5026、2011 5032、2012 4935、2013 5017、2014 5070、2015 4993、2016 3205。决策：2006-02–12旧训练4429保留，2010–14新增train候选25080路径，合计理论上限29509；2007原验证及288固定选择集不变，2015作为较晚额外验证，2016冻结为晚于全部训练期的时间外推test（目前仅文件名数量，不读取通量）。2008/2009继续冻结为未见历史年份，不称严格未来外推；2005及2006-01不用于训练调参。不在本次数据构建读取2008/09/16数据。年度分布/校准及极端值须核查，不预认定覆盖所有活动条件。

新增 [scripts/stage6a_expand_data.py](scripts/stage6a_expand_data.py) commit b4a9713b2c77c9ed51dc81e0ff3dfdf23769409a，blob e8e30986f0b928781c1e2f9df7c199aa1ba9bb3c。复用原QC及80×96网格，按相同规则排除跨月、不确定版本及同start/orbit多end组，事前隔离避免覆盖；新目录生成2010–15每月逐观测NPZ、原始OMNI配对与manifest，记录产品版本/校准及逐月失败原因。未审核的新产品版本不自动放行，OMNI缺失不阻塞direct，先验明确pending_generation或no_raw_omni；本次不生成新prior、不训练、不拟合scaler。固定原6a report SHA及目录路径数，输出保护；自测先执行。所有代码GitHub读回一致，未在服务器执行。运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage6a_expand_data.py --self-test && python -B aurora_v2/scripts/stage6a_expand_data.py
```
仅返回 /home/docker/data/private/AuroraData/aurora_v2/6a_expanded_corpus/stage6a_expand_summary.json；若中断用新--output-root，原数据不覆盖。后续根据实际合格规模，在固定2007验证和2015较晚验证上比较原checkpoint与扩容direct，既记录equal-update对照又检验扩容收敛，必要时多seed；实际训练预算不能简单按100epoch乘以6.7。再进行同一配对子集先验/残差模型及峰值差分损失实验。


## 6a.2扩容实际验收及6a.3匹配更新预算与全量训练（2026-12-12）

服务器 stage6a_expand_summary.json（207232 bytes，SHA256 808f19f2458ab77e110cd17f3333e96d7bc594344981c4e34f7534a5ad8dc88e）；status expanded_prepared，errors=[]，reserved_years_opened=false，72个月CDF全部parsed。已读取完整报告，逐年逐月重聚合。manifest 30008行 SHA256 670c37fd4426d8bdfb93ee6e6df60193e9e2f6b07b780b77e273911f6a843fa0，NPZ总255694090 bytes。30073路径，6条同键重复排除、59条跨月排除、128条case身份冲突事前隔离；29880 processed，其中29640 prepared、167无合格mask、72无电子支持、1 NetCDF HDF读取异常（2012-05）。未发现未审核产品版本错误，不重新构建数据。2014年校准表混合V01R00(2778 processed)/V01R01(2268)/V02R14(13)，其余2010/11/12/13/15分别R10/11/12/13/15；年度及校准变化可能混杂，不能把扩容效果单独归因于太阳活动或训练样本数量。高值保留但不宣称已独立物理认证。新增先验未生成。

| Year | Role | Prepared | OMNI paired | All three masks |
|---|---|---:|---:|---:|
| 2006-02–12 | train | 4429 | 3112 | 见原冻结数据 |
| 2010 | train | 4926 | 2718 | 4924 |
| 2011 | train | 4956 | 2523 | 4949 |
| 2012 | train | 4860 | 2616 | 4841 |
| 2013 | train | 4933 | 2483 | 4924 |
| 2014 | train | 5041 | 2359 | 5029 |
| 2007 | validation | 4895 | 3344 | 见原冻结数据 |
| 2015 | validation | 4924 | 2398 | 4922 |

合并训练29145（6.58倍，完整OMNI15811=54.25%），验证9819（2007固定288子集继续使用、2015每月24固定288）。当前只训练直接观测模型，不因OMNI缺失删除其余有效观测；太阳风/先验公平对照后续另行。2008/09/16继续冻结。既有2006/07语料和新语料分别保留；不重写manifest、原权重或V1。

### 新训练脚本
[scripts/stage6a_train_expanded.py](scripts/stage6a_train_expanded.py)，初始commit ec1cb2239e58e537162b1eccfe7dbfb09f115601，最终57208d0ddf9cc4888a35f9caec544686cb5d97ef，blob 6bd651052e4d477820479ede63ea848f42c9ed60，全文读回一致。固定两个corpus及基线报告/权重SHA、原6a源码SHA；认证每个NPZ及几何、身份，保留训练S和flux但不缓存不必要的fixed Q，验证固定Q保留，输出加载进度。复用原UNet(1948865参数)、log1p/softplus、Q-only log-MSE、相同5通道、AdamW wd1e-4、FP32、grad clip1、batch16、seed20261212；不改网络/loss、不引入OVATION/solar、不warm-start原小模型。先重评旧best在2007固定子集（与.4906116733差<=5e-5）及2015固定子集，若基线不复现不训练。

阶段A：88个virtual rounds，每轮从29145中无放回均匀抽取4429、按round seed重新遮挡，跨轮可重复；每round 277更新（尾batch13），总24376更新/389752呈现与原88轮完全一致；2007固定288×3子集为唯一LR/权重选择指标，原ReduceLROnPlateau patience8/factor.5/threshold.001/minLR1e-6；强制完成88轮预算，不提前结束。保存预算内最佳2007权重matched_best及精确预算终点matched_endpoint，记录实际覆盖的unique acquisitions/by year。原模型和扩容模型均从相同seed随机初始化；数据组成/多样性、抽样顺序、实际适应性LR路径可以不同，单种子结果不称纯样本数量因果效应。相同更新量预算内选优与预算终点分别报告，旧best并非原88轮终点。

阶段B：从matched_endpoint继续，**主动重置AdamW及学习率调度**，初始7.5e-5，full epoch覆盖全部29145观测、1822更新；2007+2015两固定子集RMSE等年权平均为选优/调度指标，patience4降LR、min20 full epochs、连续10轮未达0.1%改善早停、max40 full epochs。将阶段B起点作为选优候选，若未改善可保留该起点；保存best.pth并报告phase/index/updates，不把延长训练的效果说成纯数据效应。计划总更新60816–97256、总呈现972652–1555552（含阶段A；约33.37–53.37个全量等价pass），不是100个全量epoch。若触顶仍改善需另外判断，不预认定收敛。

固定两年各288次/864扇区比较zero、periodic interpolation、旧best、matched_best、matched_endpoint、expanded_selected；逐宽总体RMSE/MAE/bias/峰值误差比/strong RMSE/edge误差比、配对acquisition bootstrap及wins；两个全量验证集均对旧best和新selected重评（不与子集异目标比较），所有评价仍属于开发，不是独立测试。逐扇区JSONL及权重留服务器。每轮边界原子training_state.pth保存当前模型、优化器/调度器、最佳候选、历史及配置，支持显式--resume同目录同配置，Linux flock防并发；恢复最多重算中断的未保存轮，非bitwise保证，需服务器验证NPU恢复行为。自测包含原CPU测试、预算、抽样、CPU optimizer序列化恢复；smoke用8训练+两组各8验证，1 matched+1 full，独立目录。不自动开启保留年份。服务器真实训练尚未启动；本地raw.githubusercontent.com DNS失败，未运行精确脚本自测，需服务器先自测及smoke。

运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage6a_train_expanded.py --self-test
python -B aurora_v2/scripts/stage6a_train_expanded.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage6a_train_expanded.py --device npu:0 > logs/stage6a_expanded_train.log 2>&1 &
```
自测/Smoke通过才启动正式训练；只返回 /home/docker/data/private/AuroraData/aurora_v2/stage6a_expanded_train/stage6a_expanded_train_summary.json；失败则回相应summary/终端错误。中断且training_state.pth存在，确认旧进程停止后，同样命令添加--resume，日志另用或追加；无state则新--output-root，不删除原记录。下一阶段根据匹配预算与全量训练结果决定Stage6b先验配对子集和Stage7物理/空间损失，不先开测试年。


## 6a.3扩容训练验收及6b.1先验补齐与配对基线（2026-12-13）

服务器 stage6a_expanded_train_summary.json，630419 bytes，SHA256 e1b81ac20a1a87836f07139a86d41b2f01372790193ec61dc2c31d6ab2b73bb4，status expanded_training_complete、errors=[]、reserved_years_opened=false、prior_or_solar_input=false。实际读完整JSON，核对88 matched+20 full历史；原checkpoint 2007复现差0。29145训练均在matched阶段覆盖，24376 updates/389752 presentations；matched best round76/update21052。extended实际20轮、validation_plateau，合计60816 updates/972652 presentations（33.37286个全量等价pass），selected第10 full轮/update42596，双年等权RMSE .5483123330，best SHA256 021a504c30c14561ab7066104774ea6405f0d9085436bb2b1f60d3a76e241c52。保留三权重及状态，不再堆epoch。

固定每年288观测/864扇区：
| 方法 | 2007 RMSE | 2015 RMSE |
|---|---:|---:|
| zero | .668209 | .943166 |
| periodic interpolation | .628191 | .774897 |
| original 6a | .490612 | .645863 |
| matched best | .490779 | .611757 |
| matched endpoint | .492637 | .611933 |
| expanded selected | .489648 | .606977 |

2007 matched best相对original delta +.000166858、描述性acquisition bootstrap [-.00219345,.00240640]；expanded selected delta -.000964153 [-.00341059,.00136830] 143/288 wins。2015 matched best delta -.03410619 [-.04323783,-.02530332] 218/288；selected -.03888568 [-.04823075,-.02992831] 219/288。2015相对原模型等预算改善5.28%、selected改善6.02%，2007 selected约0.20%；相对插值selected两年22.05%/21.67%。全量validation原→新：2007 4895次 .503026→.502412；2015 4924次 .679724→.638755。数据扩容改善较晚年度，2007基本持平；单seed、适应LR/年组成变化、校准混杂和开发验证选择限制，非独立或严格数据数量因果结论。

结构瓶颈仍在：2007 selected peak ratio .446373（原.441627、interp.691749）、edge ratio .368639（原.343317、interp.738896）；2015 selected peak ratio .502203（原.526793、interp.681839）、edge ratio .345543（原.382648、interp.676609）。2015 selected peak absolute error3.237867仍高于interp2.815383，edge MAE .267498低于interp .327204，但不等价于结构恢复；4h ratio见报告。不能声称已解决高值与过平滑。冻结当前direct模型作为全量观测基线，不再无控制扩容或延长。

### 6b.1
新增 [scripts/stage6b_prepare_prior.py](scripts/stage6b_prepare_prior.py) commit 9746bb66e7ba9a9436a5d99a4bc314514e912ecf、blob db4cbad0da5ce8b3ae7aef0d72b2c64a4415ad65。严格核对6a.3报告及best、两个语料manifest及旧prior manifest SHA，逐文件核对6456旧prior身份/坐标及NPZ SHA；只新生成2010–15配对15097张（train12699/val2398），不重跑原始CDF/NC。新年每月OMNI NPZ SHA与报告一致、逐观测太阳风向量重配对、相同OVATION系数与实现SHA及已成功的rowwise periodic regrid、midpoint/mean instantaneous Ec；每年3探针共18成功才继续，失败保留报告且不默默改变配对子集。全部成功后配对train15811、val5742（2007 3344 /2015 2398）。新先验独立目录stage6b_prior；不重写旧prior/语料/模型。只从配对验证数据按时间几何每月24选择，每年288/864扇区；此新子集不必等于6a.3的全数据子集，禁止跨子集直接比较。零值、周期空间插值、直接OVATION、signed OVATION residual interpolation（已知K上F-P插值，Q上加P后截非负，不使用隐藏真值）、冻结expanded_direct_unet同目标比较，复用指标/配对描述性bootstrap。无训练，NPU仅用于冻结模型推理。旧全量direct因训练数据更多，仅为参考；6b.2才在相同15811配对训练数据、预算、初始化和mask上训练direct control与先验/残差模型。后续Stage7损失控制、8 FiLM、9扩散、10冻结测试不提前运行。

运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage6b_prepare_prior.py --self-test
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage6b_prepare_prior.py --device npu:0 > logs/stage6b_prior.log 2>&1 < /dev/null &
```
仅返回 stage6b_prior/stage6b_prior_summary.json；失败回报告，输出目录必须新建，目前无断点恢复，若后期评价失败优先复用成功生成的先验而不是全量重跑。代码GitHub读回一致，未实际执行新脚本自测/服务器任务；不声称新prior已经生成或残差模型已训练。V1、2008/09/16冻结不变。


## 6b.1验收及6b.2严格同配对训练（2026-12-14）

服务器 stage6b_prior_summary.json 139921 bytes，SHA256 90cbb95b717dcc2fb5e65df25aa0e56256d292eb1e751a40cb17b7602c7f41ab，status prior_and_baselines_complete、errors=[]、training_performed=false、reserved_years_opened=false。逐月复算72月15097新增（train12699/val2398）全部成功，18/18 probes pass，6456旧先验核验，合计21553（train15811、validation5742，2007 3344/2015 2398）。new prior manifest SHA256 f0024c1a5ad93dd6eee1c83983a0971ff69c93645eab1bbb0f5302f3fd31da40；最大新年MLT首尾合并前差2.733968，生成成功不等于物理准确。旧语料及权重未改，测试年冻结。

固定配对验证每年288 acquisition/864扇区（与6a.3全观测子集不同）：
| 方法 | 2007 RMSE | 2015 RMSE | 2007 peak ratio | 2015 peak ratio | 2007 edge ratio | 2015 edge ratio |
|---|---:|---:|---:|---:|---:|---:|
| zero | .772204 | .980066 | 0 | 0 | 0 | 0 |
| periodic interpolation | .717903 | .816503 | .674358 | .642485 | .633691 | .590108 |
| direct OVATION | .827894 | .940504 | .527368 | .424223 | 1.003373 | .603711 |
| OVATION residual interpolation | .725322 | .810002 | .755480 | .674170 | 1.021966 | .772632 |
| expanded direct U-Net | .546614 | .644914 | .456608 | .493330 | .333777 | .332538 |

残差插值对普通插值2007 RMSE恶化1.03%，2015改善.80%，峰值绝对误差2.592572/3.059686小于普通插值2.630679/3.103421，但edge MAE .293139/.339591高于普通插值 .285174/.331404，不能把edge ratio近1当成结构定位正确。冻结U-Net对插值RMSE降低23.86%/21.01%，对残差插值降低24.64%/20.38%，配对获胜282/288、281/288对残差插值，描述性delta -.1787083 [-.2037530,-.1565308] / -.1650877 [-.1850610,-.1462107]。U-Net峰值abs error3.104264/3.540056、bias -.057816/-.063325；幅度与结构瓶颈仍在。先验潜在补充信息值得严格检验，未证明必然收益。上述仅开发验证。

### 6b.2三组控制实验

新增 [scripts/stage6b_train.py](scripts/stage6b_train.py)，commit 5743fe24fbac7242a623fe5d051b18e1a2e7ac89、blob 838e8350967ea51d97fbdb7d30f6a25b27cc0a59，GitHub全文读回一致。认证6b.1/6a.3报告与权重SHA、旧新语料/先验manifest及逐NPZ SHA、匹配坐标和身份；只读21553配对数据。与6b.1每年288固定选择集ID完全一致。三组同6通道/同U-Net宽度、相同随机初始化参数、相同训练顺序与动态遮挡、相同Q-only log-MSE，不显式输入太阳风。no_prior第6通道恒0，prior_input第6通道log1p(P)，prior_residual第6通道log1p(P)且输出z=softplus(inv_softplus(max(log1p(P),.05))+h+3)，h为同head初始bias=-3的raw输出；signed correction为逆softplus潜在坐标中的残差，不是F=P+R的物理残差；.05是初始锚点的log空间floor而非输出下限，防止P=0的逆变换奇异。相同初始参数不等同相同初始输出，先验残差组的锚点本身属于参数化差异；不能把该组相对direct的变化全部归于物理信息。prior_input vs no_prior隔离输入先验贡献，prior_residual vs prior_input检验参数化及锚定初始化整体作用。模型非负无V1上限，真值隐藏区不进入输入；零通量保留；已知值推理时应硬保留，当前仅Q评分而非完整全球真值。

初始统一预算每组30 full epochs、batch16、AdamW lr3e-4 wd1e-4、FP32、clip1、cosine eta_min1e-6；每轮989 updates、15811呈现，每组29670更新/474330呈现，三组89010/1422990；固定预算不各自早停，按双年度等权RMSE选best。单seed20261212，不预认定30轮足以全局收敛；若触顶仍明显改善可统一追加预算或重跑同配置多seed。与6a.3不同调度和训练数据，不用其作纯先验消融；全量direct仍为实践参考。评价五种原基线+三新模型，验证同目标复现6b.1 RMSE容差5e-5，保留逐宽、峰值、bias、strong、edge指标及配对bootstrap，两年5742全量验证四个神经网络。固定验证参与选优，不独立，仍未证明V1 DDPM同数据优势。每组每轮原子状态、同配置--resume、目录锁，NPU恢复未新验证。CPU自测含共同初始参数/隐藏真值扰动/无先验不变/残差锚点/梯度，NPU smoke 8训练与每年8验证各1轮，正式输出另目录。代码未在当前本地或真实服务器实际执行，必须先自测+smoke。

运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage6b_train.py --self-test && python -B aurora_v2/scripts/stage6b_train.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage6b_train.py --device npu:0 --epochs 30 > logs/stage6b_train.log 2>&1 < /dev/null &
```
仅返回 stage6b_train/stage6b_train_summary.json；若smoke失败回stage6b_smoke下同名报告，不继续。中断后确认旧进程退出，原参数加--resume，保留已有状态；不改代码/参数直接恢复。先验已齐，不再生成。后续根据同配对结果决定是否保留OVATION和残差参数化，再进行Stage7损失控制；不默认FiLM或扩散必然优于确定性，保留无先验路径。2008/09/16继续冻结。


## 6b.2验收及Stage 7全量物理/结构损失消融（2026-12-14）

服务器 stage6b_train_summary.json 883970 bytes SHA256 4728d6a10e89a2f20f3b3217fbb9eb3961c1c705bb634d127deb99ad52484665；paired_training_complete、errors=[]、reserved_years_opened=false，完整读取并重算三组90轮。15811 train、3344/2398 val，三组均1949153 parameters、30 full epochs、29670 updates/474330 presentations，合计89010/1422990。best epoch B0 23、B1 29、B2 29，双年RMSE .6000370995/.5992989930/.6021039675。三组末期趋平台但B1/B2最佳接近终点，非收敛证明。保持各权重、先验及数据不变。

| 方法 | 2007 paired RMSE | 2015 paired RMSE | 2007 full paired RMSE | 2015 full paired RMSE | 2007 peak ratio | 2015 peak ratio | 2007 edge ratio | 2015 edge ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen A2 (all-data) | .546614 | .644914 | .551854 | .649045 | .456608 | .493330 | .333777 | .332538 |
| B0 no_prior | .550192 | .649882 | .553860 | .652396 | .445927 | .477743 | .339931 | .322964 |
| B1 prior_input | .550744 | .647854 | .554566 | .651315 | .441378 | .469028 | .325140 | .314723 |
| B2 prior_residual | .552204 | .652004 | .555167 | .654883 | .437110 | .467361 | .320653 | .318946 |

B1-B0 delta07 +.000551794 [-.00105448,.00214404] 144/288 wins、delta15 -.002028007 [-.00494945,.00077493] 144/288 wins。B2-B1 delta07 +.001460174 [-.00047952,.00343026] 133/288、delta15 +.004149775 [.00061447,.00825491] 137/288。均为开发验证acquisition bootstrap，非storm-cluster或多seed独立检验。B1双年均值相对B0改善.123%，未稳定提升，高值RMSE/峰值ratio/edge ratio均略恶化。B2未改善，2015较B1差。A2训练量/预算不同，不用A2-B0隔离先验作用。结论限定于当前事件级OVATION及输入/锚定设计；不证明所有物理先验或太阳风条件无用，也不宣称统计等效。保留B0/B1/B2及全部先验，主线暂用全量A2，不再强制OVATION或为此丢失非配对样本。Stage8仍需单独检验显式太阳风FiLM；最终扩散架构尚未冻结。

### Stage 7
新增 [scripts/stage7_train.py](scripts/stage7_train.py)，初始commit cd3445ae54b5057e3308db399a995f89c284f490、最终 f4e23391bae85a5f08a64fdb202c8bc425b2f7dc，blob df9212e0f870768be015ee4df8c6746a633e366e，全文读回一致。冻结6b.2报告及6a.3报告/权重SHA、原语料/manifest、原训练helper SHA。复用A2的全部29145训练、4895/4924验证及两个固定288选择集；无prior、无solar。逐NPZ SHA及几何校验、重新验证A2基准RMSE容差5e-5。三组完全同A2初始checkpoint、相同动态mask（epoch offset200）与order、重新初始化AdamW lr5e-5 wd1e-4、batch16、FP32、clip1、cosine eta_min1e-6；15个full epochs固定预算，每组27330 updates/437175 presentations，合计81990/1311525。是已有充分训练A2的微调，不是从零训练15轮。三组 log_control = Llog、physical = Llog+.2 Lphysical、physical_edge = Llog+.2 Lphysical+.1 Ledge；权重为预定初始试验，不是最优值，不做隐性调参。Llog与原Q-only acquisition-mean MSE相同；Lphysical在Q上对expm1(z)与真实通量用Huber(beta=1物理单位)，F0=1；Ledge对signed adjacent physical differences用Huber beta1，仅两端都在S且至少一端Q，已知K硬保留，MLT周期、MLAT不wrap，不把原始未测当标签；无合法边则该样本edge贡献0。预测非负无物理cap；仅对Q执行expm1，若非有限或数值安全界触发则阻塞而非静默截断。训练损失各分项与验证指标记录。对数损失能弱化强通量，物理Huber增强真实幅值约束，差分损失直接匹配有符号差分而非单纯增加梯度，不能保证改善，且条件不确定性仍可能引起平滑。

各组保留epoch0候选，最低双年RMSE best及精确预算endpoint，全部模型在原2007/2015固定目标上和零值/周期插值/冻结A2配对比较，另对两个全量验证集评价所有best和endpoint；直接对照physical_edge vs physical以及vs log_control。报告历史各轮峰值/strong/bias/edge等，不能仅凭peak/edge ratio升高就选择模型。固定验证参与选择，非独立。若改善结构但RMSE恶化，明确tradeoff再决策，不能宣称全面优越。单seed，后续必要多seed，独立年份继续冻结。每轮原子training_state、锁、显式--resume，未实际验证新NPU恢复。CPU自测含原模型/optimizer恢复、已知-目标跨MLT seam、有符号差分数值、未测隔离、梯度；smoke 8训练+各年8验证各组1轮。新脚本尚未执行精确Python自测或NPU任务，必须服务器自测和smoke通过才正式训练。

```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage7_train.py --self-test && python -B aurora_v2/scripts/stage7_train.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage7_train.py --device npu:0 --epochs 15 > logs/stage7_train.log 2>&1 < /dev/null &
```
仅回 stage7_train/stage7_summary.json；smoke失败回stage7_smoke同名报告，不启动正式训练。中断同配置加--resume并追加日志，先确认旧进程退出。输出不覆盖V1/A2/B0–B2；不重新生成先验或原始语料。后续按结果决定损失及FiLM控制，再进入真正mask-aware扩散，而非预先假定确定性性能或视觉锐度就是扩散价值。


## 6b.2控制实验验收与Stage 7损失消融（2026-12-14）

服务器 stage6b_train_summary.json（883970 bytes，SHA256 4728d6a10e89a2f20f3b3217fbb9eb3961c1c705bb634d127deb99ad52484665），paired_training_complete、errors=[]、reserved_years_opened=false。已直接读取完整报告，核实三组各30 full epochs、29670 updates/474330 presentations、合计89010/1422990，参数1949153、15811 paired train、5742 paired validation。best epoch B0/B1/B2=23/29/29，dual-year RMSE .6000370995/.5992989930/.6021039675。checkpoint SHA256 B0 014d3d4f235c59ed9b2a4e9331b6238e355e435b5d876d38436e713fca5a9fdf，B1 12818a53502fd37103e29c22186277ab5b80c0b5bd5af3659bcd675d07dbc40b，B2 b6a360046a49c779a9aa647ca32f7c7793f8c1b3cbcb4b2cb6db9aeac9466e34。

固定每年288 acquisition/864扇区：

| 方法 | 2007 RMSE | 2015 RMSE | 2007 peak ratio | 2015 peak ratio | 2007 edge ratio | 2015 edge ratio |
|---|---:|---:|---:|---:|---:|---:|
| A2 full-data direct | .546614 | .644914 | .456608 | .493330 | .333777 | .332538 |
| B0 no_prior | .550192 | .649882 | .445927 | .477743 | .339931 | .322964 |
| B1 prior_input | .550744 | .647854 | .441378 | .469028 | .325140 | .314723 |
| B2 prior_residual | .552204 | .652004 | .437110 | .467361 | .320653 | .318946 |

B1-B0 RMSE差2007 +.0005517942、描述性acquisition bootstrap95% [-.0010544783,.0021440438]，2015 -.0020280073 [-.0049494512,.0007749280]，均144/288 wins。B2-B1 +.0014601742 [-.0004795188,.0034302602]、+.0041497749 [.0006144687,.0082549131]。全5742配对验证A2/B0/B1/B2 RMSE：2007 .551854/.553860/.554566/.555167；2015 .649045/.652396/.651315/.654883。没有稳定先验增益证据，B2未获得预期优势，峰值/差分幅度瓶颈持续。结果限制于本先验生成协议、潜在残差参数化、单seed和开发验证，不能证明其他物理条件无价值；A2用更多数据及不同训练协议，不是严格的先验消融。作者已批准下一阶段：冻结所有6b模型与先验，暂不强制OVATION，不继续残差结构训练；以全29145观测的A2为Stage7基础，仍不开启2008/09/16。

### Stage7四组同初始化损失消融

新增 [scripts/stage7_loss_ablation.py](scripts/stage7_loss_ablation.py) 初始commit 6e059a638ec08c3d8b3d888e401358077cd5496a，最终commit 462d7b87b05bc1defdc46c070495446533028f51，blob 2986dbce88681e1f6596550594f24303f4bc0af9，GitHub全文读回一致。认证6a.3/6b.2报告SHA、A2 best SHA与原模块/两个数据manifest及逐样本NPZ SHA。训练29145、验证2007 4895/2015 4924；旧两年各288全观测选择集ID完全一致，同时重评6b.2两年各288配对参考子集（不参与选优或校准）。在训练前复现冻结A2两种子集RMSE容差5e-5；不读取任何先验或太阳风输入，不修改V1和之前权重。

四组均从同一A2 best权重随机性seed20261212、新AdamW初始化；C0仅log-MSE，C1加物理Huber，C2加观测支持的有符号相邻差分Huber，C3同时加两项。架构仍1948865参数、5通道、softplus+expm1，F0=1 erg cm^-2 s^-1，不设物理通量上限；两Huber delta=1（在F/F0无量纲量上）。Q-only per-acquisition log MSE/physical Huber；边集合两端均属于S=K|Q且至少一端Q，MLAT不环绕、MLT周期相邻，预测图先硬保留K真值，未测位置不作监督，无有效边时该样本边损失为0。以相邻差分误差而非TV/锐化为目标，边并非距离归一化的物理梯度。评估继续沿用原within-Q edge MAE/ratio（训练边额外含K-Q边界，区别明确）。

辅助损失权重只在冻结A2的256个训练acquisition（16 batch，固定抽样，mask epoch107）上标定：对输出z求各loss梯度L2范数，取每batch log/aux范数比中位数的0.5倍，权重上限1；两项独立标定，C3沿用同权重。报告样本ID、各batch范数、损失值与是否触发权重上限。此为初始梯度尺度启发式而非参数梯度或保证全训练期平衡；不使用验证或保留年估权，不自适应改变权重。所有loss与梯度非有限即阻塞，不用通量截断掩盖异常。

统一batch16、20 full epochs、AdamW lr5e-5 wd1e-4、cosine eta_min1e-6、FP32、grad clip1、动态Mask epoch108+index、相同抽样排列；不各自早停。每组36440 updates/582900 presentations，四组合计145760/2331600。C0也是继续训练控制，不以冻结A2替代；参数不是全局最优。主选择仍最小两年等权物理RMSE，另保留每年度RMSE不超过冻结A2对应值1%时，strong RMSE、peak absolute error、edge MAE各自除以同年冻结A2值后取等权平均最小的候选（epoch1+）。1%是工程筛选门槛非统计非劣界值；峰值/差分比和bias继续报告但不单独选优。若无合格候选报告null，若结构与主选同一epoch只评一次。双固定开发子集、全部9819验证均重评冻结A2、各组主选与不同结构候选；选择集额外重评零值/普通插值。保存对C0及A2的配对RMSE差及描述性acquisition bootstrap、逐宽指标、逐扇区JSONL，开发验证不是独立测试。结果优先看高通量RMSE、峰值绝对误差、edge MAE与偏差是否改善，而非仅ratio升高。根据结果选择确定性基础后再Stage8/9。

每组每epoch原子保存模型、optimizer/scheduler、主及结构候选、历史、固定标定权重，Linux flock排他；同配置--resume，已完成组从状态加载、不重复训练，重算中断未保存的epoch。恢复不保证NPU逐位一致；配置不匹配在覆盖已有报告前停止，保留固定calibration；smoke可因小样本无有效结构指标而跳过次选，正式训练仍严格检查。当前已在本地CPU独立执行与新脚本同定义的核心loss函数测试（Huber数值、跨MLT seam、未测区和非Q输出扰动不影响loss、Q-only梯度、空边集、完美预测）；通过。尚未执行完整GitHub脚本自测/NPU smoke，不能称整套训练已测试通过。完整自测复用前序模型/抽样/恢复测试，smoke 8 train +每年8 val、各组1 epoch，独立目录。运行：

```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage7_loss_ablation.py --self-test && python -B aurora_v2/scripts/stage7_loss_ablation.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage7_loss_ablation.py --device npu:0 --epochs 20 > logs/stage7_loss_train.log 2>&1 < /dev/null &
```
仅返回 stage7_loss_train/stage7_loss_summary.json；smoke失败返回stage7_loss_smoke同名报告，不继续正式训练。中断确认旧进程退出，同配置添加--resume并追加日志。输出目录须独立；保留旧运行，不覆盖。所有结果私有留服务器，测试年冻结。Stage7尚未实际训练。


## Stage 7验收与Stage 8太阳风FiLM对照（2026-12-14）

服务器 stage7_loss_summary.json 997451 bytes，SHA256 5074c7f1673ef3d8eb0555ff77a5c479c4f62cc5902f4a69ba48bb2a84a68116。loss_ablation_complete、errors=[]、reserved_years_opened=false。四组各20 epochs、36440 updates/582900 presentations；总145760/2331600。256训练观测标定，16/16 batch有效，physical weight .2900007431739351、edge weight .21965240404748626，未触发上限。

| 模型 | 2007 RMSE | 2015 RMSE | 双年RMSE | 主选epoch | 结构选epoch/score |
|---|---:|---:|---:|---:|---:|
| A2 frozen | .489648 | .606977 | .548312 | — | — |
| C0 | .488497 | .605313 | .546904727 | 11 | 8/1.001786 |
| C1 | .487754 | .604433 | .546093756 | 14 | 11/.996341 |
| C2 | .487986 | .605371 | .546678499 | 14 | 11/1.002567 |
| C3 | .487685 | .604470 | .546077356 | 14 | 11/.997709 |

C1-C0主选配对delta2007 -.000742136 CI[-.001601958,.000077527]；2015 -.000879805 CI[-.002267238,.000429756]。C3-C0两年CI也跨零；C3比C1双年RMSE仅低.0000164，不支持继续增加差分损失复杂度。C1_structure最低结构综合误差.996341（相对冻结A2降低.366%），双年RMSE .546235649，2007/2015 .488249/.604222；peak ratio .439446/.503417、edge ratio .353955/.335599，未解决幅值压缩及平滑。全验证4895/4924：A2 RMSE .502412/.638755→C1_structure .500916/.635328，peak AE3.032026/3.386468→3.030424/3.333563，strong RMSE1.777032/1.809984→1.776372/1.801296，edge MAE .212995/.280053→.212633/.279633；边幅比仍低于A2。C1_structure为后续折中候选，SHA256 2a01ba3a8213059ed0bee3608158c05ce846efaa7843fed071350bc317ddf561，C1主选另留。此为基于开发集选择，不是独立验证或已证明物理损失显著有效；不宣称过平滑已解决，也不继续盲扫损失。保留A2与全部C组权重。

Stage8新增 [scripts/stage8_film.py](scripts/stage8_film.py) commit 4096e4d5b887427b8baac0413d0e489ca6c722d5，blob ccbd3ce8f873503edc733ec7de3046a6ddd91143；全文读回一致。两组配对训练15811/验证5742；不使用OVATION，不改已有数据。认证Stage7 report、C1_structure权重和helper/manifest/逐NPZ指纹。五个原已配对的acquisition-mean OMNI变量(BX_GSE,BY_GSM,BZ_GSM,V,P)用训练配对子集均值和总体std标准化，不剪裁，不使用验证值拟合。仅配对数据训练，完整OMNI样本选择可能偏置，实际输入缺失时不能假装零向量是缺测训练；全量C1另作无条件可用模型。任务是同时段观测重建而非未来预报。

两组同C1_structure初始化、相同新增MLP 5→64→512(SiLU)、末层零初始化使256通道瓶颈 FiLM x*(1+gain)+shift 初始恒等；constant_control输入恒为标准化零向量，仍有可训练常数仿射，film_solar输入实际标准化太阳风。新增33664个参数（Linear5→64为384，64→512为33280），实际参数由报告核实。共享动态mask epoch128+i、样本排列、seed20261212、C1 loss(logMSE+.2900007431739351*physical Huber)，AdamW lr5e-5 wd1e-4 FP32 clip1、cosine eta_min1e-6、20完整epoch固定预算、batch16；各19780 updates/316220 presentations，合计39560/632440。按同配对两年等权RMSE选优，每年288/864固定Stage7 paired_reference_case_ids，先复现冻结C1 RMSE .545905/.640289 容差5e-5。完整5742配对验证同样评分。条件模型另外用标准化零向量和同年按固定顺序循环半队列置换（同观测三宽同一置换）诊断正确条件是否比错误条件有益；分布偏移仅作敏感性分析，不当作因果或真实缺测性能。与同配对常数控制比较条件收益，冻结全量C1为实践参考，不当作纯条件消融。所有验证仍参与开发，不能代替独立测试。每轮原子checkpoint、目录锁、同配置resume、scaler一致性检查。CPU自测复用Stage7并验证恒等初始化、条件梯度、train-only scaler及置换；新脚本未执行完整CPU自测或NPU smoke，不声称训练已完成。仅提交技术源码及汇总，不上传数据或权重。

运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage8_film.py --self-test && python -B aurora_v2/scripts/stage8_film.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage8_film.py --device npu:0 --epochs 20 > logs/stage8_film_train.log 2>&1 < /dev/null &
```
只返回 stage8_film_train/stage8_film_summary.json；smoke失败返回stage8_film_smoke同名报告，不继续。中断确认旧进程退出后同配置加--resume。2008/09/16仍冻结。Stage9拟以冻结的真实域确定性预测为条件，严格设计S/K/Q/U及训练推理一致的扩散监督，不把未知真实区域填零当标签；FiLM是否保留依据Stage8结果。


## Stage 8验收与Stage 9真实域查询掩码残差扩散（2026-12-14）

服务器 stage8_film_summary.json（477184 bytes，SHA256 5984169514f07ade9169c443c2567452ab922e6ccfeffcafc631cdcf87fe7b96），film_ablation_complete、errors=[]、reserved_years_opened=false。两组各20 full epochs、19780 updates、316220 presentations，参数1982529，best epoch均13；训练15811，配对验证5742。checkpoint SHA256 constant f5030a546ed1c005e47ba6b43c5d68cccc366feffe335bf4c3a710661aee8bac；solar 0e9ee190d3679481333c7038f96e5b68b62795f946e2969e7193ecc99ad76507。训练配对scaler五维mean=[.1443416334,-.0019487640,.0026916739,410.6072152,1.8473570]，population std=[2.9269105,3.5227463,2.7696846,89.2520338,1.3563286]。

| 固定同配对子集 | 2007 RMSE | 2015 RMSE |
|---|---:|---:|
| frozen C1 | .5459050 | .6402885 |
| constant control | .5435453 | .6387256 |
| true solar | .5427736 | .6380423 |
| zero solar | .5437662 | .6386360 |
| permuted solar | .5435860 | .6383157 |

双年等权constant .5911354611、true .5904079555（改善.123%）；true-constant delta 2007 -.0007717767 CI[-.0012329894,-.0003316196] 182/288 wins、2015 -.0006832347 CI[-.0014913487,.0001356807] 164/288；true-permuted delta -.0008124366 CI[-.0016351384,.0000371651]、-.0002734047 CI[-.0013840915,.0008634931]。全配对constant→true 2007 .5486072→.5480839、2015 .6445812→.6435543，幅度小。真实条件在固定2007有微弱收益，2015及错配诊断未确立一致优势，单seed、开发验证、acquisition bootstrap描述性、并非物理因果。当前同时段5维均值及bottleneck FiLM不支持强制太阳风条件，不证明太阳风物理无关。保留所有已有权重与先验，下一阶段使用全部29145训练观测及冻结C1_structure，不使用OVATION/solar，后续有需要再验证可选条件。

### Stage 9.1/9.2首次真实观测域扩散

新增 [scripts/stage9_diffusion.py](scripts/stage9_diffusion.py)，最终commit d68e0613ca4364556e0a382e0884f95efd9cb36b，blob 4cb46a0e74eb55feec24c68058b76caa2a8119aa，全文读回一致。固定Stage7/8报告及C1_structure checkpoint SHA、原helper/manifest/NPZ；认证29145 train及固定2007/2015各288开发验证的身份及几何；不打开2008/09/16、未选中的全量验证NPZ暂不重评。复现固定C1 RMSE容差5e-5。训练C1冻结不反传；新8通道U-Net输入5通道K log flux/known mask/coordinates + C1 log estimate + explicit Q + noisy log residual，沿用32/64/128/256及MLT周期卷积、GN、SiLU和跳接，时间正弦余弦64维MLP128、七处time FiLM恒等初始化、新denoiser随机初始化。无太阳风/OVATION输入。S原始support仅用于构造人工隐藏Q和K=S\Q，U=outside(K|Q)无真值无伪零残差；网络只见K及显式查询Q，训练和推理扩散状态均仅在Q，Q外状态零只是数值占位不是标签。Q是请求区域，真实测试Q=S交几何扇区，故可能编码原swath支持几何；不能声称已验证自然未观测区域或全球完整图。reconstruct_query仅接受已知物理通量与K、独立Q、噪声，K/Q不重叠，K硬保留原值，K|Q以外NaN，不能自动用原S推理。只验证已观测留出几何；更大/不同查询范围属分布外，后续另验。

r0=(log1p(F/F0)-mu)/scale, F0=1 erg cm^-2 s^-1，mu为冻结C1 log预测。scale为256训练观测（mask epoch148）目标像素残差RMS、floor .05，train-only固定，不裁高值。T=200 cosine cumulative alpha，alpha_bar[0]=1、alpha_bar[T]=0精确纯噪声端点。训练均匀t=1..T，r_t=A*r0+B*epsilon，v=A*epsilon-B*r0，A=sqrt(alpha_bar),B=sqrt(1-alpha_bar)；Q-only per-acquisition mean v-MSE。v参数化避免alpha_bar[T]=0的除零。训练CPU逐epoch/batch确定性seed抽噪声与t，动态mask offset149。DDIM eta=0，从Q上的独立高斯场起步，200→0均匀20跳，r0hat=A*r_t-B*vhat，epshat=B*r_t+A*vhat，r_s=A_s*r0hat+B_s*epshat；只在最终log flux clamp_min(0)以保障非负，不设上限。对比V1，不再学习经验模型图像分布或把未测零当目标；最终投影可能产生零点质量，须实际检验校准。

30 full epochs、batch16、1822 updates/epoch，共54660 updates/874350 presentations，AdamW lr2e-4 wd1e-4 FP32 clip1 cosine eta_min1e-6；初始预算不预认定收敛。epoch1及每5轮与最后一轮，在原固定每月24个观测中再按时间ordinal选4个（每年48、144扇区），8独立初噪声场/20步，最小两年等权empirical CRPS选best，不按单次生成RMSE或视觉效果选优。最终原每年288、864扇区共1728，16 draws/20步、固定case/width/draw seed（共552960个denoiser逐样本前向等价量，不含选优评估），记录运行时间。C1退化分布（CRPS=MAE）、同scale独立高斯log残差加C1且同非负投影的简单随机控制（同噪声），普通周期插值点预测。报告ensemble mean物理点指标、逐成员指标平均而非oracle best、经验CRPS与fair CRPS、80% central interval覆盖及宽度、spread、相邻边p=.5 variogram score、按真实零/弱/强通量分层（不是条件校准）；acquisition等权逐宽/总，mean-C1及mean-interp配对RMSE bootstrap，逐扇区JSONL保留服务器。有限16 draws导致分位估计不稳、经验CRPS偏差，fair CRPS补充；不能凭视觉或ratio判断概率有效性，需同目标CRPS、区间宽度覆盖、点精度与结构共同检验。9.3后续增加draw数/采样步数敏感性、校准及独立年度冻结前协议。每轮原子checkpoint和目录锁、同配置resume，最佳权重附scale/alpha_bar/base SHA/sampling steps。初选小子集属于最终固定验证子集，最终仍是开发评价，不是独立测试。

本地CPU已实际测试核心数学函数：cosine端点严格单调、v反演与噪声反演、Q外NaN标签不影响噪声目标、Q外loss梯度0、oracle DDIM轨迹恢复r0、经验及fair CRPS与直接pairwise公式一致；未实际执行完整新脚本、网络训练或NPU Smoke。自测另含网络前反向、query overlay及采样检查。执行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage9_diffusion.py --self-test && python -B aurora_v2/scripts/stage9_diffusion.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage9_diffusion.py --device npu:0 --epochs 30 > logs/stage9_diffusion_train.log 2>&1 < /dev/null &
```
自测和smoke通过才启动正式训练。只返回 stage9_diffusion_train/stage9_diffusion_summary.json；smoke失败返回stage9_diffusion_smoke同名报告，不继续。中断确认旧进程退出同配置加--resume；不覆盖现有实验。V1及保留测试年冻结不变。未宣称扩散优于确定性，待服务器真实结果。


## Stage 9.1–9.2 验收及Stage 9.3 冻结权重采样/校准（2026-12-14）

服务器最终 stage9_diffusion_summary.json（672937 bytes，SHA256 9845861898e2720eb13d62c9619209884b28193e6e2c3ae48d64bbf4b9fcb6dd），diffusion_training_complete，errors=[]，reserved_years_opened=false。已读取完整JSON，30 epochs/54660 updates/874350 presentations，29145训练，参数2156193；残差RMS .242836205136807（256次训练观测、75548目标格点）。v-MSE epoch1 .5066804534 → epoch30 .430648（中间有波动）；小规模双年CRPS epoch1/5/10/15/20/25/30=.166896730/.163419696/.167881537/.168545160/.163100057/.162926994/.162561788，best epoch30，checkpoint SHA256 97c003f0af56f3b26c439d4c36e1a432e9519f532ce1bb04a1bf695184a6722b。训练曲线平台趋势但best位于预算终点，不证明全局收敛；先冻结采样研究，不直接重训。

正式开发评价每年288次观测/864固定扇区、16成员/20步DDIM（2007/2015报告用时115.42/114.64秒，不能泛化为所有设备耗时）：

| 指标 | 2007 C1 | 2007 diffusion mean | 2015 C1 | 2015 diffusion mean |
|---|---:|---:|---:|---:|
| RMSE | .488249 | .495620 | .604222 | .615966 |
| MAE | .198448 | .206204 | .264671 | .276676 |
| Bias | -.041545 | -.013358 | -.045492 | -.007703 |
| Peak AE | 3.020286 | 2.676542 | 3.195008 | 2.873759 |
| Peak ratio | .439446 | .594972 | .503417 | .617578 |
| Strong RMSE | 1.758362 | 1.697005 | 1.745029 | 1.700241 |
| Edge MAE | .206877 | .224740 | .266932 | .290277 |
| Edge ratio | .353955 | .774943 | .335599 | .613469 |

均值RMSE相对C1增加1.51%/1.94%，delta +.0073705743 CI[.0039807114,.0105259237]、+.0117441924 CI[.0077022565,.0157444416]，75/288、68/288 wins；相对插值RMSE .628191/.774897 降21.10%/20.51%，262/288、271/288 wins。Peak AE降低11.38%/10.05%，strong RMSE降低3.49%/2.57%，但edge MAE增加8.63%/8.75%，不宣称结构位置更准。单成员平均RMSE .650037/.828504，peak ratio1.288030/1.196233、edge ratio1.424715/1.225486，过冲风险；不做oracle选样。

| 概率方法/指标 | 2007 | 2015 |
|---|---:|---:|
| C1 degenerate CRPS | .198448 | .264671 |
| iid Gaussian residual CRPS | .178770 | .226477 |
| diffusion CRPS | .142628 | .191966 |
| diffusion fair CRPS | .135228 | .181438 |
| iid fair CRPS | .170918 | .217123 |
| diffusion coverage80 | .692277 | .687529 |
| diffusion width80 | .440624 | .632886 |
| iid coverage80 | .861683 | .823960 |
| iid width80 | .500706 | .597944 |
| diffusion variogram | .080261 | .097708 |
| C1 variogram | .110210 | .131934 |
| iid variogram | .149674 | .156750 |

CRPS相对C1降低28.13%/27.47%，相对iid降低20.22%/15.24%，概率和高值收益成立于同目标开发集，不代表独立测试、所有概率模型或全球图优势。真实zero/weak/strong条件下coverage80分别.693341/.593521/.395859及.684788/.653461/.475400；真实通量分层仅诊断，非严格条件校准。有限集合分位插值及零点质量可能影响coverage，但汇总文件无逐成员，未确认原因。单seed、acquisition bootstrap描述性。无保留年访问。

### Stage 9.3 冻结后处理与独立概率/点预测产品

新增 [scripts/stage9_calibrate.py](scripts/stage9_calibrate.py)，初始commit 5f9708ff4d65d30e2fadb80911e2354bf928f564，最终commit 23cccee53024ce9c8c31d6a089e7eb5948adc480，blob 514bba65f81346b735fd367e4f2c0a820f4e090d，全文读回一致。认证Stage9报告/最佳权重、Stage7报告/C1权重、原helper指纹、两个语料manifest、逐验证NPZ与几何；只加载原每年288开发观测，不加载保留年或训练NPZ，不训练/改权重。原每年48 checkpoint选择观测用于调参，剩余240用于开发检查，二者case不重叠；剩余数据此前已参与C1开发和Stage9最终汇总，不能称独立盲测。20步8成员先复现原epoch30选优RMSE/CRPS(5e-5容差)，全量288再复现20步16成员RMSE/CRPS。

固定同case/width/draw初始噪声，tune比较10/20/50/100 DDIM步及嵌套8/16/32/64成员（先生成64再评分prefix，不重复生成小集合）。以64成员双年等权CRPS，选距最优不超过1%且步数最少者；64成员用于最终开发评价，成员数量扫描用于诊断，不宣称64已充分尾部收敛。扫描计算3317760逐样本denoiser前向等价量，另需选中步数的校准fit和全288/year评估、20步16成员复现（若选中20步则复用前16）；不估计真实服务器耗时。

后处理对数空间：l_j=log1p(F_j)，center=成员l_j均值，l'_j=(1-mix)*log1p(C1)+mix*center+shift+spread*(l_j-center)，F'_j=expm1(max(0,l'_j))；mix=0/.5/1，spread=.75/1/1.25/1.5，shift=-.05/0/.05，共36个固定候选，含严格identity(1,1,0)，无需再训练，非负无上限。扩散和iid各自同网格同规则拟合：每年CRPS不超过各自raw的101%，选两年|coverage80-.8|平均最小，平局优先较低CRPS；同时记录纯CRPS最小候选供解释，不以其替代预设选择。1%为开发启发式非统计非劣界值；不可用真值分层在推理选择系数。若无收益identity保留。评估calibrated iid避免把通用校准收益当扩散独有优势。另独立点产品物理空间blend=(1-lambda)*C1+lambda*raw ensemble mean，lambda=0/.25/.5/.75/1；同两年度RMSE各<=C1*1.01条件下最小等权归一化strong RMSE/peak AE/edge MAE，另记录最小RMSE lambda；lambda=0为可用退路。点产品不必等于概率产品的均值，报告清晰区分，不借点混合掩盖概率问题。

全576固定观测同时报告all/tune/remaining，并按年、宽度、acquisition等权；C1、原Stage9、选中采样扩散、校准扩散、iid、同规则校准iid、点hybrid及插值。集合均值与逐成员平均指标（raw/selected/calibrated diffusion）；CRPS/fair CRPS、variogram、50/80/90/95% coverage与宽度、80%上下尾miss、lower80严格零比例、非插值外向order-statistic覆盖/宽度、tie-aware randomized verification rank 10 bins、exact zero/nearzero<=.01/strong>=1 Brier与预测/观测频率及分箱可靠性mass/p/y（按sector/acquisition等权，不把有限集合rank当精确连续CDF PIT）。配对RMSE/CRPS差及描述性acquisition bootstrap，逐扇区JSONL留服务器。冻结配置写入报告，后续仅根据remaining开发检查决定是否采用；若仍有明显不足再考虑训练或更强概率基线，不能用2008/09/16调参。当前仍仅验证query observed-support人工遮挡，并非自然未测全球图。

源码提交后读回一致，完整Python自测及NPU smoke尚未实际执行。自测含原扩散数学/网络测试、变换identity与非负、CRPS一致性、rank归一、零/高值事件Brier；smoke每年2 tune+2 remaining、2/4步与2/4成员，独立目录。新脚本无训练或自动断点续跑；中断保留已有报告，若需重跑用新--output-root，不删原记录。运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage9_calibrate.py --self-test && python -B aurora_v2/scripts/stage9_calibrate.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage9_calibrate.py --device npu:0 > logs/stage9_calibrate.log 2>&1 < /dev/null &
```
只返回 stage9_calibrate/stage9_calibrate_summary.json；smoke失败返回stage9_calibrate_smoke同名报告，不启动正式评价。V1、先前权重和语料保持不变。


## Stage 9.3验收、第一版V2推理冻结及Stage 10（2026-12-14）

服务器 stage9_calibrate_summary.json 2980174 bytes，SHA256 59ad1adfff0fadb7d2d375ff172ecf4b666f22431444f06cdf01a2d93cbac822，sampling_calibration_complete、errors=[]、reserved_years_opened=false、training_performed=false。与Stage9原选优及全固定验证20步8/16成员的RMSE/CRPS复现差均为0。每年48 tune、240 remaining，均开发数据。64成员下10/20/50/100步双年CRPS .1492295686/.1481057182/.1479587081/.1480441184，按预设最少步数且距最优1%选10步；64成员相对原16成员的每扇区前向量640 vs320，非总体加速。增加成员改善经验CRPS和均值精度，不代表无限集合分布改善；10步64成员的remaining fair CRPS .138946/.186343略高于原20步16成员 .137287/.184477。

| remaining每年240次/720扇区 | 2007 RMSE | 2015 RMSE | 2007 CRPS | 2015 CRPS |
|---|---:|---:|---:|---:|
| 插值 | .639688 | .780124 | — | — |
| C1 | .494655 | .606806 | .201419 | .268583 |
| 原扩散20步16成员 | .501871 | .619464 | .144798 | .195178 |
| 新扩散10步64成员 | .490744 | .605022 | .140570 | .188656 |
| 校准扩散 | .492630 | .604348 | .141435 | .188997 |
| iid校准 | .510122 | .619035 | .170027 | .219261 |

新扩散-C1 RMSE差-.003910789 CI[-.006109756,-.001776096]、-.001784041 CI[-.004483739,.000909050]，109/240、110/240 wins；校准扩散-C1 RMSE差-.002024825、-.002457471，两年描述性CI均负；不改原点产品预设。新扩散强通量RMSE1.711667/1.694424 vs C1 1.762287/1.735670，peak AE2.917439/3.058548 vs3.061012/3.180613，edge MAE .215257/.278106 vs .210237/.272197，仍不能证明结构位置更准。校准扩散相对校准iid CRPS差-.028592446 CI[-.030452583,-.026822783]、-.030263216 CI[-.032121464,-.028367008]，各240/240 wins；相对C1 CRPS降低29.78%/29.63%。注意仅与本次简单随机基线比较，不能证明优于所有条件概率方法。

固定配置 steps=10, draws=64, diffusion_calibration=[0,1,-.05], iid_calibration=[0,1,.05], point_lambda=1.0（纯RMSE最优lambda=.75，但按原结构约束规则选择1；不使用remaining重新挑选）。点产品未校准集合物理均值，概率产品按固定对数中心/离散/偏移变换；两者不是同一个分布均值。扩散校准将log中心换成C1 log再减.05，保留成员log偏差并做非负投影。remaining raw→calibrated coverage80 .729488→.877204/.701377→.848793；width80 .418984→.399964/.604847→.583898；zero Brier .388003→.102744/.377268→.119592；预测严格zero概率 .302493→.749282/.265445→.669069，观测zero .790198/.721439。下尾miss .201023→.049250/.216765→.065226；下分位恰为0比例 .646471→.847534/.574786→.781874。支持零点质量是覆盖敏感性的重要因素，不证明epoch15的具体原因。覆盖80从不足转为过覆盖，coverage50校准后.814240/.764469，高通量coverage80 .376913/.463226，95%总体覆盖 .921703/.905920，仍不充分校准；近零Brier反而恶化，高通量Brier变化很小。校准CRPS小幅恶化.615%/.181%，保留raw与calibrated均供独立评价，不能以80%覆盖率单项宣称成功。以上结论仍开发验证、单seed，决定停止对2007/2015反复调参。

### Stage 10冻结独立年度验证

新增 [scripts/stage10_frozen_test.py](scripts/stage10_frozen_test.py) commit af440dcbe3e55acfb9d205d59d50daf6c31d59d6、blob 80adb51e4b0a9a3a2928b982eff5515392072415，GitHub全文读回一致。冻结上述参数、C1及扩散权重SHA、Stage7/9/9.3报告、原helper SHA及5个QC/目录/网格源文件Git blob SHA。没有任何训练、scaler/校准重拟合或按test结果选模型的路径。--self-test复用前序数学/网络/QC测试及固定选样/源文件检查；--smoke仅原开发每年4次、4步4成员（原对照2步2成员）；仅显式--run-test打开2016（未来时间外推）然后2008（历史未见年度），2009继续不读。运行前记录frozen配置与指纹；开启年在报告中记录，失败也不标为未访问。

使用原目录catalog、exact identity重复排除、同月 acquisition、case-name冲突全隔离、原电子通量global/proton/UT/坐标/QC产品版本及原80x96 grid；逐月核验全部候选，但只按原三种1/2/4h遮挡均可用的几何资格和时间ordinal取24/月、288/年、864扇区/年。与开发验证相同选样逻辑，不按强度或预测效果筛选；仅新测试实际合格数待执行，不预设；QC/schema处理异常阻塞而非静默放宽。统计排除、产品/校准版本、候选与支持情况、选中源SHA及几何，未使用OMNI或OVATION。每年分别报告raw Stage9 20/16、frozen10/64、fixed calibrated、iid及calibrated iid、C1、zero、periodic interpolation；同Q评分，保留边际/结构概率指标、逐成员指标、逐宽、覆盖和Brier、随机化秩、逐扇区JSONL。主要比较点RMSE vs C1/插值及校准概率CRPS vs 校准iid/C1，按acquisition及月份分块bootstrap描述性区间（12个块，不等同风暴独立或统计显著性保证）。每月第一选中观测4h保存私有示例NPZ，真实支持和K/Q、点图、概率均值、80%区间、前4成员，K硬保留，K|Q外NaN，不挑好看的例子。禁止上传原始数据/权重/私有图到公开仓库。此阶段仍是observed-support留出重建，非自然未测区域/全球图验证。若测试未获预期效果如实报告，不使用这两个已打开年度重新调参；后续修改需新协议并保留2009。原V1及历史实验不修改。源码未执行完整自测及NPU smoke；不宣称独立结果已取得。没有自动断点续跑，异常后保留原报告，先核对是否已打开测试年。

运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage10_frozen_test.py --self-test && python -B aurora_v2/scripts/stage10_frozen_test.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage10_frozen_test.py --run-test --device npu:0 > logs/stage10_frozen_test.log 2>&1 < /dev/null &
```
仅在自测和开发Smoke通过后执行--run-test。返回 stage10_frozen_test/stage10_summary.json；smoke失败回stage10_smoke同名报告，不开启测试年。正常status=frozen_test_complete，reserved_years_opened=[2016,2008]，reserve_2009_opened=false。


## Stage 10中断验收及可用月份协议修正（2026-12-15）

首次正式测试报告 stage10_summary.json 10997 bytes，SHA256 fa317164c91df9502787b30439a2d300476853a21053ed1401e3fdb0046c1379，status blocked，唯一异常 ValueError: Too few all-three-mask acquisitions in month。2016已读取QC通量，2008/2009未开启，results={}、training_performed=false、calibration_refit=false；不是模型误差或NPU训练异常。2016目录3205文件、无exact duplicate或无效名，跨月排除6，身份冲突排除12，剩3187；2016年1–8月处理数399/385/420/408/417/416/431/311，合计3187，三宽合格396/380/413/404/417/413/430/310，合计3163；无processing_error，各月已选择24，共192，9月无记录导致原硬性12月选样阻塞。全部候选已耗尽，9–12月缺可用目录观测。不能称2016完整年度或未访问盲测；此次仅QC统计已访问、未生成预测，冻结模型与参数均不调整。保留原失败报告和原输出。

修正 [scripts/stage10_frozen_test.py](scripts/stage10_frozen_test.py) commit 9b9ab0571d1f4e3e975d8b577dbe9a973f21a010、blob 1f54d4d8e0a6960da429fa63cab1cb3bc25d5b30。先验证原失败报告SHA、空results、已开启2016、无训练/校准变更；2016目录及逐月候选/合格数量与首次一致才继续。仅无catalog acquisition月份可跳过，存在记录但QC/几何合格不足24仍阻塞，不放宽产品/观测QC，不按通量或预测误差挑选月份或样本。记录各月目录数、selected或no_catalog_acquisitions、实际覆盖月份和full_calendar_year；2016固定1–8月192次/576扇区，2008按同规则，若12月均有足够观测则288次/864扇区；总预计480次/1440扇区，不预认定2008数量。月份bootstrap实际8或12块，保留描述性解释。原模型权重、10步64成员、校准(0,1,-.05)、iid(0,1,.05)、点lambda=1、三种遮挡、全部评价方法、种子均不变。2016初次QC访问史永久写入previous_attempt_opened，独立于开发但非未查看原始数据；2009仍保留。新输出 stage10_smoke_v2 和 stage10_frozen_test_v2，不覆盖旧结果。已提交源码并全文读回，新脚本服务器自测与Smoke尚未执行。仅修复可用月份协议，无新预测结果。

```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage10_frozen_test.py --self-test && python -B aurora_v2/scripts/stage10_frozen_test.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage10_frozen_test.py --run-test --device npu:0 > logs/stage10_frozen_test_v2.log 2>&1 < /dev/null &
```
自测及Smoke通过后才正式运行。返回 stage10_frozen_test_v2/stage10_summary.json；Smoke失败返回stage10_smoke_v2同名报告；保留首次 stage10_frozen_test/stage10_summary.json 供SHA验证，不删除/修改。


## Stage 10部分验收：2016成功、2008读取异常及续跑协议（2026-12-15）

第二次报告 stage10_summary.json 523986 bytes，SHA256 9b31410fd55cdec898a2f1a475d57e4ffc72e153296741ffbb7401ba31cf399d，原脚本SHA256 3afddf6b0d532c926301792af25ac4e8c7abbe50c8abd475b644035b90af8deb。status blocked，但results包含完整2016；reserved_years_opened=[2016,2008]，2009仍未打开，无训练/校准重拟合，冻结指纹及参数不变。2016原3187候选、3163三宽合格，1–8月各24次、192次/576扇区，9–12月目录为空。2016实际评价用时389.859s（仅本次设备/配置），8个固定示例，结果不重复推理。

| 2016年1–8月 | RMSE | CRPS |
|---|---:|---:|
| zero | .999187 | — |
| periodic interpolation | .863905 | — |
| frozen C1 | .669060 | .284872 |
| raw Stage9 20/16 | .676805 | .207847 |
| iid 10/64对应集合 | .681252 | .239019 |
| calibrated iid | .675619 | .234474 |
| V2-Point / raw diffusion 10/64 | .663199 | .201660 |
| V2-Probability / calibrated diffusion mean | .666180 | .202794 |

V2-Point vs C1 RMSE降低.876%，vs interpolation降低23.232%；1/2/4h C1 .598550/.662757/.745872→V2 .596586/.656984/.736027。配对delta -.005860989，92/192 wins，acquisition bootstrap95%[-.012120477,-.001481803]，month bootstrap[-.011434690,-.001801491]（8块）；vs interpolation delta-.200706203，188/192 wins，acquisition CI[-.233321666,-.170999713]、month CI[-.241404188,-.158491001]。C1→V2-Point strong RMSE1.925416→1.866367、peak AE3.509303→3.343825、edge MAE .288638→.295032、bias -.066400→-.045710、MAE .284872→.286300。不能宣称所有点指标或结构位置全面改善。

固定校准扩散CRPS相对C1降低28.812%、校准iid降低13.511%，两者均192/192 acquisition wins；vs calibrated iid delta-.031680101，acquisition CI[-.034158616,-.029368292]、month CI[-.034479780,-.029018226]，vs C1 delta-.082078085、month CI[-.092569855,-.069996014]。raw/calibrated diffusion fair CRPS .199361/.200574，校准后CRPS较raw增加.562%。coverage50 .465217→.770977、80 .688366→.849761、95 .852935→.905794；width80 .600152→.579807、strong coverage80 .441084→.430004；zero Brier .396979→.116712，pred zero .261221→.681964 vs obs .739113；variogram raw/calibrated .102013/.101893 vs C1 .144307/calibrated iid .148304。独立时间外推支持概率评分收益，但非充分校准或全球自然缺测图验证；时间相关、单seed、8月分块限制保留。不得据2016再挑参数。

2008目录5049记录，跨月排除10、身份冲突44、eligible4995；1–9月处理3743，1–8月已选192但尚无2008模型评价。9月395候选、380三宽合格、382 prepared、11 no eligible mask、1 no electron support、1 processing error：NetCDF HDF errno -101，单条读取失败（.253%该月候选），并非已知schema或模型推理异常；尚不能断言文件永久损坏。10–12月尚未QC。原严格程序遇任何读取异常阻塞，此次按数据可读性预先修正续跑规则，保留原报告。2016、2008通量访问史如实记录；2009仍冻结。

修正 [scripts/stage10_frozen_test.py](scripts/stage10_frozen_test.py) commit a80a705af699a8fc02b116a0610515a0187323ce，blob 57f007c7d7de3e13c750707785ae3164bcc5599b，全文读回一致。认证两次失败报告、所有原权重和helper/冻结QC源；只对qc.read_qc产生的OSError errno=-101且消息含NetCDF: HDF error重试一次，恢复则正常原QC，持续失败则整acquisition排除，记录case/文件名/源SHA/两次错误；单月排除率不得超过1%（新增保守完整性阈值，非统计保证），其它错误照常阻塞、仍要求每月24三宽合格及2008完整12月。处理规则对2008全部月份一致，不读取预测误差决定排除，不改模型/几何/QC标准，不改原数据。核对2008目录及此前已处理月份候选数与v2报告一致；预期288次/864扇区，实际待运行。若再出现其它异常或超过预算先报告，不能自动放宽。先从v2报告与旧2016/per_sector.jsonl逐方法核对192×3目标ID并重算aggregate完全一致，复制原JSONL和8示例NPZ至新目录，SHA核对；不读取2016原始EDR或重复推理，保留2016结果原值。新报告明确继承来源、opened_in_this_run=[2008]、累计已访问[2016,2008]、2009仍未打开。开发Smoke不重新打开测试原始数据；测试全流程与旧artifact存在性/重算仍待服务器验证。本地仅用隔离的同定义Python辅助函数实际测试正常/重试成功/持续失败/非匹配错误传播/1%门槛通过，不代表完整脚本或NPU执行通过。

运行：
```bash
cd /home/docker/code/Aurora_DDPM_total
git pull --ff-only origin main
python -B aurora_v2/scripts/stage10_frozen_test.py --self-test && python -B aurora_v2/scripts/stage10_frozen_test.py --smoke --device npu:0
mkdir -p logs
nohup python -u -B aurora_v2/scripts/stage10_frozen_test.py --run-test --device npu:0 > logs/stage10_frozen_test_v3.log 2>&1 < /dev/null &
```
保留stage10_frozen_test及stage10_frozen_test_v2（报告、2016逐扇区及示例）。新结果stage10_frozen_test_v3/stage10_summary.json；Smoke失败stage10_smoke_v3同名报告，不启动正式续跑。最终两年结果预期480观测/1440扇区；只有完整2008完成才全阶段验收。


## Stage 10正式验收：冻结V2第一版双年度测试完成（2026-12-15）

最终服务器报告 stage10_summary.json 1078366 bytes，SHA256 36e5fd838f37aeca4f182dd469ccf6efefbd9ba942dd397d061c965e059b7028；status=frozen_test_complete，errors=[]，smoke=false，training_performed=false，calibration_refit=false。脚本SHA256 275e51c06c4478fd0f26e5c6ee42f5492d7aa3df59c22c9102e1670db82ac16b，对应 a80a705 已冻结源码。前两次中断报告、Stage9.3报告、C1与扩散checkpoint SHA均保持原记录。opened_in_this_run=[2008]、reserved_years_opened=[2016,2008]、reserve_2009_opened=false。完整读取新旧JSON并逐字段比较，2016 corpus及results完全一致；服务器报告显示逐扇区重算认证完成，已有JSONL与8个NPZ SHA复制核验通过，inference_repeated=false。未直接从本地访问服务器原始JSONL/NPZ。

| 语料 | 2008 | 2016 |
|---|---:|---:|
| 月份 | 1–12 | 1–8 |
| 原始NC | 5049 | 3205 |
| 跨月/身份冲突排除 | 10/44 | 6/12 |
| QC候选 | 4995 | 3187 |
| prepared | 4919 | 3169 |
| 三宽合格 | 4916 | 3163 |
| no electron support/no eligible mask | 10/65 | 5/13 |
| persistent HDF exclusion | 1 | 0 |
| 测试观测/扇区 | 288/864 | 192/576 |
| 目标像素呈现 | 244848 | 160309 |

2008年9月原单一errno -101 HDF错误重试仍失败，按先前协议隔离整个acquisition，1/395=.2532%低于1%阈值；记录原文件SHA，无其它failure_histogram异常，未修改数据/原QC或按预测效果排除。2008所有12月均满足24次配额。2016仅1–8月本地可用，不能称完整年度。共480独立于开发的观测、1440查询扇区、405157目标像素呈现（同观测不同宽度可重叠，不是独立像素数）。20个预固定示例；2008评价耗时559.643s、2016继承389.859s，均含多种对照及概率指标计算，不是单次产品延迟。

| 点预测RMSE | 2008 | 2016 |
|---|---:|---:|
| zero | .67790144 | .99918702 |
| periodic interpolation | .61753243 | .86390495 |
| C1 | .48735560 | .66905974 |
| raw Stage9 20/16 | .49404275 | .67680459 |
| iid | .51239679 | .68125244 |
| iid calibrated | .50271309 | .67561878 |
| V2-Point raw 10/64 | .48482187 | .66319875 |
| calibrated diffusion mean | .48459122 | .66617967 |

V2-Point相对C1 RMSE降低.5199%/.8760%，相对插值降低21.4905%/23.2324%。2008 C1 1/2/4h .42787487/.49837764/.53581429→V2 .42907323/.49461351/.53077886（1h退化.28%）；2016 .59855045/.66275724/.74587151→.59658569/.65698401/.73602654。V2-C1配对delta 2008 -.00253373587、148/288 wins，acquisition CI[-.004463895,-.000481027]、month CI[-.004987984,-.000188402]；2016 -.00586098898、92/192 wins，acquisition CI[-.012120477,-.001481803]、month CI[-.011434690,-.001801491]。V2-interp 2008 -.132710568、267/288 wins、acquisition CI[-.152723454,-.114862682]、month CI[-.159414218,-.104461063]；2016 -.200706203、188/192 wins、acquisition CI[-.233321666,-.170999713]、month CI[-.241404188,-.158491001]。平均误差改善小，12/8月分块描述性，非风暴独立假设或所有观测获胜。

| C1 → V2-Point | 2008 | 2016 |
|---|---|---|
| MAE | .19456936 → .19499453 | .28487170 → .28630028 |
| bias | -.04914676 → -.03496309 | -.06639961 → -.04570969 |
| peak AE | 2.87623178 → 2.75114481 | 3.50930266 → 3.34382532 |
| peak ratio | .43397357 → .48485619 | .47816183 → .52343986 |
| strong RMSE | 1.75452216 → 1.71007816 | 1.92541596 → 1.86636664 |
| edge MAE | .20374778 → .20864545 | .28863836 → .29503224 |
| edge ratio | .40383459 → .58115572 | .33165764 → .43411111 |

Peak AE降低4.35%/4.72%，strong RMSE降低2.53%/3.07%，edge MAE恶化2.40%/2.22%，MAE轻微恶化；插值peak AE2.42773377/3.12583348仍低于V2，不能宣称最佳峰值或结构位置全面改善。raw单成员平均RMSE .60577362/.83110738、peak ratio1.11726150/1.02274136、edge ratio1.39754188/1.07718344，不作oracle选样或把随机成员当最佳点预测。

| 概率指标 | 2008 | 2016 |
|---|---:|---:|
| C1 CRPS | .19456936 | .28487170 |
| iid CRPS | .17171419 | .23901899 |
| calibrated iid CRPS | .16527797 | .23447372 |
| raw 20/16 CRPS | .14176402 | .20784739 |
| raw 10/64 CRPS | .13770469 | .20165982 |
| calibrated diffusion CRPS | .13795283 | .20279362 |
| calibrated diffusion fair CRPS | .13648063 | .20057429 |
| calibrated iid fair CRPS | .16346179 | .23223531 |
| raw 20/16 fair CRPS | .13460728 | .19722903 |
| raw 10/64 fair CRPS | .13616416 | .19936145 |

校准扩散CRPS相对C1降低29.0984%/28.8123%，vs calibrated iid降低16.5328%/13.5112%。vs calibrated iid delta 2008 -.027325138、287/288 wins、acquisition CI[-.028835572,-.026018692]、month CI[-.029388337,-.025364816]；2016 -.031680101、192/192 wins、acquisition CI[-.034158616,-.029368292]、month CI[-.034479780,-.029018226]。vs C1 2008 -.056616533、288/288 wins、month CI[-.068747563,-.045006979]，2016 -.082078085、192/192 wins、month CI[-.092569855,-.069996014]。raw vs iid 两年全部480/480 acquisition wins。校准CRPS较raw增.1802%/.5622%，2008配对区间跨零、2016描述性区间为正。64成员经验CRPS优于20/16，但fair CRPS略差，不归因于采样分布本身改进。

| 校准前 → 校准后 | 2008 | 2016 |
|---|---|---|
| coverage50 | .549893 → .825897 | .465217 → .770977 |
| coverage80 | .753949 → .884800 | .688366 → .849761 |
| coverage90 | .833728 → .910553 | .783542 → .883758 |
| coverage95 | .891399 → .927287 | .852935 → .905794 |
| width80 | .397935 → .380488 | .600152 → .579807 |
| strong coverage80 | .376385 → .362812 | .441084 → .430004 |
| zero Brier | .378306 → .092871 | .396979 → .116712 |
| predicted strict-zero frequency | .315995 → .763514 | .261221 → .681964 |
| observed zero frequency | .801793 | .739113 |
| variogram | .075461 → .075312 | .102013 → .101893 |

Zero Brier改善75.45%/70.60%，仍存在50%与80%过覆盖、95%及强通量欠覆盖；校准不是全面成功。calibrated variogram .075312/.101893 vs C1 .107032/.144307、calibrated iid .128185/.148304。证据支持较好的条件概率预测及相邻边结构概率评分，而非准确定位每个峰、完美校准、或优于所有可能概率模型。真实通量分层覆盖仅诊断。单seed、仪器/校准版本、时间相关与固定几何样本选择限制保留。

### 冻结结论与下一阶段

第一版V2实验开发完成，保留全部权重与双年度结果。点产品为冻结10步64成员的原始物理集合均值（lambda=1），概率产品为同集合固定对数变换(0,1,-.05)，不因2008校准均值RMSE略低而改产品，不因测试覆盖率再调参。无OVATION/solar强制输入。独立评价只支持原始SSUSI观测支持内1/2/4h人工查询重建；不宣称全球完整极光图、自然未观测区域、预报或独立仪器泛化已验证。2009继续冻结；若以后开发显式零膨胀/更强概率基线/多seed或新查询几何，另立协议，不能以2008/2016重新调参后还称独立测试。V1不修改。

下一阶段为证据整理和论文写作准备，不是新训练。服务器已有 stage10_frozen_test_v3/{2008,2016}/per_sector.jsonl 及各月第一例4h NPZ（12+8）；建议仅在私有环境打包最终报告、两份逐扇区表和20个预选示例，用于真实案例图、误差分布、校准曲线和结果表。当前对话仅持有最终汇总JSON，尚未读取原示例数组或逐扇区文件，不能伪造真实重建图；不上传私有数据、模型权重、稿件或服务器原始报告到公开GitHub。现有阶段不需要任何新NPU作业。
