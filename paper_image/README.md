# Aurora DDPM 论文图

所有日期和时刻均为 UTC。每张图提供 330 dpi PNG 和 PDF，图上不附方法段落。

|位置|内容|
|---|---|
| `data_image/{polar,ssusi}` | 实测电子能量通量与同时段 OVATION Prime |
| `result_image/ovation/{1997,2006}` | 两组年度权重各对应一个 OVATION 验证样本。数字表示训练年份，图顶是样本时间 |
| `result_image/reconstruction/{polar,ssusi}` | 平静和强太阳风下的原始观测、条件重构、OVATION。后缀 `_outline` 标出填补边界 |
| `result_image/holdout/{polar,ssusi}` | 卫星实测留出、两种 DDPM 和两种基线、带符号差值与纬度分析 |
| `result_image/contribution/{polar,ssusi}` | 剩余观测对同一留出区 MAE、RMSE 的影响 |
| `code/records` | 绘图样本、检查点、按例误差、汇总和校验记录 |

## 观测与时间

使用仓库内 Polar/UVI 北半球 LBHL 的 80 × 96 AACGM-v2 日产品。以曝光中点匹配，保留质量标志为零、原覆盖率超过 12% 的帧，每个五分钟时间格保留首个合格样本。按磁纬最近行对应 OVATION 的 50° 至 90° 等间隔网格，MLT 从半格偏移的中心以相邻观测数加权对齐到整刻，要求两侧均有效，跨午夜循环。掩膜对应对齐后支持域。保留真实零值，不按 40 截断。mW/m² 与 erg cm⁻² s⁻¹ 数值相等。

SSUSI 来自 2006 年 F16 EDR-AURORA 北半球轨道。扫描年积日 1–45、320–365 及其余年积日为 10 的倍数的文件，非全年轨道普查。用 UT_N 正值确定直接支持，排除无效值后直接按 MLAT 和循环 MLT 分箱。以相对轨道起始时刻展开后的 UT_N 中位时间为代表时刻。条带跨越多个时刻，图中时间为近似代表。未对缺测区预插值。

从年度训练缓存匹配最近有效五分钟 OVATION 和同帧五维条件，最大偏差 150 秒。保留 60°–80° 内覆盖至少 11% 且不低于 15 个通量超过 0.2 的网格。两种卫星为训练同年的真实观测，模拟驱动可能和训练帧重叠，不能称为独立跨年测试。四格图的合成案例来自其他年份的验证集。

## 图示与推理

Polar 用 1997 年条件和无条件权重，SSUSI 用 2006 年的两套权重。采用本次运行时的 best.pt，均为第 70 轮。数据和模型使用同一年度训练归一化。按项目 OvationDDPM.sample 执行 120 个基础步、跳长 10、重复数 3。图示使用固定种子 8711。已知像素原样保留，模型在缺测区输出受训练归一化范围约束。实测峰值可能远高于模拟数据。蓝色地球图采用本地 Blue Marble 底图和近似日夜分界，120 km 高度 AACGM-v2 转地理显示。色标上端三角表示超限值按最高颜色显示，原始数值和误差计算不截断。地球图仅对可视化低通量做透明度过渡。红线是对齐后填补区边界，包含磁纬 50° 外沿。

按 Vsw 划分展示用平静与强风两组。平静取速度 ≤360 km/s、动压 <3 nPa、GSM Bz ≥−3 nT，强风取速度 ≥580 km/s、Bz <−1 nT。该标签不表示 Kp 分类。优先选择可见极光且缺测较多的案例。Polar 重构两帧的对齐后观测覆盖率限定在 19%–36%。图示是个例，不能用于归因单个太阳风参数。

## 人工遮挡与观测贡献

人为移除宽度 8 h MLT 的扇区内全部实测点，灰色是原本无观测的区域，浅沙色是人为隐藏区。遮挡中心按观测覆盖和剩余观测支撑选择。图 c–f 都在保留原观测的前提下填充隐藏区，空间插值采用极区平面线性三角插值，凸包外用最近邻。g 为遮挡区条件减无条件的有符号通量差。正值表示条件模型输出较高，不能据此判断误差大小。h 和 i 只比较 60°–80° 范围内有留出真值的共同位置。每两列合成 0.5 h MLT，h 为通量加权中心纬度，支持少于 8 个纬格或总量接近零时留空。i 取观测纬向总通量最大的分箱。图例案例按观测形态和剖面完整度选择，误差分析保留全部入选案例。

各卫星 30 例。Polar 按 10 天每天 3 帧，间隔至少 90 分钟。SSUSI 按 30 天每天 1 条轨道。每个案例分别对条件和无条件模型，在相同模型、相同种子下，比较完全不提供观测与提供扇区外真实观测。条件模型两端都给相同太阳风。仅评估被遮挡且原来有值的 60°–80° 像素。先逐例逐种子计算误差，再对 5 个种子和案例等权平均。误差线为按 UTC 日聚类的 10,000 次配对 bootstrap 95% 区间。百分数为 100 × (有观测平均误差 / 无观测平均误差 − 1)，负号表示下降。连线按柱高等量上移，方便避开误差线。变化率的配对区间另存于 errors.json。相邻日期可能属于同一场事件，区间不代表所有地磁条件的总体效果。

## 复现

在项目根目录启用 torch 和 Ascend 环境后，导出项目根目录到 PYTHONPATH。脚本依赖此项目和服务器既有数据。推理前核查 best.pt 的 SHA-256 是否仍与记录一致，后续训练可能更新该文件。保留既有缓存时可以只重绘。下列顺序会重新生成本次专用缓存与图件。

```bash
export R=/home/docker/code/Aurora_DDPM_total
export C=/home/docker/data/private/AuroraData/paper_image
export PYTHONPATH="$R:$R/paper_image/code:$PYTHONPATH"
export MPLCONFIGDIR="$C/mpl" ASCEND_CACHE_PATH="$C/ascend" FIG_DEVICE=npu:1
mkdir -p "$C" "$MPLCONFIGDIR" "$ASCEND_CACHE_PATH"
cd "$C"
python -B "$R/paper_image/code/catalog.py"
python -B "$R/paper_image/code/prepare.py"
python -B "$R/paper_image/code/infer.py"
python -B "$R/paper_image/code/infer.py" replicate
python -B "$R/paper_image/code/earth.py" data recon
python -B "$R/paper_image/code/maps.py" sim holdout
python -B "$R/paper_image/code/contribution.py"
python -B "$R/paper_image/code/verify.py"
```
