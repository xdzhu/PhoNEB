# PhoNEB 变胞路径的理论与实现

本文说明 `phoneb/core.py` 使用的坐标、受力和应力约定。

## 1. 结构空间

设体系有 `N` 个原子。ASE 使用行向量存储 cell：

\[
 h = \begin{bmatrix} \mathbf h_1^T\\
 \mathbf h_2^T\\
 \mathbf h_3^T \end{bmatrix},
 \qquad
 \mathbf r_a = \mathbf s_a h,
\]

其中 `s_a` 是原子分数坐标的行向量，`r_a` 是笛卡尔坐标。取第一个 image 的 cell 为参考 cell `h_0`，以 deformation gradient `F` 参数化当前 cell：

\[
 h = h_0 F^T, \qquad F = (h_0^{-1}h)^T.
\]

因此，一个 image 的广义构型为

\[
 Q=(s_1,\ldots,s_N,F).
\]

当前代码允许分数坐标不包回 `[0,1)`，以便在周期边界上保留连续路径；写文件或用户明确要求时才进行 wrap。

### 原子映射和周期分支

NEB 的两个端点应有相同的原子组成，并在映射后有一致的元素顺序。
从 0.2.0 开始，`ph.interpolate` 默认使用最小镜像（`mic=True`）。
记对齐后的端点晶胞均值为 \(\bar h=(h_0+h_1)/2\)，映射并平移后的分数坐标差为
\(d_a=s_a^{(1)}-s_a^{(0)}\)。选择使笛卡尔位移最短的周期镜像

\[
 n_a\in\underset{n\in\mathbb Z^3,\; n_\alpha=0\ \mathrm{if}\ \neg\mathrm{pbc}_\alpha}
                 {\operatorname{argmin}}\ \|(d_a-n)\bar h\|_2,\qquad
 \Delta s_a=d_a-n_a .
\]

正交晶胞的周期分量可以逐项取整，恰好半胞时沿用 `numpy.rint` 的偶数取整规则。
对于非正交晶胞，逐项取整可能遗漏更短的位移。实现先用 ASE 补齐周期子空间的正交补，
在三维全周期时先约化晶格基，再用 [ASE 的 find_mic](https://docs.ase-lib.org/_modules/ase/geometry/geometry.html)
选择镜像。只有距离严格缩短超过 \(10^{-12}\) Å 时才替换原分支。
原子匹配、位移报告和插值使用相同的距离定义。
指定跨越一个或多个晶胞的运动时，应给出展开的端点并设置 `mic=False`。
映射错误会产生看似收敛但化学意义错误的路径，因此不能仅由能量结果反推 mapping 正确。

当前 API 默认使用 identity mapping，也可以传入最终端点的显式 permutation，或
使用 `mapping="auto"` 按元素分组后最小化周期几何距离。`validate_atom_mapping()`
返回每对原子的分数位移、平均 cell 度量下的笛卡尔距离和最大位移，供用户写入
manifest。自动 mapping 只是几何启发式；重构型相变仍应人工核对或提供显式 mapping。

对于周期晶体，两个端点的坐标原点也可能相差一个晶格平移。若直接对
`mapping="auto"` 的端点做插值，assignment 可能在不同原子上选择不一致的
MIC 分支，产生非物理的短键。`align_translation=True` 将公共周期平移和
同元素 assignment 联合优化：以原子对差值生成候选平移，对每个候选解元素分组
assignment，选择总几何距离最小者。该操作只改变最终端点的周期坐标 gauge，
不改变晶体的物理构型；但选出的 mapping 和平移仍应写入 manifest 并人工复核。

## 2. 优化器坐标和扩展度量

优化器不直接使用 `(s,F)`，而是使用具有长度量纲的向量

\[
 x(Q)=\left(\operatorname{vec}(s h_0),\;
 c\operatorname{vec}(F-I)\right),
\]

其中 `c = cell_scale`，默认取参考 cell 体积的立方根。两点之间的当前路径距离为

\[
 d_{ij}=\|x_i-x_j\|_2.
\]

这一定义把原子部分和 cell 部分放进同一欧氏空间，但 `c` 是度量选择，不是材料常数。改变 `c` 会改变 NEB 的路径几何和弹簧分配，必须作为收敛/敏感性参数报告。

当前实现默认在 `F` 中线性插值：

\[
 F(\lambda)=(1-\lambda)F_0+\lambda F_1.
\]

由于 `F_0=I`，只要中间 determinant 保持正值，该插值具有明确的数值含义。
`interpolate(..., cell_interpolation="log_strain")` 还支持在对齐整体
旋转后，对称正定 deformation gradient 的矩阵对数插值：

\[
 F(\lambda)=\exp\left[(1-\lambda)\log F_0+\lambda\log F_1\right].
\]

该策略保持正定 deformation 的几何平均路径，并在非正定或含有未移除整体旋转
时明确报错；用户可以传入 `(lambda, F0, F1) -> F` 的自定义回调处理更一般的
晶格路径。线性方式仍是默认兼容选项，所有策略都在每个 image 检查正的 cell
determinant。

## 3. 能量、焓和广义力

在外部静水压力 `P` 下，路径优化使用焓

\[
 H(Q)=E(Q)+P V(Q).
\]

代码要求 calculator 提供能量、原子 Cartesian forces 和应力张量。压力、能量和应力使用 ASE 内部兼容单位；对于实际 DFT calculator，适配层必须显式记录单位转换。

### 原子块

令 `f_a` 为 calculator 返回的 Cartesian 力，满足 `f_a=-\partial E/\partial r_a`。固定 cell 时，分数坐标共轭力为

\[
 g_{s,a}=f_a h^T.
\]

将其变换到优化器原子坐标 `x_a=s_a h_0` 后，得到

\[
 g_{x,a}=g_{s,a}h_0^{-T}.
\]

这对应 `fractional_force()` 和 `_force_to_x()` 的原子分支。

### cell 块

设 calculator 应力为 `\sigma`，体积为 `V`。当前 row-vector 实现先构造

\[
 W=-V(\sigma+P I),
\]

再将它变换到 `F` 的共轭广义力：

\[
 g_F = W F^{-T}.
\]

这里的符号和转置严格对应 `cell_force()` 中的
`solve(F, W.T).T`。这条公式必须用能量有限差分重新验证，尤其要覆盖非正交 cell、非零压力和应力张量非对角元；不同 DFT 程序的 stress/virial 符号不能默认相同。

由于优化器 cell 坐标是 `x_F=c(F-I)`，cell 块的优化器力为

\[
 g_{x_F}=g_F/c.
\]

因此 `_force_to_x()` 返回的完整广义力是

\[
 g_x=(g_{x,1},\ldots,g_{x,N},g_{x_F}).
\]

优化器梯度采用 `-g_x`，与 ASE 的 `get_gradient()` 约定一致。

## 4. VC-NEB 离散力

### 4.1 从普通固定 cell NEB 出发

当所有 image 共享一个不变的 cell，普通 NEB 的构型仅为 Cartesian 原子坐标
`R_i`。令 `f_i` 为真原子力、`tau_i` 为单位切线、
`d_i^+ = ||R_{i+1}-R_i||`、`d_i^- = ||R_i-R_{i-1}||`，则

\[
f_i^{\mathrm{NEB}}=f_i-(f_i\cdot\tau_i)\tau_i+
k_i(d_i^+-d_i^-)\tau_i.
\]

即真力只保留法向分量，弹簧只保留切向分量。CI 在普通 band 已形成真实内部能量峰
之后，把最高内部 image 的真力切向分量反转且去除弹簧；它不是对单调路径的自动默认
解释。将下述 cell 块全部冻结并令每个 image 使用同一 `h`，当前 VCNEB 公式严格退化为
这一固定 cell 构造。

### 4.2 扩展坐标中的 VC-NEB

对内部 image `i`，记 `H_i=H(Q_i)`，`x_i=x(Q_i)`。当前实现使用能量加权的 improved tangent：

\[
 \tau_i = \operatorname{normalize}\left(
 |H_{i+1}-H_i|(x_{i+1}-x_i)
 +|H_{i-1}-H_i|(x_{i-1}-x_i)
 \right),
\]

在能量沿路径严格上升或严格下降时退化为相应的单侧切线。若切线范数太小，代码回退到正向差分；仍为零时返回零切线。

真实广义力在切线法向的分量为

\[
 g_i^\perp=g_i-(g_i\cdot\tau_i)\tau_i.
\]

相邻 image 距离为

\[
 d_i^+=\|x_{i+1}-x_i\|,\qquad
 d_i^-=\|x_i-x_{i-1}\|.
\]

弹簧力为

\[
 g_i^\mathrm{spring}=k_i(d_i^+-d_i^-)\tau_i.
\]

普通 VC-NEB 力为

\[
 g_i^\mathrm{NEB}=g_i^\perp+g_i^\mathrm{spring}.
\]

这意味着真实原子力和 cell 广义力先统一变换到同一个 `x` 空间，再做切线分解；不能分别对原子和 cell 使用两个互不相容的 reaction coordinate。

## 5. Climbing image

当前实现选取内部焓最高的 image 作为 climbing image。其力替换为

\[
 g_i^\mathrm{CI}=g_i-2(g_i\cdot\tau_i)\tau_i,
\]

即反转切线方向的真实力，不再叠加弹簧力。最终是否是一阶鞍点仍需检查全空间梯度、受限方向和 Hessian/负曲率诊断；“CI 收敛”本身不足以证明鞍点类型。

还必须区分“最高内部 image”和“内部势垒”。代码将内部 image 标记为局部峰，
并只有在该峰的焓高于两个端点时才标记 `has_interior_barrier=True`。若路径从一个
端点单调下降到另一个端点，最高内部 image 仍可被公式选中，但这不构成过渡态；
此时 `saddle_diagnostics()` 给出 `ci_warning`，结果应报告为无内部势垒或尚未解析，
不能仅凭负的局部切线曲率声称找到了鞍点。该判断是诊断层，不改变用户显式要求的
CI 力公式。

## 6. 掩码与约束

若原子 mask 为 `m_{a\alpha}\in\{0,1\}`，cell mask 为 `m^F_{\alpha\beta}`，当前实现只允许活动分量参与：

\[
 g_x\leftarrow m_x\odot g_x,
 \qquad
 \Delta x\leftarrow m_x\odot\Delta x.
\]

非活动分量在 `set_x()` 中保持 image 当前值，并不被重置到端点 cell。因而 atom/cell mask 是硬的分量冻结，不是一般线性模式约束。

## 7. 模式功能的三个层次

### 7.1 模式引导初始路径

给定归一化模式向量 `v` 和基准线性插值 `Q_i^0`，当前 `interpolate(..., mode=trial)` 使用内部 image 的端点为零包络：

\[
 Q_i=Q_i^0+A\,b(\lambda_i)v,
 \qquad \lambda_i=i/(M-1),
\]

其中 `b` 可取 `sin(pi lambda)`、`4 lambda(1-lambda)` 或线性包络。端点严格不变；后续普通 VC-NEB 仍在全空间优化。因此它是初始路径生成器，不是约束 MEP。
该接口复用结构插值的 `cell_interpolation`、`mapping`、`align_translation` 和几何阈值参数，
因此模式引导不会绕过周期端点 gauge 对齐或 calculator-free 路径预检。

### 7.2 严格模式子空间

严格模式约束定义活动子空间 `S=span{v_1,...,v_K}`，并将每轮广义更新投影到 `S`：

\[
 g_S=P_Sg_x,
 \qquad P_S=V(V^TV)^{-1}V^T,
\]

或在约化坐标中直接优化。当前代码通过 `build_mode_basis()` 将模式写成
VCNEB 的扩展 `x` 坐标列向量，再用 SVD 得到数值正交基；`constraint_mode="subspace"`
要求端点位移属于该子空间，并在初始化和每次 `set_x()` 时回投影。
`constraint_mode="projected"` 则以每个内部 image 的初始坐标为仿射参考，只约束优化更新。
对于质量加权模式，`V^TV` 必须替换为相应质量/扩展度量内积；当前实现的
`build_mode_basis()` 在归一化阶段显式处理质量加权输入，但严格的动力学质量度量仍需单独验证。
`interpolate(..., mode=trial)` 仍然只是初始路径生成器，不能替代上述约束接口。

三种语义的可重复对照由 `examples/compare_mode_path_variants.py` 给出：
无约束 VCNEB、模式引导初始路径后释放到无约束 VCNEB，以及严格的原子--cell
联合模式子空间。七个 image、`fmax=0.002 eV/A` 的耦合解析势结果分别给出
`0.2500058`、`0.2500251` 和 `0.2500000 eV` 的能垒；三者均定位到同一
内部鞍点，严格模式分支的初始路径已经是解析最小能量路径。该结果验证的是
算法语义和实现一致性，不把受限鞍点自动解释成全空间一阶鞍点。

对于带噪声的初始路径，CI 应采用两阶段协议：先以 `climb=False` 松弛普通
NEB，再在同一组 image 上以 `climb=True` 精修鞍点。若一开始就打开 CI，最高能量
image 可能在路径尚未成形时被错误选中，导致图像折返但投影梯度仍然很小。因而
收敛报告必须同时检查 `path_diagnostics()` 中的真实原子力、应力、cell 广义力和
路径几何；`saddle_diagnostics()` 的 residual 是投影后的 NEB 残差，不等价于
完整物理梯度。其兼容字段 `tangential_force_eV_per_A` 也是 **NEB 残差**
的切向分量：普通 NEB 中主要是弹簧力，即使接近零，也不能推断最高像
沿反应坐标驻定。应另看 `true_tangential_force_eV_per_A` 和
`true_generalized_force_max_vector_eV_per_A`；负的离散路径切向曲率
也不能代替全变量胞 Hessian 指数检查。四个固定随机扰动种子与两种
cell 插值的八个解析案例均通过该
两阶段协议，最大能垒误差为 `1.28e-4 eV`。

### 7.3 方向和原子约束

方向约束可以表示为每个原子的投影矩阵 `P_a`，或更一般的稀疏线性约束矩阵。
当前 `build_direction_basis()` 已支持每个原子一个方向、多个方向组合以及 cell deformation
方向，并交由 `PhoNEB(cell="unfixed", mode_basis=...)` 完成正交化和投影。新增
`direction_basis_conflicts()` 会报告 mask 删除的分量、完全失活的 basis 列以及 mask 前后的秩损失；
它不替代大体系所需的稀疏 projector，也不改变先投影再进行 NEB 分解的当前顺序。

### 7.4 有符号模式坐标与二维势能面

选择一个固定参考结构 `X₀`，将已对齐的路径结构表示为该参考晶胞中的原子位移
`d=X−X₀`。在正定度量 `G` 下，基向量满足 `VᵀGV=I`，模式幅度及两个复合序参量定义为

\[
 a=V^TGd,\qquad (Q_1,Q_2)^T=W^Ta,\qquad W^TW=I_2.
\]

`W` 的每一列可以只取一个模式，也可以是**固定系数的有符号线性组合**；若两列重叠
且未正交化，接口会拒绝。简并模式组的范数是非负不变量，不可冒称可区分正负畴态的
有符号坐标。Phonopy Γ 入口使用 `G=diag(m_a)` 和 `sqrt(amu)·Å` 幅度；声子相位、
原子置换、周期平移和参考晶胞必须在投影前固定。原子模的二维重构残差为
`||d−VW(Q₁,Q₂)^T||_G`；它不能包含晶胞形变，因此体积与应变须单独报告。

`ModePlane` 和 `sample_frozen_mode_surface()` 提供低层、计算器无关的坐标与**冻结面**：
其余位移为零，逐格调用用户提供的能量函数，保留未拟合的 `E[j_Q2,i_Q1]`。
调用方必须显式声明能量单位、`E`/`H` 和晶胞/应力边界条件；这些标签不能自动验证
计算器设置，仍需用输入哈希与完整输出审计。`relax_orthogonal_at_q()` 则固定两个
`Q`，用真实能量梯度优化其余坐标，返回多初值中最低的**梯度收敛候选**；
`sample_conditional_mode_surface()` 逐点独立重复该计算并保存每点的梯度范数、
计算调用数、所选初值及最终坐标，遇到未收敛的点直接失败。它们不保证正交 Hessian
正定、全局最小或分支连续。两种网格均不得与严格模式子空间 NEB、或完全
释放的 VCNEB 混称。二维投影曲线的每个点实际能量属于原始路径，不一定等于同坐标
上的冻结面或条件弛豫面能量，尤其在重构残差和胞形变明显时。

对条件驻点的微小曲率，除正交梯度和 Hessian 符号外，还应检查
能量—原始力/应力的导数一致性与计算器的数值分辨率。
`screen_curvature_energy_resolution()` 在两个有限差分步长上报告
实际能量双差分信号 `|E(+h)+E(−h)−2E(0)|=|K_E|h²`、
能量曲率与梯度曲率分歧对应的能量尺度，以及已实测的整体平移
能量跨度与两者之比。这是**失败筛查**：如果物理等价的平移
结构已产生同量级能量变化，微小曲率不应被认证；反过来，比值
较小也不证明数值收敛或条件局部极小值。平移方向与曲率探针
方向不同，不能把平移跨度直接当作通用误差上界或从曲率中扣除。

固定晶胞普通 NEB 的退化条件是**所有 image 均固定在同一晶胞**、使用同一计算器
设置并令 `cell_mask=0`；两个端点晶胞相同本身并不足够。现有七像解析回归中，
ASE improved-tangent NEB 与 PhoNEB 固定胞分支在同一测试协议下的势垒差为
`1.13×10⁻⁹ eV`，该数值仅是实现一致性检查，不是材料精度声明。

### 7.5 参考晶胞原子位移与六维应变图册

为了使固定 `Q₁/Q₂` 后的胞弛豫仍由普通 ASE `energy/forces/stress` 驱动，
`ReferenceCellCoordinates` 固定参考晶胞行向量矩阵 `C₀` 和已核验的原子次序/原点，
令 `u_a` 为**参考胞笛卡尔位移**，`η` 为对称应变矩阵（独立分量的顺序是 ASE
Voigt `xx,yy,zz,yz,xz,xy`）：

\[
 A=I+\eta,\quad C=C_0A,\quad
 r_a=(s_{0a}+u_a C_0^{-1})C .
\]

要求 `A` 正定；该六维图册不含晶胞刚体旋转。路径反算使用参考原子的最近周期
像，半胞位移歧义会被拒绝；相同元素的原子置换与整体原点平移仍须由输入的原子映射
确定，不能由晶胞图册猜测。与 Γ 模档案相同的刚体平移移除是显式步骤，且保留
被移除的平移量。

若 ASE 原始力为 `f_a`，拉应力为 `σ`（`eV/Å³`），压力 `P>0` 表示外加压缩，
目标焓 `H=E+PV`，则相对于上述坐标的梯度为

\[
 \frac{\partial H}{\partial u_a}=-f_a A^T,\qquad
 G_\eta=V\,\mathrm{sym}\{A^{-T}(\sigma+PI)\}.
\]

`η_yz,η_xz,η_xy` 各同时改变矩阵的两个对称元素，因此独立 Voigt 梯度分别为
`2(G_η)_{yz}`、`2(G_η)_{xz}`、`2(G_η)_{xy}`。该链式法则已用含非正交参考胞、
剪切、原子力和非零压力的解析 ASE calculator 对全部 `3N+6` 分量做中心差分回归；
它不改变现有 VCNEB 的广义坐标或物理度量。`ModePlane.from_gamma_modes_with_strain()`
可在 Γ 模基后追加六个应变自由度，但必须显式给出六个正定应变度量权重（单位
`amu·Å²`）；这些权重是分析/优化条件数的选择，不是新的声子质量或谐振频率。

`CalculatorModeEvaluator` 将这套坐标图册与任意提供 ASE `energy/forces/stress`
的计算器工厂相连：每个不同的试探坐标拥有独立目录，运行前检查胞正定和最短
原子间距，保留几何、原始力/应力、物理梯度、压力、参考结构及计算器身份指纹。
重复坐标只复用已完成结果；显式恢复只接受完全一致的参考/压力/阈值/计算器
设置，失败或中断的目录保持不动并在新目录重试。该层不调度作业，也不替计算器
选择赝势、k 网格或电子收敛参数；`calculator_id` 必须由生产驱动映射到实际输入
哈希并做独立审计。未满足此条件的解析测试不能被称为材料级势能面。

## 8. 收敛判据

当前 `fmax` 是所有内部 image 的优化器广义力分量范数最大值：

\[
 f_\mathrm{max}=\max_{i,a}\left|g_{x,i,a}\right|.
\]

生产级结果还必须同时报告：

- 最大真实原子力和最大 cell force/stress；
- 最高 image 的能量/焓、正向和反向能垒；
- image 间扩展距离和 reaction coordinate；
- 弹簧力与真实法向力的分解；
- `cell_scale`、image 数、弹簧常数、优化器和电子结构收敛设置。

`PhoNEB.path_diagnostics()` 将上述量按 image 写成结构化表格，另外给出体积、晶格
长度和角度、最大原子力、最大应力、cell 广义力，以及内部 image 的真实切向/法向力、
弹簧力和最终 NEB 残余力。法向力、弹簧力和残余力同时给出全扩展向量的欧氏范数与
按 `fmax` 定义的最大三分量向量范数，避免把两个不同的收敛口径混在一起。它用于区分
“路径残余力变小”和“原始 DFT 应力/原子力已经收敛”这两个不同判据。

`fmax` 的数值阈值是应用层的验收口径，不是算法常数。当前公共 API 默认
`0.10 eV/A`，作为普通 NEB 的默认验收阈值；更严格的 `0.05/0.03 eV/A`
只能作为显式指定的研究协议，而不是默认物理精度。报告必须同时写明原始
summary 中的 `fmax_target_eV_per_A`、复审阈值和最终广义力，避免把不同阈值的
结果混作同一精度等级。结果检查脚本
的 `--fmax-target` 只用于对已完成 summary 进行显式复审；它不修改原始轨迹、
calculator 设置或运行时停止条件。

在调用计算器之前，`path_geometry_diagnostics()` 可以对每个 image 做与计算器无关的
几何审计，包含正体积、周期 MIC 最短原子间距和相对参考 cell 的 deformation 范数。
`interpolate()` 的 `minimum_distance` 和 `maximum_deformation` 参数可以把这些
量提升为初始化阶段的硬阈值；`fold_cosine_threshold=0.0` 可额外拒绝折返路径。
默认不启用这些阈值，以保持旧接口兼容。

折返 cosine 使用与 VCNEB 相同的扩展坐标：原子 Cartesian 坐标与
`cell_scale*(F-I)` 拼接后计算相邻线段夹角。它是几何有效性检查，不是额外的物理
约束；复杂重构路径可以先报告而不拒绝，再结合化学映射和路径可视化判断。

## 9. 必须完成的理论验证

以下验证完成前，本文件中的方程只能作为实现草稿：

1. 原子 Cartesian force 到 fractional force 的中心有限差分。
2. 六个独立应变分量和非对角 cell 分量的 cell force 中心有限差分。
3. 非零压力下焓梯度和体积导数验证。
4. 固定 cell 时与 ASE NEB 的 force/tangent/spring 对照。
5. 不同 `cell_scale` 下扩展度量、路径长度和收敛行为的敏感性分析。
6. 严格模式投影与约化坐标实现的数值等价性。

`examples/run_finite_difference_report.py` 对三条正应变和三条对称剪切应变扫描多个
有限差分步长，并同时测试零压力与 `0.5 GPa` 外压。剪切变量的定义是同时扰动
`F_ij` 与 `F_ji`，因此比较对象是对应两个 cell force 分量之和。

## 10. 文献和实现定位

算法思想以变胞 NEB 文献中的扩展构型空间、cell 自由度和广义弹性带为理论背景；实现层参考 ASE 的 优化器与计算器接口、ASE UnitCellFilter 的应力到广义力处理，以及公开的 USPEX VCNEB 用户语义。

## 11. 实现协议（伪代码）

下面的顺序是 `relax()` 与 image executor 的公共行为约定；端点只在一次
初始化评估中进入 calculator，后续迭代只刷新内部 image：

```text
validate endpoint atom count/order, cell, mapping and path geometry
validate every calculator provides energy, forces, stress and isolated directory
evaluate endpoint 0 and endpoint M-1 once; retain their validated results
for optimizer step = 1 ... steps:
    evaluate interior images 1 ... M-2 (parallel workers or serial backend)
    form H=E+P*V, common extended coordinates, tangents and spring forces
    project active masks/mode subspace, then decompose NEB force
    if climb and (climb_after is None or completed_steps >= climb_after):
        replace the highest interior image force with the CI force
    optimizer updates only interior generalized coordinates
    atomically append trajectory and complete-chain snapshot
    stop when the requested generalized-force threshold is met
on calculator/optimizer error:
    classify the conservative failure category (SCF/timeout/MPI/nonfinite/cell/other)
    if the error is exactly ASE ``LineSearch failed!`` and retries remain:
        rebuild the optimizer at the last complete chain state with smaller step caps
        continue with the remaining global step budget
    otherwise:
        atomically write failure_report with category, error, completed steps and recovery paths
        propagate the original exception; preserve successful sibling cache entries
```

## 12. 公共参数与经验范围

下表给出核心 API 的单位、默认值和合法域；应用层可以选更严格的阈值，但不能
改变坐标和应力符号约定。

| 参数 | 默认值 | 合法域/单位 | 作用 |
|---|---:|---|---|
| `n_images` | — | integer ≥ 2（含两个端点） | 总帧数；实际 calculator worker 数为 `n_images-2` |
| `k` | 0.2 | ≥ 0, eV/Å²（或逐段数组） | 扩展坐标弹簧常数 |
| `cell_scale` | 参考 cell 体积的立方根 | > 0, Å | 原子位移与 cell 变形的联合度量尺度 |
| `pressure_gpa` | 0 | 任意有限值, GPa | 静水压力焓项 `P V` |
| `fmax` | 0.10 | > 0, eV/Å | 最大内部广义力收敛阈值；更严格的数值只能作为显式研究协议报告，不是默认物理精度 |
| `steps` | 300 | integer ≥ 0 | optimizer 步数上限 |
| `cell_interpolation` | `linear` | `linear`/`log_strain`/custom | 初始 cell 路径；log-strain 要求正定 deformation |
| `mapping` | `identity` | `identity`/`auto`/显式 permutation | 端点原子配对和周期分支 |
| `minimum_distance` | none | > 0, Å | 初始化路径的 MIC 最短距离硬门槛 |
| `maximum_deformation` | none | > 0 | 初始化路径的 deformation 范数硬门槛 |
| `fold_cosine_threshold` | none | [-1, 1] | 相邻扩展坐标线段折返硬门槛 |
| `image_workers` | 0 | integer ≥ 0 | 并发 interior worker 数；Slurm 每 worker 使用独立 MPI step |
| `image_retries` | 0 | integer ≥ 0 | 单 image calculator 失败的额外尝试次数 |
| `cache_namespace` | none | calculator 参数标识 | exact-state cache 的参数隔离键 |
| `line_search_retries` | 0 | integer ≥ 0 | 仅对显式 line-search 失败启用的有界重试次数 |
| `line_search_retry_factor` | 0.5 | `0 < factor < 1` | 每次重试缩小 `maxstep`/`stpmax` 的比例 |

`climb_after` 是已完成普通 NEB step 的整数计数；设置为 `0` 表示第一轮即启用
CI，默认 `None` 表示由 `climb` 直接决定。生产路径仍建议先普通 NEB，再 CI；
`failure_report` 只控制异常报告位置，不会吞掉 calculator/optimizer 异常。
报告中的 `failure_category` 是基于错误文本和显式 calculator 目录下日志尾部的保守分类；
实现最多读取每个指定日志的最后 64 KiB，不会扫描整个输出树，也不能替代完整的
ABACUS/VASP stdout。`scf_nonconvergence`、`timeout` 和 `mpi_failure` 仍应结合外部作业
日志与退出码后再决定 calculator 重试参数。对显式 ASE `BFGSLineSearch`，
`line_search_retries` 才会对精确的 `LineSearch failed!` 进行有界重建式重试；
每次重试从最后一个完整 image 状态开始并缩小步长上限，其他异常仍直接抛出。
