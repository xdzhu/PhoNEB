# 固定基底平面的端点与 VCNEB

这是机械边界的实现和验证，不是新的外延理论。普通 NEB 默认阈值仍为
0.10 eV/Å；此接口不设置或改变计算器的截断、赝势、轨道、k 点或 SCF 参数。

## 明确固定什么

ASE 晶格矢量是矩阵 H 的行，PhoNEB 使用 `H = H0 @ F.T`。
夹持 **H 的第 0、1 行**，而不是只将对应应力分量设为零。
设这两根矢量的单位法向为 n，允许的变形严格满足
`delta F = outer(v, n)`，因为两根面内矢量与 n 正交。

- `allow_tilt=True`：v 有三个独立分量，第三根矢量可改变长度和两个倾斜分量。
- `allow_tilt=False`：v 平行于 n，只释放法向长度，原有面外倾斜不变。
- 两种选择都是不同的机械边界，因此参数必须显式提供。

固定两个非共线矢量排除了整体晶胞旋转；开放的面外剪切并非任意刚体转动。
对斜胞/旋转基底，正确约束一般不能写成几个 Cartesian 元素的二值 mask。
接口返回全一 mask **加上**正交子空间；不得只用返回的 mask。
`cell="fixed", fixed_axes="ab"` 固定基底面，默认只释放 c 的法向分量。`fixed_axes="c"` 用于面内可变的二维材料。参见[晶胞与模式](CELL_AND_MODES.md)。

## 使用同一边界优化端点和路径

```python
from ase.optimize import BFGS
from phoneb import PhoNEB
from phoneb.epitaxial_boundary import ClampedPlaneFilter, clamped_plane_vcneb_boundary

# substrate_cell 的前两行来自事先规定的同一基底。
# initial/final 的前两行必须已经相同；它们不能是不同面内晶格的自由胞端点。
boundary = clamped_plane_vcneb_boundary(
    len(initial), substrate_cell, allow_tilt=True,
)
target = ClampedPlaneFilter(initial, boundary, cell_scale_A=cell_scale)
BFGS(target, logfile="initial.opt.log").run(fmax=0.03, steps=endpoint_step_cap)
# final 同样优化并审核相身份，不能直接复用自由胞能量。

boundary.validate_images(images)
neb = PhoNEB(images, cell="fixed", fixed_axes="ab", allow_tilt=True, cell_scale=cell_scale)
```

`boundary.validate_images(images)` 在构造 PhoNEB 之前拒绝
不兼容的原始链。全部 images 与端点共用基底；运行后的候选也检查相同约束。
图像准备、周期 lift、最短距离和相身份检查仍需独立完成；本接口不猜测原子映射。
同一基底下的端点若弛豫为另一个相，应记录原相消失，不通过额外模式冻结强造该相。

端点 filter 可用 ASE BFGS，优化所有原子及开放的晶格分量，拒绝未明确组合的额外
ASE 约束。负体积等非法步在修改原结构前拒绝。它不自动缩步或切换计算参数。
开放分量需接近零外加应力，**夹持反力应力允许非零**：不能以整个应力张量都小于
2 kbar 作夹持端点门禁。原始应力、开放子空间梯度、原子受力分别留档。
NEB 残差、真实切向梯度和原始应力也不能混为同一个收敛量。

`boundary.open_traction(stress, pressure=0)` 返回 eV/Å³ 的开放应力向量。
释放第三矢量的全部三个分量时，向量为 `(sigma+P I) @ n`；仅开放法向时，
取该向量沿 n 的投影。用向量范数给出与坐标旋转无关的门槛，而非任意选择
一个 Cartesian 元素。第三矢量移动 w 的应力功为
`substrate_area * dot(w, open_traction)`（w 在开放方向内）。
该关系已在一般斜胞中与完整应力功公式交叉验证。

`ClampedPlaneFilter(..., candidate_validator=guard)` 可组合逐步几何检查；
检查的是实际变形后的晶胞和原子位置，在修改原 Atoms 前拒绝危险步。
默认不自动缩步，不改变任何计算参数，也不以对称化“修复”路径。

## 生产入口与配置

端点必须先在规定基底下优化并完成相/变体审计。路径入口不替端点弛豫，也不把
自由胞端点投影成夹持端点。引用文件规定晶胞前两行；普通路径坐标尺度也必须
显式给出，并与端点和后续曲率坐标一致。以下示例采用 5 Å。

```bash
python -m phoneb.material_runner \
  --initial path/to/audited-initial/POSCAR \
  --final path/to/audited-final/POSCAR \
  --workdir path/to/fresh/clamped-path-preflight \
  --clamped-plane-reference path/to/T-substrate/POSCAR.seed \
  --clamped-allow-tilt true --cell-scale 5.0 \
  --cell-mode full --no-align-cells --cell-interpolation linear \
  --mapping identity --mic --require-continuous-periodic-lift \
  --n-images 9 --no-climb --fmax 0.10 --validate-only
```

9个总像包含7个内部像和两个固定端点。`--validate-only`不加载计算器符号、
不构造计算器、不运行DFT；仅写几何与边界来源收据。真正计算须另在合规资源
分配内提供原计算器/工厂及**原参数**，不由此命令提交自己。
`--resume-snapshot`和`--initial-chain`均先审核未经改动的所有像。
不兼容内部像、倾斜被禁止却出现倾斜、额外ASE约束均拒绝，不事后投影修复。
每个优化候选同时检查基底、所选几何门槛和已有晶胞步长限制；FIRE缩步仍只在
显式配置的次数内进行，不重试电子故障或改变物理输入。

常规计算直接使用 `"cell": "fixed", "fixed_axes": "ab"`。以下为兼容已有外部基底文件的高级设置，外部基底将进一步限制可变晶胞。

```json
{
  "cell": "unfixed",
  "cell_scale_A": 5.0,
  "clamped_plane_reference": "path/to/T-substrate/POSCAR.seed",
  "clamped_allow_tilt": true,
  "align_cells": false,
  "cell_interpolation": "linear"
}
```

这是完整配置中的边界片段，不是独立可执行配置；相对引用路径按配置文件所在
目录解析。`true`允许第三矢量的三个方向，`false`只开放法向长度，必须显式选择。
禁止自动晶胞对齐与log-strain插值，避免旋转/插值改动基底。夹持路径仍需要真实
stress，不能当作纯固定胞NEB。当前不支持与全局模式子空间artifact隐式组合；
此组合会明确报错，需另外定义与验证交集，不静默截去自由度。

`phoneb_preflight.json`和最终summary记录引用文件SHA256、固定行、法向、
倾斜策略、开放自由度及尺度；既有目录不能悄悄改成另一机械边界。
