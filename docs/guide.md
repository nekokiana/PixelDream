# 《像素绘梦》技术教程｜潜空间扩散模型的训练与 Scratch 3 实现

<p>《像素绘梦》在 Scratch 3 中离线生成 64 × 64 像素头像。训练端用带标签的图像学习 96 维表示，再训练速度网络。推理端从噪声出发，做 12 次 DDIM 更新，每次把预测向量解码为 17 个绘图属性。属性决定颜色、轮廓和镜头，像素图层决定每根线的位置。</p>

<p>本教程面向《像素绘梦》1.0 的标准 Scratch 3 工程。完成完整实验后，应得到一份训练检查点、两份配套 JSON、一个可导入的 SB3，以及同一种子的 13 帧图像。核心验证点是第 7 步的一次矩阵乘法和一次 DDIM 更新。</p>

## 01　复现路线与文件

<p>选择一条路线即可。各节的命令都从源码根目录执行。根目录下能直接看到 <code>template.sb3</code>、<code>configs</code>、<code>work</code> 和 <code>outputs</code>。路径中的斜杠也适用于 Windows 下的 Python。</p>

<table><thead><tr><th scope="col">已有材料</th><th scope="col">执行顺序</th><th scope="col">验证目标</th></tr></thead><tbody><tr><td>只有 Python，想先看成品</td><td>本节的快速编译，再看第 9、10 节</td><td>确认模型能写进标准工程</td></tr>
<tr><td>源码和数据，准备从头训练</td><td>第 2 至 10 节</td><td>生成训练记录、两份 JSON 和 SB3</td></tr>
<tr><td>已有本项目的 training.pt</td><td>第 2 节安装依赖，第 7 节重新导出</td><td>核对 run.json 与搭配表是否匹配</td></tr>
<tr><td>只想研究采样公式</td><td>第 4、5、8、10 节</td><td>复算任意时刻和维度，检查误差</td></tr>
</tbody></table>

<p><a href="https://github.com/nekokiana/PixelDream">GitHub 源码与模型</a>　<a href="https://github.com/nekokiana/PixelDream/archive/refs/heads/main.zip">下载项目 ZIP</a>。解压后进入含 template.sb3 的项目目录。</p>

### 先验证编译器

<p>以下三条命令只用 Python 标准库。已有的 <code>work/avatar7</code> 存放发布权重。<code>template.sb3</code> 提供积木、角色和美术。先生成独立的 <code>outputs/baseline.sb3</code>，避免改动模板。</p>

~~~shell
python compile_sb3.py --template template.sb3 --weights work/avatar7 --out outputs/baseline.sb3
python work/validate.py outputs/baseline.sb3
python inspect_sb3.py --sb3 outputs/baseline.sb3 --weights work/avatar7 --out outputs/baseline-report.json
~~~

<p>验证结果应为 31 个角色和 1 个舞台、919 项资源、3,973 个积木、112 段脚本、52 个自定义积木。最后一条命令还会核对 19 张列表中的 129,611 个数值。导入 Scratch 3 后点击绿旗，按 S 输入 000015，保持默认配色与镜头设置。</p>

<p class="note">已有同名输出时，给新文件另取名字。<code>compile_sb3.py</code>、<code>export_checkpoint.py</code> 和 <code>rebuild.py</code> 都会拒绝覆盖文件。模板回编沿用已有积木，第 9 节另有从源码创建全部积木的命令。</p>

### 目录与版本

<table><thead><tr><th scope="col">路径</th><th scope="col">作用</th></tr></thead><tbody><tr><td>work/training_v2_5/</td><td>生成训练数据、拟合编码器与速度网络、导出模型的原始代码及发布检查点</td></tr>
<tr><td>work/avatar7/</td><td>1.0 渲染器、Scratch 构建代码、发布权重和验证结果</td></tr>
<tr><td>work/blocks.py</td><td>把表达式与控制结构编码为 Scratch 的积木图</td></tr>
<tr><td>configs/pixel96.json</td><td>可直接执行的训练配置</td></tr>
<tr><td>runs/dream96/</td><td>本次实验的独立工作目录，开始训练后创建</td></tr>
<tr><td>outputs/</td><td>模板回编、源码构建、数值报告和采样图像的输出位置</td></tr>
</tbody></table>

<p><code>training_v2_5</code> 与 <code>avatar7</code> 是开发目录名。发布版沿用训练时的绘图分布，改进了嘴形连接、眉眼避让和镜头采样。复现原始训练集应运行前一个目录的生成器。若改用后一个目录重新绘制，标签即使相同，像素和数据摘要也可能不同。</p>

## 02　创建训练环境

<p>验证环境为 Python 3.12、PyTorch 2.11.0、NumPy 2.4.0、Pillow 11.3.0、fontTools 4.62.1。Windows 实测设备为 RTX 5070 Laptop GPU，PyTorch 构建为 cu128。模型训练与 Scratch 工程运行相互独立，生成的 SB3 无需安装这些 Python 库。</p>

### 建立隔离环境

<p>先用 <code>python --version</code> 核对解释器。Windows PowerShell 在源码根目录执行以下命令。如果系统未安装 py 启动器，且 python 已指向 3.12，可直接用 python 替换第一行的 py -3.12。</p>

~~~shell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

<p>Linux 或 macOS 可使用以下命令激活环境。项目的训练入口支持 cpu 与 cuda，未实现 MPS 训练。</p>

~~~shell
python3.12 -m venv .venv
source .venv/bin/activate
~~~

### 安装依赖

<p>依据设备从下面两种 PyTorch 构建中选择一种。命令适用于 Windows 或 Linux 的兼容平台。其他平台参见 <a href="https://pytorch.org/get-started/previous-versions/">PyTorch 对应版本安装表</a>。macOS 可直接安装 requirements.txt 中的默认构建。</p>

<p>仅 CPU 环境</p>

~~~shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
~~~

<p>支持 CUDA 12.8 构建且支持 BF16 的 NVIDIA 显卡</p>

~~~shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
~~~

<p>继续安装其余依赖，检查冲突和参数入口。</p>

~~~shell
python -m pip install -r requirements.txt
python -m pip check
python work/training_v2_5/train.py --help
~~~

### 试跑训练流程

~~~shell
python work/training_v2_5/train.py --device cpu --smoke
~~~

<p>该命令使用 4,096 条临时合成数据，执行 3 轮编码器训练和 150 次速度网络更新。它不需要正式数据，也不写出权重。正式训练按第 6 节运行。若只需对发布权重做数学验证，安装 NumPy 后可直接运行 <code>python verify_math.py</code>。</p>

## 03　获取数据集与检查标签

<p>训练集由项目自己的像素图层、色板、镜头和组合规则生成，采用 <a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0 1.0</a>。许可范围为合成头像和配对的属性标签。源代码、模型、封面和字体应分别核对各自的许可。无需下载人脸照片或第三方动漫图库。</p>

### 路线 A　使用已生成的数据包

<p><a href="https://github.com/nekokiana/PixelDream/releases/download/v1.0.0/PixelDreams-CC0-196608.zip">数据集 ZIP · 273 MiB</a></p>

<p>将 <code>PixelDreams-CC0-196608.zip</code> 放在源码根目录，与 <code>template.sb3</code> 同级。压缩包已经包含子目录，解压目标选项目根目录。仅在目标不存在时执行。实际文件为 <code>work/training_v2_5/trainset.npz</code>，无需再解压 NPZ。</p>

~~~shell
python -m zipfile -e PixelDreams-CC0-196608.zip .
~~~

### 路线 B　从图层重新生成

<p>未下载数据包时执行。<code>atlas.py</code> 以 20261223 初始化 NumPy 随机数生成器，先调用 sample 生成全部标签，再按每批 256 张调用 render。总计 768 批。重复生成会替换同目录已有的 trainset.npz。</p>

~~~shell
python work/training_v2_5/atlas.py data
~~~

### 两条路线共用的验收步骤

~~~shell
python check_data.py --first outputs/x0.png --preview outputs/preview.png
~~~

<p>工具按顺序校验文件摘要、数组键、维度、类型、标签范围和每个选项的覆盖情况。只读检查不需要一次把整个 RGB 张量加载到内存。发布数据的预期摘要如下。</p>

~~~text
ZIP    3744ee2a73599b76e8fef491d4144e9b8a4b6b8a57e0d455c066046845cf31de
NPZ    1b7179c4551ccba7c4f2189b18951813688fa72c33e554e1cfb257db67d4896d
~~~

<table><thead><tr><th scope="col">键</th><th scope="col">形状</th><th scope="col">类型与含义</th></tr></thead><tbody><tr><td>x</td><td>(196608, 64, 64, 3)</td><td>uint8，通道按 RGB 排列，取值 0 至 255</td></tr>
<tr><td>y</td><td>(196608, 17)</td><td>int64，属性编号从 0 开始</td></tr>
<tr><td>sizes</td><td>(17,)</td><td>int64，每组可选类别数，合计 279</td></tr>
</tbody></table>

<p>第一张图的标签应为下列 17 个整数。先对照表格将它们读成属性，再比较 <code>outputs/x0.png</code>。例如第 10 项为 6，表示第 7 种嘴形。第 17 项为 14，表示镜头编号 14。</p>

~~~text
y[0] = [15, 0, 0, 1, 5, 6, 15, 10, 5, 6, 4, 1, 5, 8, 18, 0, 14]
~~~

![图 1　数据文件按原始顺序取出的前 24 张训练样本。尚未经过随机打乱和训练集划分。](figures/preview.png)

图 1　数据文件按原始顺序取出的前 24 张训练样本。尚未经过随机打乱和训练集划分。

### 标签、分数范围与损失权重

<table><thead><tr><th scope="col">Python 列</th><th scope="col">属性</th><th scope="col">类别数</th><th scope="col">Scratch 评分项</th><th scope="col">原始权重</th></tr></thead><tbody><tr><td>0</td><td>发色 / hair_color</td><td>20</td><td>1–20</td><td>1.00</td></tr>
<tr><td>1</td><td>瞳色 / eye_color</td><td>10</td><td>21–30</td><td>1.20</td></tr>
<tr><td>2</td><td>背景色 / background</td><td>16</td><td>31–46</td><td>0.90</td></tr>
<tr><td>3</td><td>肤色 / skin</td><td>5</td><td>47–51</td><td>1.00</td></tr>
<tr><td>4</td><td>服装色 / outfit_color</td><td>10</td><td>52–61</td><td>1.00</td></tr>
<tr><td>5</td><td>背景纹理 / pattern</td><td>16</td><td>62–77</td><td>0.90</td></tr>
<tr><td>6</td><td>后发 / back_hair</td><td>18</td><td>78–95</td><td>1.20</td></tr>
<tr><td>7</td><td>服装 / outfit</td><td>11</td><td>96–106</td><td>1.00</td></tr>
<tr><td>8</td><td>下颌 / jaw</td><td>9</td><td>107–115</td><td>1.20</td></tr>
<tr><td>9</td><td>嘴形 / mouth</td><td>16</td><td>116–131</td><td>1.60</td></tr>
<tr><td>10</td><td>眼形 / eyes</td><td>32</td><td>132–163</td><td>1.65</td></tr>
<tr><td>11</td><td>眉形 / brows</td><td>8</td><td>164–171</td><td>1.65</td></tr>
<tr><td>12</td><td>鬓发 / side_locks</td><td>12</td><td>172–183</td><td>1.35</td></tr>
<tr><td>13</td><td>刘海 / fringe</td><td>28</td><td>184–211</td><td>1.35</td></tr>
<tr><td>14</td><td>头饰 / headwear</td><td>20</td><td>212–231</td><td>1.20</td></tr>
<tr><td>15</td><td>前景物件 / accessory</td><td>22</td><td>232–253</td><td>1.15</td></tr>
<tr><td>16</td><td>镜头 / pose</td><td>26</td><td>254–279</td><td>1.25</td></tr>
</tbody></table>

<p>表中 Python 列从 0 开始，「评分」列表从 1 开始。训练脚本将原始组权重除以 17 个权重的算术平均。输出分数按组连续存储。以嘴形为例，前 9 组共有 115 个选项，嘴形编号 6 对应「评分」的第 122 项。</p>

<p>随机抽样时先独立初始化各列，随后按指定条件调整部分取值，使属性之间保留统计依赖。涉及 17 组的约束见 <code>work/training_v2_5/atlas.py</code> 的 sample。直接替换成一批同尺寸 PNG 会丢失监督标签，不能沿用本训练目标。</p>

<p class="note">磁盘占用　NPZ 为 2,442,658,780 字节。第 6 节的隔离训练会为实验再复制一份，另计 ZIP、依赖库与模型文件。两份数据约占 4.55 GiB。训练时仅 x 就占 2.25 GiB 主存，降低批量主要减少中间张量占用。</p>

## 04　数学推导 Ⅰ　学习 96 维表示

<p>约定单样本使用列向量，批量代码将样本按行排列。因此纸面上的 Wh 对应实现里的 HWᵀ。用 n 表示样本数，d = 96 表示潜空间维数。下标 k 在本节表示属性组，在采样节表示 Scratch 的步数。</p>

### 4.1　从像素到 17 组概率

<p>输入像素除以 127.5 再减 1，排列为通道优先。卷积主干由两次步长为 2 的下采样将空间尺寸从 64 降到 16。细节分支保留 4 × 16 × 16 个值，整体分支保留 8 × 8 × 8 个值。各自展平后投影到 96 维，分别记为 d₁ 和 g。训练时用批归一化合并特征。</p>

<blockquote><p><strong>h = BatchNorm(g + 0.5d₁)　　ℓ = Wh + b</strong></p></blockquote>

<p>W 有 279 行。按 sizes 切开 ℓ，得到 17 组分数。设第 k 组有 Kₖ 类，正确类别为 yₖ。一次全局 softmax 会令眼形与嘴形相互竞争，因此分母只对同一组的选项求和。</p>

<blockquote><p><strong>pₖⱼ = exp(ℓₖⱼ) / Σᵣ exp(ℓₖᵣ)</strong></p> <p><strong>Lₖ = −log pₖ,yₖ = log Σᵣ exp(ℓₖᵣ) − ℓₖ,yₖ</strong></p> <p><strong>L = (1/17) Σₖ wₖ Lₖ</strong></p></blockquote>

### 4.2　交叉熵梯度

<p>对第 j 个分数求偏导。对数项的导数为 exp(ℓₖⱼ) 除以该组指数和，恰好等于 pₖⱼ。第二项只在 j 是正确类别时贡献 −1。下式中的方括号表示指示函数。</p>

<blockquote><p><strong>∂L/∂ℓₖⱼ = (wₖ/17) · (pₖⱼ − [j = yₖ])</strong></p> <p><strong>∂L/∂W = (∂L/∂ℓ) hᵀ　　∂L/∂h = Wᵀ(∂L/∂ℓ)</strong></p></blockquote>

<p>若 16 类嘴形的初始概率相同，正确类别的梯度在乘组权重前是 −15/16，其余每项是 1/16。梯度下降提高正确项的分数。合并批次时还要除以批量大小。训练器把各组补齐至 32 类，空位赋极小的分数，再统一计算交叉熵。</p>

### 4.3　部分白化与尺度恢复

<p>冻结验证损失最低的编码器。仅用训练子集计算均值 μ 与标准差，D 为逐维标准差组成的对角矩阵，每项下限为 0.001。令 rᵢ 表示样本 i 的标准化特征。</p>

<blockquote><p><strong>rᵢ = D⁻¹(hᵢ − μ)　　C = Σᵢ rᵢrᵢᵀ / (n − 1)</strong></p></blockquote>

<p>逐维标准化后，C 的非对角元仍可能很大。对称协方差矩阵可写成 C = U diag(λᵢ) Uᵀ。配置中的 whitening 记作 γ。将 C 与单位阵线性混合，再对特征值开平方取倒数。</p>

<blockquote><p><strong>fᵢ = √max(10⁻⁴, 1 − γ + γλᵢ)</strong></p> <p><strong>T = U diag(1/fᵢ) Uᵀ</strong></p></blockquote>

<p>γ = 0 时保持标准化后的尺度。γ = 0.5、λᵢ = 4 时，该方向的长度先除以 √2.5。即使 λᵢ 接近零，放大倍数也只趋近 √2。为了让加噪公式中信号与单位高斯噪声具有可比的尺度，再统一除以 ρ。</p>

<blockquote><p><strong>Cov(T r) = TCTᵀ = U diag(λᵢ/fᵢ²) Uᵀ</strong></p> <p><strong>ρ² = tr(TCTᵀ) / d = (1/d) Σᵢ λᵢ/fᵢ²</strong></p> <p><strong>x = (T r) / ρ　　因此 tr(Cov(x)) / d = 1</strong></p></blockquote>

<p>这里约束的是平均方差。部分白化不会强制每个方向的方差都等于 1，更不能据此认定各维完全独立。</p>

### 4.4　将逆变换折叠进线性层

<p>从 x 恢复 h 时，先逆转白化，再恢复逐维标准差与均值。令 M = ρDT⁻¹。</p>

<blockquote><p><strong>r = ρT⁻¹x　　h = Dr + μ = Mx + μ</strong></p> <p><strong>ℓ = W(Mx + μ) + b = (WM)x + (Wμ + b)</strong></p></blockquote>

<p>因此初始读出权重为 WM，偏置为 Wμ + b。训练脚本里的 inverse 已包含 ρ。W 的每一列先乘对应标准差，再右乘 inverse。后续还会校准类别频率，所以最终的 decoder_W 和 decoder_b 已吸收这些修正。导出时再次乘 inverse 会引入重复变换。</p>

<p>源码位置　<code>work/training_v2_5/train.py</code> 中的 FeatureEncoder、Trainer.losses、Trainer.fit_encoder 和 Trainer.prepare_latent。</p>

## 05　数学推导 Ⅱ　速度预测与确定性 DDIM

### 5.1　从前向扩散到闭式采样

<p>先用文献 [1] 的前向编号 j，从干净样本 x₀ 开始逐步加噪。令 βⱼ 为该步噪声方差，αⱼ = 1 − βⱼ，εⱼ 为相互独立的标准高斯向量。</p>

<blockquote><p><strong>xⱼ = √αⱼ xⱼ₋₁ + √(1 − αⱼ) εⱼ</strong></p></blockquote>

<p>只展开两步，干净样本的系数为 √(α₂α₁)，另两项分别乘 ε₁ 与 ε₂。相互独立的噪声相加，方差等于系数平方和。</p>

<blockquote><p><strong>x₂ = √(α₂α₁)x₀ + √[α₂(1 − α₁)] ε₁ + √(1 − α₂) ε₂</strong></p> <p><strong>Var(噪声) = α₂(1 − α₁) + 1 − α₂ = 1 − α₂α₁</strong></p></blockquote>

<p>对任意 j 归纳可得，令 ᾱⱼ = ∏ᵢ₌₁…ⱼ αᵢ，则给定 x₀ 时，xⱼ 与下式具有相同的条件分布。一次抽样即可构造指定噪声强度的训练输入。</p>

<blockquote><p><strong>xⱼ = √ᾱⱼ x₀ + √(1 − ᾱⱼ) ε　　ε ∼ N(0,I)</strong></p></blockquote>

<p>工程直接选取角度来表示这两个幅度，无需逐个计算 β。下文改用生成方向，x 代表干净潜向量，z 代表当前带噪向量。Python 的 t 从 0 到 11，Scratch 的 k = t + 1。额外的第 13 个边界只用于终点。</p>

<blockquote><p><strong>Δ = π/24 = 7.5°　　θₜ = (12 − t)Δ</strong></p> <p><strong>a = cos θₜ　　s = sin θₜ　　z = ax + sε</strong></p></blockquote>

<p>这里的 a 对应 √ᾱ，s 对应 √(1 − ᾱ)。生成起点 t = 0 取 a = 0、s = 1。终点 t = 12 取 a = 1、s = 0。第 12 次网络求值发生在 7.5°，随后更新到 0°。</p>

### 5.2　为什么速度是监督目标

<p>固定 x 和 ε，以弧度为单位对角度求导。文献 [4] 附录 D 使用相同参数化。</p>

<blockquote><p><strong>v = ∂z/∂θ = −sin θ · x + cos θ · ε = aε − sx</strong></p></blockquote>

<p>网络输入只有 z 与时刻 t。先构造监督对，再计算每个维度的均方误差。Bₙ 为批量大小，f 表示速度网络。</p>

<blockquote><p><strong>Lᵥ = (1 / (Bₙd)) Σᵢ ‖ f(zᵢ,tᵢ) − vᵢ ‖²</strong></p> <p><strong>∂Lᵥ/∂fᵢ = 2(fᵢ − vᵢ) / (Bₙd)</strong></p></blockquote>

<p>固定 z 和 t，将预测值记作 q。配方后有 E[‖q − v‖² | z,t] = ‖q − E[v | z,t]‖² + E[‖v − E[v | z,t]‖² | z,t]。第二项与 q 无关，所以最优预测为条件均值。纯噪声时 z = ε，v = −x。独立性与中心化给出 E[v | z,t=0] = 0。这解释了为什么第一步的速度接近零，以及为什么要按时刻分别比较验证误差。</p>

### 5.3　反解干净向量和噪声

<p>把 z 和 v 写成二元线性系统。系数矩阵的两列分别为 (a,−s) 和 (s,a)，长度为 1 且内积为 0。其逆矩阵等于转置。也可直接用消元法。</p>

<blockquote><p><strong>az − sv = a(ax + sε) − s(aε − sx) = (a² + s²)x = x</strong></p> <p><strong>sz + av = s(ax + sε) + a(aε − sx) = (a² + s²)ε = ε</strong></p></blockquote>

<p>替换为网络预测速度 v̂，得到本步的干净估计 c 与噪声估计 ε̂。这里没有除以 a，纯噪声端点依然可计算。</p>

<blockquote><p><strong>c = az − sv̂　　ε̂ = sz + av̂</strong></p></blockquote>

### 5.4　由 DDIM 化简出四张表

<p>取文献 [2] 式（12）的确定性情形，η = 0。沿用同一对估计，令 a′ = cos(θ − Δ)、s′ = sin(θ − Δ)。将 c 与 ε̂ 代入，合并同类项。</p>

<blockquote><p><strong>z′ = a′c + s′ε̂</strong></p> <p><strong>z′ = a′(az − sv̂) + s′(sz + av̂)</strong></p> <p><strong>z′ = (a′a + s′s)z + (s′a − a′s)v̂</strong></p> <p><strong>z′ = cos Δ · z − sin Δ · v̂</strong></p></blockquote>

<p>最后一行使用 cos(u − v) 和 sin(u − v) 的差角公式。速度定义沿角度增大的方向，而采样角度递减，因此速度项带负号。</p>

<table><thead><tr><th scope="col">列表</th><th scope="col">实际值</th><th scope="col">写入位置</th></tr></thead><tbody><tr><td>P、Q</td><td>cos θ、−sin θ</td><td>预测 = Pz + Qv̂，送属性读出层</td></tr>
<tr><td>A、B</td><td>cos Δ、−sin Δ</td><td>潜变量 = Az + Bv̂，送下一步网络</td></tr>
</tbody></table>

<p>工程将 A、B 也存成长度为 12 的表，方便按步读取。固定步距下 A ≈ 0.99144486，B ≈ −0.13052619。最后一步 θ = Δ，故 P = A、Q = B、c = z′。这是一个不依赖随机种子和训练质量的调试条件。</p>

### 5.5　画板为什么需要另一条递推

<p>给定本步属性解码出的图像，颜色减 127.5 后记为 U。Y 为当前尚未量化的通道值。先从 Y = aU + sεᵧ 解出残余噪声，再代入下一时刻。U 每一步都会重新计算。</p>

<blockquote><p><strong>εᵧ = (Y − aU) / s</strong></p> <p><strong>Y′ = a′U + s′εᵧ = (s′/s)Y + (a′ − as′/s)U</strong></p></blockquote>

<p>保留表存 s′/s，信号表存 a′ − as′/s。每次求值时 s 大于 0，终点不再执行除法。最后一步 s′ = 0，Y′ = U。中间预览把每通道量化到 8 档，浮点状态独立保留。RGB 递推负责显示，速度网络读入的是 z′。</p>

### 5.6　数值检验

~~~shell
python verify_math.py --weights work/avatar7
~~~

<p>该脚本用中心差分核对交叉熵梯度，再用可重复生成的小矩阵检验平均方差与线性折叠，最后用真实权重复算第 7 步。双精度参考测试中，梯度最大绝对误差为 4.47 × 10⁻¹¹，线性折叠为 3.02 × 10⁻¹⁴，DDIM 递推为 8.88 × 10⁻¹⁶。这些数值用于检查等式和实现，不能替代生成质量评估。</p>

## 06　配置并启动训练

### 6.1　先固定实验配置

<p>配置文件为 <code>configs/pixel96.json</code>。用 UTF-8 文本编辑器打开。开始第二个实验时，复制该文件并修改 name，例如 dream96_b。下表列出每个字段及其实际影响。</p>

<table><thead><tr><th scope="col">字段</th><th scope="col">发布配置</th><th scope="col">调整方法</th></tr></thead><tbody><tr><td>name</td><td>dream96</td><td>输出到 runs/dream96。相同名称拒绝覆盖</td></tr>
<tr><td>dataset</td><td>work/training_v2_5/trainset.npz</td><td>相对源码根目录解析，也可以填绝对路径</td></tr>
<tr><td>device</td><td>auto</td><td>可改为 cpu 或 cuda。auto 会检查 CUDA 和 BF16 支持</td></tr>
<tr><td>epochs</td><td>24</td><td>编码器迭代轮次。按验证损失选择最佳轮次</td></tr>
<tr><td>batch</td><td>256</td><td>图像批量。显存不足先试 128 或 64，末批不足时丢弃</td></tr>
<tr><td>denoiser_steps</td><td>20000</td><td>速度网络的优化器更新次数，生成时仍为 12 步</td></tr>
<tr><td>noise_batch</td><td>1536</td><td>每次更新抽取的潜向量数。显存不足可试 768</td></tr>
<tr><td>whitening</td><td>0.5</td><td>第 4.3 节的 γ，允许区间 [0,1)</td></tr>
</tbody></table>

<p><code>train_run.py</code> 是本教程提供的实验入口。它将配置展开成原始训练器的命令行参数，复制训练器、校正脚本和数据到独立目录，然后运行。原始 <code>work/training_v2_5/train.py</code> 读取所在目录的数据，并向相同目录写文件。直接运行原始训练器会改写该目录的发布检查点，建议使用隔离入口。</p>

~~~shell
python train_run.py --config configs/pixel96.json --check
python train_run.py --config configs/pixel96.json
~~~

<p>第一行只检查配置、文件、可用设备和磁盘空间，打印实际参数。第二行开始训练。以下是 GPU 实验在 <code>runs/dream96</code> 中执行的等价命令，已完成上面两步时无需重复执行。</p>

~~~text
python -u train.py --device cuda --epochs 24 --batch 256 --denoiser-steps 20000 --noise-batch 1536 --whitening 0.5
~~~

### 6.2　脚本中固定的参数

<p>数据种子和网络种子分别控制训练图像与优化过程，二者都不同于界面中的头像种子。训练脚本将 PyTorch 种子设为 20261218，先生成随机排列，取前 8,192 条作验证，余下 188,416 条训练。默认每轮 736 批，编码器训练共 17,664 次参数更新。GPU 路径对卷积编码器启用 BF16 自动混合精度。</p>

<table><thead><tr><th scope="col">阶段</th><th scope="col">优化器与调度</th><th scope="col">更新对象</th></tr></thead><tbody><tr><td>编码器</td><td>AdamW，权重衰减 0.01，OneCycleLR 峰值 0.0035，预热比例 0.13</td><td>卷积主干、两路投影和 279 类线性读出</td></tr>
<tr><td>部分白化</td><td>训练集统计量，96 × 96 协方差特征分解</td><td>中心、尺度、白化与逆变换</td></tr>
<tr><td>速度网络</td><td>AdamW，权重衰减 0.003，OneCycleLR 峰值 0.003，预热比例 0.08</td><td>3 张共享权重矩阵和 3 张时间偏置表</td></tr>
<tr><td>读出校准</td><td>先调整类别频率，再拟合属性间的联合分布</td><td>WC 和 BC，见第 7 节</td></tr>
</tbody></table>

<p>这些学习率与调度参数定义在 <code>work/training_v2_5/train.py</code> 的 fit_encoder 和 train_velocity 中。修改前先保存实验副本。若调整潜空间维数、隐藏层宽度、时间步数或 17 组类别顺序，还要同步修改编码器、导出器、渲染器和积木生成器，不能只改训练参数。</p>

### 6.3　读懂训练日志

<p><code>runs/dream96/train.log</code> 记录实际输出。下列数值来自默认配置的一次完整复现，省略了机器相关路径与耗时。</p>

~~~text
encoder  1  train=1.5108  weighted val=0.8781  code hit rate=0.7568
encoder 22  train=0.0462  weighted val=0.0987  code hit rate=0.9716
encoder 24  train=0.0433  weighted val=0.0989  code hit rate=0.9714
denoiser 20000  mse=0.92559
validation v-MSE 0.925  zero-predictor 0.9984
~~~

<p>第 24 轮训练损失更低，验证损失却高于第 22 轮，因此选用第 22 轮。code hit rate 是 17 组命中率的平均值。嘴、眼、眉分别为 99.57%、99.45%、81.64%，三项在同一张图上全部正确的比例为 80.93%。这些指标检验编码器识别标签的能力，无法说明每张生成头像的视觉质量。</p>

<p>速度模型比较的是同一时刻、同一组验证样本的均方误差。第 1 步网络与全零基线均约为 0.9964，第 9 步分别约为 0.8231 和 0.9995。12 步算术平均为 0.9250 和 0.9984。</p>

<p>实测环境中一次训练的脚本内部计时约 153 秒，另需数据生成、程序启动和搭配表拟合时间。该时间不适合作为 CPU 或其他显卡的性能承诺。训练正常结束后检查 <code>runs/dream96</code> 内的 training.pt、run.json、train_metrics.json、train.log 和 config.json。仅有日志时不能开始编译。</p>

## 07　从检查点导出 JSON

### 7.1　先区分三个文件

<table><thead><tr><th scope="col">文件</th><th scope="col">内容</th><th scope="col">能否直接写进 Scratch</th></tr></thead><tbody><tr><td>training.pt</td><td>编码器、潜变量统计量、速度网络、已校准的读出层和类别数</td><td>须提取张量。未保存 AdamW 状态、当前迭代器及完整随机数状态</td></tr>
<tr><td>run.json</td><td>可移植的扁平参数、属性宽度和 DDIM 时间表</td><td>还需要同一次导出的配套搭配表</td></tr>
<tr><td>pairing.json</td><td>六组条件偏置、分布统计和对应 run.json 的 SHA-256</td><td>与 run.json 放在同一个目录</td></tr>
</tbody></table>

<p>正常训练的 Trainer.export 同时写出 training.pt 与 run.json。仅持有检查点时，使用下列转换器。它按 CPU 映射读取张量，启用 weights_only，仅接受本项目固定结构。只加载来源可信的模型。</p>

~~~shell
python export_checkpoint.py --checkpoint runs/dream96/training.pt --out outputs/export/run.json
~~~

<p>如果跳过了训练，可使用随包提供的发布检查点。以下命令把已有配套表复制到新建目录，专用于恢复发布模型。第二行是 PowerShell 命令，其他系统也可以用文件管理器原样复制。</p>

~~~shell
python export_checkpoint.py --checkpoint work/training_v2_5/training.pt --out outputs/release/run.json
Copy-Item -LiteralPath work/avatar7/pairing.json -Destination outputs/release/pairing.json
~~~

<p>发布版 run.json 共 1,194,283 字节。网络宽度、偏置或参数精度变化时文件大小会改变。发布文件校验值如下。</p>

~~~text
training.pt  764faef2ae0311465934df008fe5c7519b29a83e7b5fef5724d95aa0db86fb66
run.json     b669ad90c7854f79e6d3e8902af274341a7c8432915eee292b4913f61e1db2f1
pairing.json e757d798b8a14b2b367620ad1500cf25851b970146b6273d6cd111aed7cd0b8e
~~~

### 7.2　张量如何变成一维列表

<p><code>export_checkpoint.py</code> 逐项检查浮点类型、张量形状和有限性。把张量转为双精度，按 C 顺序逐行展开，四舍五入到小数点后 6 位。权重不转置，PyTorch 的第一维就是输出行。随后以紧凑 UTF-8 JSON 写出。</p>

<table><thead><tr><th scope="col">检查点字段</th><th scope="col">形状</th><th scope="col">JSON 与 Scratch 列表</th><th scope="col">长度</th></tr></thead><tbody><tr><td>denoiser.weights.0</td><td>224 × 96</td><td>W1</td><td>21,504</td></tr>
<tr><td>denoiser.offsets.0</td><td>12 × 224</td><td>B1</td><td>2,688</td></tr>
<tr><td>denoiser.weights.1</td><td>224 × 224</td><td>W2</td><td>50,176</td></tr>
<tr><td>denoiser.offsets.1</td><td>12 × 224</td><td>B2</td><td>2,688</td></tr>
<tr><td>denoiser.weights.2</td><td>96 × 224</td><td>W3</td><td>21,504</td></tr>
<tr><td>denoiser.offsets.2</td><td>12 × 96</td><td>B3</td><td>1,152</td></tr>
<tr><td>decoder_W</td><td>279 × 96</td><td>WC</td><td>26,784</td></tr>
<tr><td>decoder_b</td><td>279</td><td>BC</td><td>279</td></tr>
</tbody></table>

<p>8 张参数表共 126,775 项。以发布版为例，W1 的前三项为 0.277314、−0.086949、−0.183930。B1 的前三项为 −1.281759、−0.759641、−0.548926。若 W1 的长度正确而首行错误，先检查是否误用了转置或按列展开。</p>

<p>D、H、sizes 分别记录 96、224 和 17 个类别宽度。alpha 与 sigma 各有 13 项，覆盖两个端点。A、B、P、Q 各有 12 项。原始检查点没有时间表，独立转换器按本版固定角度恢复这些常数，并令末项 P = A、Q = B。修改噪声调度器后需同步更新导出器。</p>

### 7.3　拟合类别与搭配关系

<p>训练器先取 24,576 个潜空间样本拟合读出偏置，使每组预测频率靠近训练频率。之后依据类别对的共现误差修正读出矩阵，在独立的 12,288 个样本上比较强度 0、0.5、0.85、1.10、1.40。发布模型选择 0.85。这部分已包含在 decoder_W 和 decoder_b 中。</p>

<p>下一步单独拟合 6 张条件表。默认训练目录已经保留 trainset.npz、run.json、train_metrics.json 和 pairing.py。运行以下命令。</p>

~~~shell
python runs/dream96/pairing.py
~~~

<p>脚本使用同一划分种子恢复训练标签，再采样 49,152 组结果。前 32,768 组估算修正量，中间 8,192 组选择每张表的最佳迭代，最后 8,192 组仅作评估。设某个眼形为 i，嘴形为 j，条件目标频率为 p(j｜i)，当前眼形的样本数为 nᵢ，当前组合计数为 Hᵢⱼ。</p>

<blockquote><p><strong>Tᵢⱼ = nᵢ p(j｜i)　　δᵢⱼ = (Tᵢⱼ − Hᵢⱼ)/(Tᵢⱼ + Hᵢⱼ + 7)</strong></p></blockquote>

<p>若目标计数高于观察计数，修正量为正，下一轮提高该组合分数。常数 7 抑制低频组合的剧烈变化。每轮将修正量乘上递减步长，减去每行均值并限制幅度。最多迭代 14 轮。用总变差距离 TV(P,Q) = ½ Σᵢⱼ ｜Pᵢⱼ − Qᵢⱼ｜ 比较两张归一化联合频率表，数值越小越接近。</p>

<table><thead><tr><th scope="col">条件关系</th><th scope="col">矩阵形状</th><th scope="col">校正前 TV</th><th scope="col">校正后 TV</th></tr></thead><tbody><tr><td>眼形 → 嘴形</td><td>32 × 16</td><td>0.1441</td><td>0.0948</td></tr>
<tr><td>眼形 → 眉形</td><td>32 × 8</td><td>0.0985</td><td>0.0725</td></tr>
<tr><td>刘海 → 后发</td><td>28 × 18</td><td>0.1237</td><td>0.0972</td></tr>
<tr><td>刘海 → 鬓发</td><td>28 × 12</td><td>0.0978</td><td>0.0850</td></tr>
<tr><td>刘海 → 头饰</td><td>28 × 20</td><td>0.1308</td><td>0.0997</td></tr>
<tr><td>前景物件 → 镜头</td><td>22 × 26</td><td>0.1260</td><td>0.0977</td></tr>
</tbody></table>

<p>生成的 pairing.json 位于 <code>runs/dream96</code>。它的 model 字段必须等于同目录 run.json 原始字节的 SHA-256。格式化 JSON 或更换行尾也会影响校验。使用自动导出结果时，下面的命令统一指向 runs/dream96。若改用手动导出的 outputs/export，先确认两份 run.json 的文件摘要相同，再将本次 pairing.json 复制过去。</p>

<p class="note">仅凭一份新训练的 training.pt 无法恢复搭配统计。重新拟合还需要与检查点匹配的训练数据和 train_metrics.json。已发布检查点可直接使用同包的 work/avatar7/pairing.json。</p>

## 08　在 Python 中验证采样

### 8.1　先检查 JSON，再检查积木

~~~shell
python inspect_step.py --weights runs/dream96 --seed 15 --dim 1
python predict.py --weights runs/dream96 --seed 15 --out outputs/seed15
~~~

<p>第一条命令打印 12 行数值，dim 范围为 1 至 96。默认把网络权重和采样系数转换成 SB3 的 8 位有效数字。加上 <code>--full-precision</code> 可查看 run.json 的原始精度。第二条命令还会读取搭配表，使用发布版图层输出 00.png 至 12.png 和 trace.json。输出目录必须是新目录。</p>

<p>要与本文的数字逐项对照，请把 <code>--weights runs/dream96</code> 换成 <code>--weights work/avatar7</code>，并为输出另指定目录。固定头像种子只固定输入噪声。改变模型、配色或绘图规则后，最终像素可能不同。</p>

### 8.2　从同一串噪声得到画板和潜向量

<p>初始状态为头像种子加 1。按下式连续更新，用连续两个状态生成两个近似均匀数。Box–Muller 变换每次产生一对高斯样本。Python 用弧度，Scratch 三角函数的输入为度。</p>

<blockquote><p><strong>r′ = (48271r) mod 2147483647　　u = r′ / 2147483647</strong></p> <p><strong>R = √(−2 ln u₁)　　g₁ = R cos(2πu₂)　　g₂ = R sin(2πu₂)</strong></p></blockquote>

<p>拼成长度为 12,288 的序列，按红、绿、蓝三个平面分配给画板，每个数乘 76。再以连续的 128 个样本为一组计算潜向量，恰好 96 组。为贴近 Scratch，脚本先将正弦和余弦值舍入到小数点后 10 位。</p>

<blockquote><p><strong>zᵢ = (g₁ + … + g₁₂₈) / √128　　Var(zᵢ) = 128 / 128 = 1</strong></p></blockquote>

<p>在独立标准高斯假设下，直接除以 128 会把标准差压到约 0.0884。分母选 √128 是为了与训练时单位方差的输入一致。这个分组操作仅用于初始化，不承担图像编码。</p>

### 8.3　手算种子 000015 的第 7 步

<p>下表以第 1 维为例。第 7 步从 45° 走到 37.5°，此时 a = s = 1/√2。按第 5 节推导，先读出 z 和 v̂，再分别计算 c 与 z′。</p>

<blockquote><p><strong>z = −0.66246881　　v̂ = −0.14715997</strong></p> <p><strong>c = (z − v̂)/√2 ≈ −0.36437838</strong></p> <p><strong>ε̂ = (z + v̂)/√2 ≈ −0.57249400</strong></p> <p><strong>z′ ≈ 0.99144486 × (−0.66246881) − 0.13052619 × (−0.14715997)</strong></p> <p><strong>z′ ≈ −0.63759307</strong></p></blockquote>

<p>第 8 步必须接收 −0.63759307。如果误把 c 回填，下一次网络输入将变成 −0.36437838。工程界面保留 4 位小数，计算列表保留实际浮点值。</p>

<table><thead><tr><th scope="col">步数</th><th scope="col">起始角</th><th scope="col">z</th><th scope="col">v̂</th><th scope="col">c</th><th scope="col">z′</th></tr></thead><tbody><tr><td>1</td><td>90.0°</td><td>-0.74511</td><td>-0.00135</td><td>0.00135</td><td>-0.73856</td></tr>
<tr><td>2</td><td>82.5°</td><td>-0.73856</td><td>0.00053</td><td>-0.09693</td><td>-0.73231</td></tr>
<tr><td>3</td><td>75.0°</td><td>-0.73231</td><td>-0.02190</td><td>-0.16838</td><td>-0.72319</td></tr>
<tr><td>4</td><td>67.5°</td><td>-0.72319</td><td>-0.04106</td><td>-0.23882</td><td>-0.71164</td></tr>
<tr><td>5</td><td>60.0°</td><td>-0.71164</td><td>-0.09509</td><td>-0.27347</td><td>-0.69314</td></tr>
<tr><td>6</td><td>52.5°</td><td>-0.69314</td><td>-0.18956</td><td>-0.27157</td><td>-0.66247</td></tr>
<tr><td>7</td><td>45.0°</td><td>-0.66247</td><td>-0.14716</td><td>-0.36438</td><td>-0.63759</td></tr>
<tr><td>8</td><td>37.5°</td><td>-0.63759</td><td>-0.13499</td><td>-0.42366</td><td>-0.61452</td></tr>
<tr><td>9</td><td>30.0°</td><td>-0.61452</td><td>-0.10720</td><td>-0.47859</td><td>-0.59527</td></tr>
<tr><td>10</td><td>22.5°</td><td>-0.59527</td><td>-0.09919</td><td>-0.51200</td><td>-0.57723</td></tr>
<tr><td>11</td><td>15.0°</td><td>-0.57723</td><td>-0.03644</td><td>-0.54813</td><td>-0.56754</td></tr>
<tr><td>12</td><td>7.5°</td><td>-0.56754</td><td>0.04355</td><td>-0.56836</td><td>-0.56836</td></tr>
</tbody></table>

<p><img alt="种子 000015 采样轨迹" src="figures/seed15.png" style="max-width:100%"/></p>

### 8.4　从 279 个分数恢复头像

<p>设 ℓ = WC · c + BC。先以每组最大分数确定来源属性，再按来源编号读取目标组的条件偏置。若眼形编号为 e、嘴形候选为 j，嘴形最后由 argmaxⱼ(ℓ嘴,j + 表[e,j]) 决定。此处求最大值时无需计算 softmax，因为指数函数严格单调，分母在同一组内相同。</p>

<p>以发布版种子 000015 的最终眼形 26 为例。第 1 张条件表有 16 列，嘴形候选 5 对应「搭配权重」第 1 + 26 × 16 + 5 = 422 项。该候选原始分数在「评分」第 116 + 5 = 121 项。两项相加后参与 16 个候选的比较。</p>

<p>最终得到 5 组配色、11 组图层和 1 组镜头。分层图形按笔段写入 80 × 80 的工作画布，预留肩部与旋转空间。选中镜头对应的 4,096 个索引，将结果采回 64 × 64。第 5.5 节的 U 正是这次解码出的 RGB 图像减 127.5。</p>

~~~text
最终编号    [5, 5, 7, 0, 1, 13, 7, 3, 8, 5, 26, 2, 5, 1, 19, 12, 10]
RGB SHA-256    d7549127fff727ccf172cdaaa922c7c11b54a414698fb5c9cffe2309d60ab4c4
~~~

<p>该摘要计算的是按行存储的 64 × 64 × 3 个原始 RGB 字节。PNG 文件含压缩和元数据，直接对 PNG 文件求摘要会得到不同结果。</p>

## 09　将 JSON 编译为 SB3

### 9.1　选择编译方法

<table><thead><tr><th scope="col">需求</th><th scope="col">入口</th><th scope="col">是否重新生成脚本</th></tr></thead><tbody><tr><td>替换同结构模型</td><td>compile_sb3.py</td><td>沿用模板的脚本与资源，更新 19 张列表</td></tr>
<tr><td>修改积木结构或渲染器</td><td>rebuild.py</td><td>在临时目录执行 build.py，重新创建角色、积木、造型和工程</td></tr>
<tr><td>查看已生成工程</td><td>inspect_sb3.py</td><td>只读检查，按实际引用关系输出脚本摘要</td></tr>
</tbody></table>

<p>训练后常用第一种。模板要求标准 Scratch 3，仅含画笔扩展，模型维度与属性表保持一致。含社区插件或额外扩展的 Gandi 工程不应直接充当此模板。</p>

~~~shell
python compile_sb3.py --template template.sb3 --weights runs/dream96 --out outputs/dream96.sb3
python work/validate.py outputs/dream96.sb3
python inspect_sb3.py --sb3 outputs/dream96.sb3 --weights runs/dream96 --out outputs/dream96-report.json
~~~

<p>工程验证器检查积木图和资源。最后一条再逐项比对模型参数，可区分“压缩包可打开”与“实际写入本次训练权重”。不传 --weights 时只能做结构检查。</p>

### 9.2　19 张表如何写入 project.json

<p>SB3 是 ZIP 容器，根目录包含 project.json 及资源文件。遍历 targets，找到名为「扩散采样与像素画笔」的非舞台角色。角色的 lists 是以列表 ID 为键的映射，每个值保存列表显示名称和数据数组。编译器先按名字定位，再替换数据数组，保留原列表 ID，因此所有 data_itemoflist 积木继续指向原来的列表。</p>

<table><thead><tr><th scope="col">内容</th><th scope="col">表数</th><th scope="col">总项数</th></tr></thead><tbody><tr><td>W1、B1、W2、B2、W3、B3、WC、BC</td><td>8</td><td>126,775</td></tr>
<tr><td>A、B、P、Q</td><td>4</td><td>48</td></tr>
<tr><td>保留表、信号表</td><td>2</td><td>24</td></tr>
<tr><td>搭配权重</td><td>1</td><td>2,740</td></tr>
<tr><td>搭配依据、搭配目标、评分起点、搭配起点</td><td>4</td><td>24</td></tr>
<tr><td>合计</td><td>19</td><td>129,611</td></tr>
</tbody></table>

<p>网络和角度系数按 8 位有效数字写入，这与导出阶段的 6 位小数是两种不同精度。搭配权重直接使用 pairing.json 中的值。保留表和信号表从 alpha、sigma 的相邻两个边界计算。编译器还会检查时间表端点、单调性、维度和项目内部的 JSON 体积阈值。</p>

<p>原版搭配依据为 [11, 11, 14, 14, 14, 16]，目标为 [10, 12, 7, 13, 15, 17]。组号转成一基索引，属性的候选编号继续从 0 计数。6 张表的起点依次为 1、513、769、1273、1609、2169。</p>

### 9.3　从源码生成全部积木

~~~shell
python rebuild.py --weights runs/dream96 --out outputs/full.sb3
python inspect_sb3.py --sb3 outputs/full.sb3 --weights runs/dream96 --out outputs/full-report.json
~~~

<p>该路径在 Windows 验证。<code>rebuild.py</code> 将构建模块、两份 JSON、绘图代码和原版封面放入临时目录，运行 <code>work/avatar7/build.py</code>。全量构建不读取 template.sb3。字体路径由 <code>work/avatar7/vector_ui.py</code> 定义，默认从 Windows 字体目录读取 NotoSansSC-VF.ttf、seguisb.ttf、segoeui.ttf、seguisym.ttf 和 consola.ttf。跨平台换权重可直接用 9.1。</p>

<p><code>work/blocks.py</code> 的 Sprite.chain 为每个顺序积木分配 ID，令前一块的 next 指向下一块，并设置反向的 parent。循环体的入口放在 inputs.SUBSTACK。循环后的积木才接入循环块的 next。算术运算嵌入 inputs，列表和变量在 fields 中同时保留显示名与 ID。自定义积木的原型与调用共享 proccode 及参数 ID。</p>

<p>以发布模板的「去噪层甲」为例。可直接解压并查看 <code>project.json</code> 的 targets[1].blocks。不同工具重新保存后 ID 可能变化，应先按角色名及 proccode 定位。</p>

<table><thead><tr><th scope="col">实际键</th><th scope="col">opcode</th><th scope="col">关联</th></tr></thead><tbody><tr><td>b704</td><td>procedures_definition</td><td>custom_block 指向 b706，next 指向 b707</td></tr>
<tr><td>b706</td><td>procedures_prototype</td><td>名称为「去噪层甲」，warp 为 true</td></tr>
<tr><td>b707</td><td>data_deletealloflist</td><td>清空列表「隐层甲」，列表 ID 为 b106</td></tr>
<tr><td>b708</td><td>data_setvariableto</td><td>初始化权位，接入后续行循环</td></tr>
</tbody></table>

<p><code>work/avatar7/build.py</code> 中的 dense 生成四组全连接层。dot 将 8 个乘积分成左右两半，递归合并成一棵加法树。每轮循环处理 8 列。自定义积木勾选「运行时不刷新屏幕」，在较长的采样流程之间显式等待 0 秒，让舞台有机会刷新。</p>

## 10　生成出的积木与逐步验收

<p>以下积木图按 SB3 内的实际 opcode、列表名和连接关系重绘。每张图都注明了省略范围。打开工程选择角色「扩散采样与像素画笔」，在「自制积木」中定位同名定义。列表可以从「变量」分类查看。</p>

### 10.1　一次全连接如何展开

![图 2　去噪层甲。长点积保留第一项，另外 7 项在图中折叠。每个输出神经元都执行完整的 96 次乘法。](figures/01_dense.png)

图 2　去噪层甲。长点积保留第一项，另外 7 项在图中折叠。每个输出神经元都执行完整的 96 次乘法。

<p>设某层输入宽度为 n，输出宽度为 m。Scratch 中第 i 行第 j 列的权重索引为 (i − 1)n + j。时间偏置索引为 (k − 1)m + i。第一层 n = 96、m = 224。以第 7 步第 2 个神经元为例，先定位 B1[(7 − 1) × 224 + 2]，即第 1346 项，再取 W1 第 97 至 192 项。</p>

<table><thead><tr><th scope="col">操作</th><th scope="col">对应数据</th><th scope="col">累加结果</th></tr></thead><tbody><tr><td>读取偏置</td><td>B1 第 1346 项</td><td>−0.14608200</td></tr>
<tr><td>第一项乘法</td><td>W1 第 97 项 −0.099797 乘潜变量第 1 项 −0.66246881</td><td>该乘积为 +0.06611240</td></tr>
<tr><td>第 1 轮</td><td>首 8 项的乘积和为 −0.55271632</td><td>加上偏置得到 −0.69879832</td></tr>
<tr><td>第 12 轮</td><td>全部 96 项的点积为 0.83969905</td><td>加上偏置得到 0.69361705</td></tr>
<tr><td>ReLU</td><td>与 0 比较取较大值</td><td>隐层甲第 2 项为 0.69361705</td></tr>
</tbody></table>

<p>注意要在整行累加完成后才执行 ReLU。如果每 8 项就把负数清零，本例第一轮的 −0.69879832 会丢失。<code>verify_math.py</code> 会打印本例的偏置、首项、前 8 项、完整点积和激活输出。</p>

### 10.2　第二层、输出层与采样更新

<table><thead><tr><th scope="col">自定义积木</th><th scope="col">输入与输出</th><th scope="col">外层循环</th><th scope="col">每行 8 项一组</th><th scope="col">激活</th></tr></thead><tbody><tr><td>去噪层甲</td><td>潜变量 → 隐层甲</td><td>224</td><td>12 次</td><td>ReLU</td></tr>
<tr><td>去噪层乙</td><td>隐层甲 → 隐层乙</td><td>224</td><td>28 次</td><td>ReLU</td></tr>
<tr><td>估计速度</td><td>隐层乙 → 速度</td><td>96</td><td>28 次</td><td>无</td></tr>
<tr><td>解码参数</td><td>预测 → 评分</td><td>279</td><td>12 次</td><td>无，BC 与时刻无关</td></tr>
</tbody></table>

<p>每步总计 96 × 224 + 224² + 224 × 96 + 96 × 279 = 119,968 次线性层乘加。12 步为 1,439,616 次，尚未计入偏置、激活、属性校准和绘图。</p>

![图 3　推进扩散。完整保留 96 维更新循环。「分量」保存旧 z，避免写回时改变另一个表达式的输入。](figures/02_step.png)

图 3　推进扩散。完整保留 96 维更新循环。「分量」保存旧 z，避免写回时改变另一个表达式的输入。

<p>在第 7 步、第 1 维，输入索引为 (7 − 1) × 96 + 1 = 577。「轨迹潜值」第一段保存初始向量，所以第 577 项为本步输入，第 673 项为下一步输入。「轨迹速度」与「轨迹净值」各自的第 577 项对应本步速度和 c。</p>

### 10.3　连接主循环、解码和画笔

![图 4　左侧为调度与「准备像素场」，右侧为「生成一步」。省略空闲状态的键盘、鼠标与输入分支。两次更新三色像素场分别处理 2,048 个像素。](figures/03_loop.png)

图 4　左侧为调度与「准备像素场」，右侧为「生成一步」。省略空闲状态的键盘、鼠标与输入分支。两次更新三色像素场分别处理 2,048 个像素。

<p>按 S 输入 000015，生成过程中按 P 暂停，按右方向键前进一步。检查「编码」第 17 项，发布参数在第 5、6、7 步的镜头编号为 10、5、10。第 11 至 12 步第 2 项瞳色编号从 4 变成 5。该样本为闭眼表情，瞳色变化很难从成图识别。完成后的进度条只回放像素帧，不能据此读取当时的属性列表。</p>

<p>打开 DDIM 页面，检查第 7 步的更新值为 −0.6376，第 8 步输入应相同。第 12 步的干净估计和输出均约为 −0.5684。与 Python 的 outputs/seed15/12.png 对照时，关闭手动配色、镜像和脸型偏好。</p>

### 10.4　两条构建路径的实测结果

<p>在同一次实验中，模板编译和源码构建生成的 project.json 字节完全一致，19 张列表均通过检查。两份 SB3 的 ZIP 时间戳可能不同，整包摘要不能代替内容比较。</p>

<p>重新训练得到的 training.pt 和 run.json 与发布文件逐字节一致。该次重拟合的 2,740 项搭配权重中有 85 项相差约 10⁻⁶，条件表的验证结果相同。种子 000015 的 13 帧 RGB 与发布版逐帧一致。此结论只覆盖这一次实验和该种子，不能外推到所有设备与种子。</p>

## 11　故障定位与最小实验

### 11.1　从哪个文件开始排查

<table><thead><tr><th scope="col">现象</th><th scope="col">优先查看</th><th scope="col">修复或复核</th></tr></thead><tbody><tr><td>找不到 trainset.npz</td><td>configs/pixel96.json 的 dataset</td><td>确认未多解压一层目录。数据包的顶层应为 work</td></tr>
<tr><td>数据校验失败</td><td>check_data.py 报出的 SHA-256</td><td>确认生成器为 training_v2_5，未换图层或重压 NPZ。自定义数据需要另立基准</td></tr>
<tr><td>训练未产生模型</td><td>runs/dream96/train.log 最后几行</td><td>确认没有只执行 --check 或 --smoke。当前训练器结束后统一导出，中断不会写出可续训状态</td></tr>
<tr><td>显存不足或 BF16 不可用</td><td>实际启动命令和设备</td><td>先降低 batch 和 noise_batch。无法使用 BF16 时设 device 为 cpu，再换实验名</td></tr>
<tr><td>检查点转出 JSON，仍无法编译</td><td>pairing.json 的 model 字段</td><td>核对 run.json 字节摘要。用同次训练的 pairing.py 重拟合</td></tr>
<tr><td>长宽正确，生成仍异常</td><td>W1 首行、B1 第 1346 项</td><td>检查矩阵转置、行起点、时间步编号和激活位置</td></tr>
<tr><td>第 1 步出现无穷大</td><td>a = 0 的分支</td><td>用 c = az − sv̂ 反解，避免除以信号幅度</td></tr>
<tr><td>第 12 步 c 与 z′ 不同</td><td>P、Q、A、B 的最后一项</td><td>检查最后一步是否从 7.5° 更新到 0°，确认读取的是同一个旧 z</td></tr>
<tr><td>JSON 的模型表都正确，画面仍不同</td><td>17 项编码和绘图版本</td><td>编码先分叉就查搭配表与手动选项。编码相同再查图层、镜头和颜色表</td></tr>
<tr><td>完整构建找不到字体</td><td>vector_ui.py 中的字体映射</td><td>只换权重可使用已有模板。需要改 UI 时配置可用的字体路径并检查排版</td></tr>
</tbody></table>

### 11.2　在没有模板时验证编译原理

<p>精简实验独立存放在 <code>mini</code>。先切换工作目录。已有 net.json 时可以只执行 to_sb3.py。它使用标准库生成一份只含舞台的 SB3，重复运行会替换同名文件。</p>

~~~shell
cd mini
python train_mini.py
python to_sb3.py
python ../work/validate.py face.sb3
cd ..
~~~

<p>训练数据直接从中心为 −1.2、0、1.2 的三种一维分布等概率抽取，标准差为 0.08。网络为 1 → 16 → 1，参数量为 16 + 12 × 16 + 16 = 224。每批 512 个样本，Adam 学习率 0.01，更新 5,000 次。精简实验不使用正式训练集，训练和推理的形状与正式模型不同。</p>

![图 5　一维实验的舞台积木。图中保留第一个隐藏单元，省略其余 15 个单元与循环前初始化，常量仅显示 6 位有效数字。](figures/04_mini.png)

图 5　一维实验的舞台积木。图中保留第一个隐藏单元，省略其余 15 个单元与循环前初始化，常量仅显示 6 位有效数字。

<p>在舞台勾选 t、z、v、c。将循环前的 z 固定为 0.6。随包权重的最终 z 约为 0.7672，高于表情阈值 0.6，显示微笑。再在计算 c 之前插入「将 v 设为 0」。每一步只剩乘 cos(π/24)，因此 12 步后应得到 0.6 × cos(π/24)¹² ≈ 0.5412，显示平静。这一结果与训练权重无关，适合单独排查循环和时间表。</p>

## 12　源码索引与参考资料

<table><thead><tr><th scope="col">用途</th><th scope="col">源码位置</th><th scope="col">行号</th></tr></thead><tbody><tr><td>数据合成</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/training_v2_5/atlas.py#L604-L683">work/training_v2_5/atlas.py</a></td><td>L604-L683</td></tr>
<tr><td>编码器与速度网络</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/training_v2_5/train.py#L167-L229">work/training_v2_5/train.py</a></td><td>L167-L229</td></tr>
<tr><td>训练与白化</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/training_v2_5/train.py#L292-L433">work/training_v2_5/train.py</a></td><td>L292-L433</td></tr>
<tr><td>校准与原始导出</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/training_v2_5/train.py#L526-L697">work/training_v2_5/train.py</a></td><td>L526-L697</td></tr>
<tr><td>搭配表</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/training_v2_5/pairing.py#L54">work/training_v2_5/pairing.py</a></td><td>L54</td></tr>
<tr><td>训练配置</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/configs/pixel96.json">configs/pixel96.json</a></td><td>全文</td></tr>
<tr><td>实验入口</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/train_run.py#L16">train_run.py</a></td><td>L16</td></tr>
<tr><td>数据验收</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/check_data.py#L46">check_data.py</a></td><td>L46</td></tr>
<tr><td>检查点导出</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/export_checkpoint.py#L37-L88">export_checkpoint.py</a></td><td>L37-L88</td></tr>
<tr><td>逐步计算</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/inspect_step.py#L41-L66">inspect_step.py</a></td><td>L41-L66</td></tr>
<tr><td>推理与图像</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/predict.py#L19-L41">predict.py</a></td><td>L19-L41</td></tr>
<tr><td>数学验证</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/verify_math.py#L19">verify_math.py</a></td><td>L19</td></tr>
<tr><td>模板编译</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/compile_sb3.py#L109-L177">compile_sb3.py</a></td><td>L109-L177</td></tr>
<tr><td>完整构建</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/rebuild.py#L15">rebuild.py</a></td><td>L15</td></tr>
<tr><td>生成积木图结构</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/blocks.py#L72-L121">work/blocks.py</a></td><td>L72-L121</td></tr>
<tr><td>全连接与速度更新</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/avatar7/build.py#L265-L288">work/avatar7/build.py</a></td><td>L265-L288</td></tr>
<tr><td>轨迹记录</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/avatar7/trace.py#L11">work/avatar7/trace.py</a></td><td>L11</td></tr>
<tr><td>最终渲染</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/work/avatar7/atlas.py#L684">work/avatar7/atlas.py</a></td><td>L684</td></tr>
<tr><td>检查 SB3</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/inspect_sb3.py#L30">inspect_sb3.py</a></td><td>L30</td></tr>
<tr><td>一维训练</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/mini/train_mini.py">mini/train_mini.py</a></td><td>全文</td></tr>
<tr><td>一维编译</td><td><a href="https://github.com/nekokiana/PixelDream/blob/main/mini/to_sb3.py">mini/to_sb3.py</a></td><td>全文</td></tr>
</tbody></table>

### 12.1　扩散模型与采样

<p>[1] Ho, J., Jain, A. &amp; Abbeel, P. <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>. NeurIPS 2020，arXiv 2006.11239。第 2 节式（4）给出任意时刻的条件边缘分布，对应第 5.1 节。</p>

<p>[2] Song, J., Meng, C. &amp; Ermon, S. <a href="https://arxiv.org/abs/2010.02502">Denoising Diffusion Implicit Models</a>. ICLR 2021，arXiv 2010.02502。第 4.1 节式（12）的确定性采样对应第 5.4 节。</p>

<p>[3] Rombach, R. et al. <a href="https://arxiv.org/abs/2112.10752">High-Resolution Image Synthesis with Latent Diffusion Models</a>. CVPR 2022，arXiv 2112.10752。第 3 节讨论表征压缩和潜空间扩散。《像素绘梦》使用监督属性和离散图层渲染，未直接加载该文的图像生成权重。</p>

<p>[4] Salimans, T. &amp; Ho, J. <a href="https://arxiv.org/abs/2202.00512">Progressive Distillation for Fast Sampling of Diffusion Models</a>. ICLR 2022，arXiv 2202.00512。附录 D 式（26）至（30）给出角度下的速度和反解。本项目直接训练 12 个时刻，未使用教师模型蒸馏。</p>

### 12.2　配套文档

<p>训练流程的文档组织参考 OpenVPI 维护的 DiffSinger <a href="https://github.com/openvpi/DiffSinger/blob/main/docs/GettingStarted.md">Getting Started</a> 和 <a href="https://github.com/openvpi/DiffSinger/blob/main/docs/BestPractices.md">Best Practices</a>。本文中的数据、配置字段、模型和导出工具均属于《像素绘梦》。</p>

<p><a href="https://pytorch.org/get-started/previous-versions/">PyTorch 版本与安装命令</a>　<a href="https://docs.pytorch.org/docs/stable/generated/torch.load.html">torch.load 参数</a>　<a href="https://docs.python.org/3/library/venv.html">Python 虚拟环境</a></p>
