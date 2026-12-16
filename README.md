# 像素绘梦 · PixelDream

在 Scratch 3 中从高斯噪声出发，用 12 步确定性 DDIM 生成一张 64 × 64 像素头像。训练在 PyTorch 中完成。Scratch 使用列表储存参数、用自定义积木计算速度场，再将 96 维向量解码为 17 组绘图属性。生成过程可离线运行。

[在线阅读教程](docs/guide.md) · [交互教程下载](https://github.com/nekokiana/PixelDream/releases/download/v1.0.0/PixelDream-guide.html) · [数据集下载 · 273 MiB](https://github.com/nekokiana/PixelDream/releases/download/v1.0.0/PixelDreams-CC0-196608.zip) · [Scratch 3 工程](https://github.com/nekokiana/PixelDream/releases/download/v1.0.0/PixelDream.sb3)

![种子 000015 采样记录](docs/figures/seed15.png)

## 工程结构

本目录是教程配套的 Python 训练、导出与编译工程。正式模型基于合成数据集和 17 组离散属性。mini 目录为独立的一维实验，不能用于生成正式头像。template.sb3 是只带标准画笔扩展的 Scratch 3 模板，不含额外的 Gandi 社区与下载插件。

### 第一步　在此目录执行以下命令，无需安装第三方依赖

~~~shell
python compile_sb3.py --template template.sb3 --weights work/avatar7 --out outputs/baseline.sb3
python work/validate.py outputs/baseline.sb3
python inspect_sb3.py --sb3 outputs/baseline.sb3 --weights work/avatar7 --out outputs/baseline-report.json
~~~

### 第二步　复现完整模型

用 Python 3.12 创建虚拟环境，按设备安装 PyTorch 2.11.0，随后执行下列命令。若已将 PixelDreams-CC0-196608.zip 解压至此目录，跳过 atlas.py data。

~~~shell
python -m pip install -r requirements.txt
python work/training_v2_5/atlas.py data
python check_data.py --first outputs/x0.png --preview outputs/preview.png
python train_run.py --config configs/pixel96.json --check
python train_run.py --config configs/pixel96.json
python runs/dream96/pairing.py
python predict.py --seed 15 --weights runs/dream96 --out outputs/seed15
python compile_sb3.py --template template.sb3 --weights runs/dream96 --out outputs/dream96.sb3
python work/validate.py outputs/dream96.sb3
python inspect_sb3.py --sb3 outputs/dream96.sb3 --weights runs/dream96 --out outputs/dream96-report.json
~~~

### 第三步　独立验证

~~~shell
python export_checkpoint.py --checkpoint runs/dream96/training.pt --out outputs/export/run.json
python inspect_step.py --weights work/avatar7 --seed 15 --dim 1
python verify_math.py
python rebuild.py --weights runs/dream96 --out outputs/full.sb3
~~~

rebuild.py 是需要 Windows 字体的可选全量构建，其他平台可用 compile_sb3.py。原始训练器会写入脚本所在目录，优先使用 train_run.py 为新实验选择独立的 name。不要在已有实验上重复写入。
发布版数据由 work/training_v2_5 中的生成器创建。work/avatar7 提供最终的渲染器和权重。图像训练数据及其属性标签以 CC0 1.0 提供。数据许可不自动适用于代码、权重、字体和封面。宣传封面为图像工具生成插画，实际头像输出见教程中的采样帧。

教程的离线 HTML 版本附有全部配置字段、文件校验值、公式推导、积木重绘图和可交互的 12 步轨迹。数据归档独立分发，不计入源码 ZIP。

[离线静态教程](docs/guide.html) · [积木图](docs/figures) · [数据集说明](docs/dataset.txt)
