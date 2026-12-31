# Mackey-SE(3)-RoPE 非官方实现

[项目主页](https://zhy-tdt.github.io/Mackey-SE3-RoPE/) · [arXiv 论文](https://arxiv.org/abs/2612.46967) · [引用](CITATION.bib) · [English](README.md)

## 先看论文要解决的问题

把整套世界坐标系一起平移或旋转，相机之间的相对位姿没有变化。能否让注意力打分也完全不变，同时让历史只编码一次、查询和键的位姿编码算子始终有界？

定理 1 说明，在依赖平移、连续且具有有限维位姿可分离分解的双线性核中，精确的左 SE(3) 不变性会迫使查询、键两侧的算子族都无界。Mackey 用球面求积近似连续旋转不变性，保留精确的全局平移不变性和特征范数，支持写入一次、反复读取的 KV 缓存。

在源码根目录运行下面两条命令。

~~~bash
python -m examples.geometry_check
python -m examples.one_cache
~~~

第一条只需要 Python 3.10+。它比较同一批相机在整体平移、整体旋转前后的打分，也检查只移动其中一台相机时打分仍会变化。第二条需要 PyTorch 2.4+，用 16 个查询位姿核对缓存输出和重算输出。两个例子都使用合成输入。

## 第一次运行

**跨平台源码包**适合已有 Python 的电脑。在解压目录打开终端，运行 `python run.py`。macOS 和 Linux 可用 `python3 run.py`。如果环境中缺少 PyTorch，首次运行会联网，在独立虚拟环境安装 CPU 版本。推荐 64 位 Python 3.11–3.14。如果已有 PyTorch，直接运行 `python run.py --offline`。所有安装位置见 [README](README.md)。

暂时不安装任何第三方依赖，也能用 Python 3.10 及以上版本运行 `python demo.py`。这条命令只检查四种编码的数值性质，不进行训练。

**如果另有 Windows x64 离线包**，可在 Intel 或 AMD 电脑上运行。此处的 Source ZIP 是源码包，不含离线运行时。完整解压到可写目录，双击 `RUN_WINDOWS.cmd`。首次会在当前文件夹内校验和展开依赖，请预留约 1 GB 磁盘空间。无需管理员权限、联网、显卡、Python 或模型权重。若 Windows 提示路径太长，换到较短路径，如 `C:\Mackey`。

## 跑完看什么

1. 终端显示四种球面布局的离线检查和单元测试结果。
2. 一层注意力模型从零训练 160 步。每张合成地图有 16 个随机颜色，写入顺序被打乱。查询只有相机位姿不同，模型需要找回相应颜色。训练和评估用不同地图。
3. 在 `runs/demo/report.html` 中比较目标颜色、训练前预测、冻结缓存预测和 INT8 缓存预测。训练曲线来自本次运行。包内也提供了已训练的合成示例权重，可用 `python -m examples.replay --folder sample` 单独读取。想先看效果，可直接打开 `sample/report.html`。
4. `runs/demo/weights.pt` 保存刚训练的模型参数，`metrics.json` 保存每一步的验证结果。启动脚本会重新加载权重，逐个查询 16 次并与整批计算比较。再次运行会覆盖默认目录里的这三个文件。

## 继续使用

**已有模型时，先跑 `python -m examples.transfer`。** 它把标准 PyTorch Transformer 层的权重转入几何注意力，检查共用位姿时输出是否一致，再改变位姿并做反传。Windows 离线包首次启动后可用 `runtime\python.exe -m examples.transfer`。接入细节见 [模型接入指南](docs/integration.md)。

- 保留已有的 64 维每头投影，可以用 `MackeyAttention.from_mha(layer)`。此时缓存变成每头 96 维，重建优化器后再微调。原模型必须使用受支持的标准 MHA，并在前向中传入位姿。
- 若缓存必须保持每头 64 维，可重新训练投影。论文的 Octa6、Icosa12 和 Adaptive 4O3I 每头输入分别为 44、24 和 32 维。另提供 36 维的 6O2I 变体。
- 混合相机分支用 `RayMackey192()`，每头 156 维输入，192 维缓存，传入射线到世界的旋转、相机中心和二维网格索引。通用 `width=192` 是另一种布局。
- 0.2 版通用预设频率范围改为 0.05–3.0，旧版默认是 0.05–0.8。载入旧权重前需确认原来实际使用的范围。升级时清空旧缓存，按原始输入重建。
- 预训练 DeiT-Tiny 的完整接入示例见 [examples/deit.py](examples/deit.py)。该可选测试需要匹配版本的 torchvision、safetensors 和单独提供的公开权重。离线主流程无需这些依赖。

下面的命令假设当前 Python 环境可以导入 PyTorch。在 Windows 离线包里，首次运行完成后可将命令中的 `python` 换成 `runtime\python.exe`。

| 目的 | 命令 |
| --- | --- |
| 只检查代码 | `python run.py --offline --check-only` |
| 从头训练并另存结果 | `python -m examples.train --steps 200 --output runs/new` |
| 读取刚保存的权重并逐个查询 | `python -m examples.replay --folder runs/new` |
| 相机射线和三种缓存的时间、占用、误差 | `python -m examples.stream --frames 16` |
| 在已有环境安装为库 | `python -m pip install .` |

要接入自己的 Transformer，先看 [README 的使用示例](README.md#use-in-your-model)。相机位姿使用 camera-to-world 约定。输入是每个 token 的特征和位姿。64 维缓存的 Octa6、Icosa12、Adaptive 每头输入分别为 44、24、32 维。使用现有模型的投影层时，必须对齐这些维度、频带和坐标单位。

## 范围

此版本独立实现论文公开的核心公式。小实验验证的是编码、训练和历史复用流程。没有打包原团队的视频生成模型、机器人导航工程、真实数据和实验权重。FP8、INT8 测试压缩的是缓存，注意力计算使用还原后的浮点特征。T3 提供数学模块，接入具体预训练网络仍需逐层匹配。

源码尚未指定公开发布许可证。Windows 包内的 Python 及各依赖沿用各自许可，原始许可文件随运行时和依赖包保留。
