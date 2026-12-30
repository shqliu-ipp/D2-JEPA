# D²-JEPA 中文说明

这是用于 EAST 可见光视频多标签异常识别的核心代码。模型根据当前 50 ms 窗口和同一炮次的历史信息，对 MARFE、ELM 和 FLASH 分别判定。FLASH 指光学强增亮，不是破裂标签。

[英文主页](README.md) · [数据格式与接入说明](DATA.md)

## 快速运行

建议使用 Python 3.10 或 3.11，从仓库根目录运行以下命令。GPU 环境请先安装与 CUDA 匹配的 PyTorch。演示全部使用程序生成的数据，不需要 EAST 原始视频或服务器连接。

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m d2jepa.data demo
python -m d2jepa.train demo runs/demo --device cpu --seeds 913 --pre-epochs 1 --epochs 1 --batch-size 32
python -m d2jepa.evaluate demo runs/demo --seeds 913
python -m d2jepa.predict demo/example.npz runs/demo/seed_913/fold_0.pt --output runs/demo/predictions.npz --export runs/demo/model.pt
python -m d2jepa.cam demo/example.npz runs/demo/seed_913/fold_0.pt ELM runs/demo/cams.npz --segments 4 --device cpu
~~~

演示训练会生成五折模型。上面的预测和解释示例使用第 0 折对应的样本与模型。重复实验时请使用新的输出目录。合成数据仅用于验证流程，不能用于复现论文中的性能数值。

## 接入真实数据

每炮先完成放电时钟对齐、相机方向统一和标签复核。已有特征缓存可直接提供 manifest.parquet 和 fields.npy；如只有已对齐的灰度帧数组，可使用 prepare 模块按清单提取特征。数据文件与权重不随代码发布。

~~~bash
python -m d2jepa.prepare manifest.parquet frames data
python -m d2jepa.train data runs/full --device cuda
python -m d2jepa.evaluate data runs/full
~~~

默认按实验日分五折，三个随机种子分别为 913、1913 和 2913。单个任务的未知标签为 -1，不参与该任务的监督与评分。预训练采用局部遮挡、EMA 教师和状态/偏差联合损失。动态分支使用五通道及历史摘要，直接监督分支使用当前窗的三个通道。两路独立训练，推理时选取动态分支的 MARFE、FLASH 和直接监督分支的 ELM 输出。

评估先合并每个种子的五折留出预测，再统计均值和标准差。集成只平均同一测试折不同种子的概率，最后以 0.5 阈值分别判定三个任务。不同设备上 Grad-CAM++ 对浮点误差较敏感，复核时应使用一致的计算环境。
