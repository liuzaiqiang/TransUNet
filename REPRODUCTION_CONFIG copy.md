# 实验配置

模型固定为R50-ViT-B_16，224×224，n_skip=3，patch=16。Synapse 9类，ACDC 4类。灰度1通道在原始forward内部重复3通道。预训练采用R50+ViT-B_16.npz，默认放在项目上四级/pretrained_pth/vit_checkpoint/imagenet21k/（该子目录是本补丁的约定，EMCAD没有ViT子目录规范，可显式覆盖）。必须自行取得作者README提供的真实权重，不能使用其他模型或同名伪文件。

默认seed=1234、batch=24、lr=.01、SGD momentum=.9、weight decay=.0001，CE/Dice各0.5、poly power .9，原始随机旋转/翻转，num_workers=8，AMP默认关闭。batch 12或6时默认线性缩放LR=.005/.0025，依据作者README；可显式BASE_LR覆盖。迭代预算默认14,000/20,000，MAX_EPOCHS与MAX_ITERATIONS互斥。固定迭代预算在不同batch下样本暴露量不同；如采用原代码150 epochs，要明确记录，不可混称为同一协议。独立验证每epoch结束或预算最后一次，按Dice降序，平分取更早epoch。TopN默认3。新入口不使用测试集选权重。不同模型使用同一患者划分、标签和评价规则。正式预训练覆盖报告包括源文件SHA256、加载的参数名、随机初始化层、元素匹配比例；该比例不是原作者官方权重来源证明。

当前依赖：现代PyTorch（建议已有EMCAD 2.5.x或兼容版本）、ml-collections、numpy、scipy、h5py、nibabel、Pillow、matplotlib、segmentation-mask-overlay、THOP。不要直接安装原requirements.txt覆盖现有CUDA环境（旧torch 1.4）。本机CPU测试2.10.0，无CUDA。全量模型依赖实际未安装，未测试。只支持Linux启动脚本。
