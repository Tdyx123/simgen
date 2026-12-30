# SimGen · 从 PIPER-X 轨迹生成交互式 MuJoCo 采摘环境
[轨迹合成技术方案](docs/轨迹合成技术方案.md) · [合成示范与验收指南](DEMOGEN.md) · [百条视觉示范](outputs/synthetic_v1/report.html) · [千条物理示范](outputs/synthetic_1k/report.html)

[端到端建模白皮书 · 从真实机器人轨迹到模拟环境](docs/从真实机器人轨迹到模拟环境.html)　涵盖基础模型、三维定位、物理交互和 12 条记录的验证结果。下载后可用浏览器离线阅读。

## 从采集记录直接生成环境

同一套设备只需更换 `--episode` 和输出目录。每条记录包含 `states.jsonl`、`camera.jsonl`、`meta.json` 和 `video.mp4`。默认使用 CPU，按视频时间戳对齐反馈关节角和夹爪开度，自动完成重建、编译、静置检查、动力学回放及报告。

```bash
source local_env.sh
D=/data1/dwb/strawberry_teleop
python -m simgen.pipeline --episode "$D/episode_20261209_183304" --output outputs/demo

# 同一相机支架的新记录默认复用冻结标定。可选 SAM 和 DA3 辅助定位。
python -m simgen.pipeline --episode "$D/episode_20261209_183304" --output outputs/vision_demo \
    --sam /data1/dwb/models/sam3 --da3 .models/da3 --device cuda:1

# 仅对参与自标定的历史记录做逐条留出评估
python -m simgen.pipeline --dataset "$D" --output outputs/new_check --workers 3 \
    --holdout outputs/pipeline/calibration --baseline outputs/physical_verified/comparison.csv
```

[逐条留出报告](outputs/pipeline/final/report.html) · [逐条指标](outputs/pipeline/final/summary.csv) · [相机验证](outputs/pipeline/calibration/report.html)

- `simgen/assets/models.yaml` 管理基础模型版本、机器人控制与接触、容器尺寸、果实质量、桌面几何、植株和任务参数。机械臂使用随包 URDF 和 STL。可用 `--model-config` 指定完整配置。所有物体保持统一外观和碰撞几何。
- `simgen/assets/camera.yaml` 来自同一安装的 12 段联合自标定。更换相机、支架或时钟设置时用 `--calibration` 指定新标定。可填入实测 `table_z`。未提供桌高时，通过植株点云和标称叶高或多视角盆体中心估计支撑面，记为低置信度。无板标定只验证内部一致性。
- CPU 使用颜色、轮廓和 SIFT。花盆通过植株分布和盆体轮廓定位。杯口采用固定尺寸圆环，至少三帧、15 mm 基线、留出误差不超过 5 px、子集偏移不超过 10 mm。必要时补扫视频。无法验证杯口时，仅在有足够搬运距离和释放高度时采用释放点的水平位置。
- 采摘前的果实先统一三角化，至少三个视角、25 mm 基线，检查尺度和重投影后按闭爪位置选目标。没有闭爪时使用支持度最高的实例。无可靠果实时，仅在植株可达范围内允许用闭爪位置估计。容器底面贴桌，受限优化同时检查支撑范围、枝条长度和物体间距。证据不足或约束冲突时拒绝该条，批处理继续，汇总后返回非零状态。
- `--build-only` 跳过回放。`simgen.build` 和 `simgen.batch_build` 仍可单独构建。`--reuse` 校验输入内容、标定、配置、分割设置和代码指纹，仅复用关键帧和掩码。新实验推荐独立输出目录。
- `reconstruction.json` 记录位置来源、误差与修正量。`validation.json` 记录阶段、失败原因、最大初始穿透及每颗果实静置 0.5 秒后的漂移。穿透超过 0.5 mm 或任一果实漂移达到 15 mm 时不发布该环境。`scene.xml`、`scene.yaml` 和 `assets/` 即可独立交互。`trajectory.npz` 供回放使用。动作估计参与过重建，回放成功率不能代表新策略的成功率。

当前版本处理一盆植株、1–5 颗独立草莓和一个固定杯子。默认使用双轴弹簧阻尼关节近似叶柄和果梗，叶片与机器人接触后能回弹。每颗草莓独立记录夹持、受力和脱离。默认双指有效接触持续 40 ms 且果实顶部相对活动锚点位移超过 12 mm 持续 60 ms 才释放连接。脱离、双指离开、果实在杯内且速度低于 35 mm/s 持续 0.5 秒算投放成功。

## 在这台机器上试用

从项目根目录运行。下面的配置适用于无显示器的服务器，桌面键盘操作需要可用的图形会话。

```bash
source local_env.sh
python -m simgen.replay --scene outputs/multi --mode physics
python -m simgen.teleop --scene outputs/multi --target fruit_01
```

键盘窗口中 1–6 增大对应关节角，q/w/e/r/t/y 减小。左右方括号控制夹爪闭合和张开，空格复位，Tab 切换目标并复位，Esc 退出。Python 中用 `env.reset(options={"target":"fruit_02"})` 选择目标。奖励只取决于选定目标。`info["fruits"]` 包含各果实的位姿、任务状态和约束力。

## 实测拉脱力

每次独立拉脱试验占一个 trial。CSV 表头是 `trial,t,force_n`。时间单位为秒，force_n 是经校准、拉力为正的传感器合力读数，单位为牛顿。每次试验前 0.1 秒保留至少 5 个空载样本，单次至少 20 点，采样间隔最多 0.05 秒，拉脱后继续记录至少 0.15 秒。保持与仿真相同的拉动方向和加载条件。采集多次成功拉脱样本，标明品种和成熟度，分别建模。

```bash
python -m simgen.fracture --csv measurements.csv --output outputs/fracture.json
python -m simgen.build --episode "$ep" --output outputs/measured --fracture outputs/fracture.json
```

每次试验按空载中位数去零，以三点中值滤波，检测峰值后的力降。至少 3 次有效试验后输出峰值中位数、四分位数和剔除原因。加载该文件后，仿真在双指有效抓取时检查果梗 connect 约束的三维力模，默认连续 6 ms 达到阈值才脱离。该力模含重力和动态载荷，不能视作传感器测量真值。原始 12 条记录缺少力数据，交付场景使用位移模型。合成测试只验证算法和阈值开关。

## 复现第二阶段评估

```bash
python -m simgen.benchmark --source outputs/batch --output outputs/v2 --workers 3
python -m simgen.replay --scene outputs/multi --baseline outputs/batch/episode_20261209_194113 --stride 3
ffmpeg -y -i outputs/multi/versions_comparison.mp4 -c:v libx264 -pix_fmt yuv420p -threads 4 -movflags +faststart outputs/multi/versions.mp4
ffmpeg -y -ss 7 -i outputs/multi/versions.mp4 -frames:v 1 -vf scale=1440:-1 outputs/multi/preview.jpg
python -m simgen.evaluate --scene outputs/multi --visual
python -m simgen.report_v2 --root outputs/v2 --example outputs/multi
```

成对实验读取此前的轻量分割缓存，分别编译刚性和柔性场景，额外保持最后动作 0.5 秒的结果另列。完整样例单独使用 SAM 3、DA3 和 SAM 3D。二者的检测候选数可能不同。生成时加 `--rigid` 可禁用植物关节。

也可从新环境运行 `python -m pip install -e .`。视觉增强依赖 `python -m pip install -e '.[sam]'` 和 [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) 的 Python 包与权重。本机已在项目的 .deps 和 .models/da3 下准备 DA3-SMALL。SAM 3 直接使用本机的 Transformers 权重。不要加载来源不可信的模型配置。基础仿真和轻量重建不加载深度学习模型。

## 从一条演示开始

输入目录必须包含 meta.json、states.jsonl、camera.jsonl 和 640×480 的 video.mp4。以两份日志的 t 对齐，q 使用弧度，grip 从毫米转成米。

```bash
source local_env.sh
ep=/data1/dwb/strawberry_teleop/episode_20261209_183304

# CPU 版。用颜色提取果实和叶片，用多视角几何与动作证据定位容器
python -m simgen.build --episode "$ep" --output outputs/quick

# 完整视觉版。按本机空闲情况指定 CUDA 设备
python -m simgen.build --episode "$ep" --output outputs/visual \
    --frames 40 --sam /data1/dwb/models/sam3 --da3 .models/da3 --device cuda:1

python -m simgen.replay --scene outputs/visual --mode kinematic
python -m simgen.replay --scene outputs/visual --mode physics --compare-video --stride 3
python -m simgen.evaluate --scene outputs/visual --visual
python -m simgen.generate --scene outputs/visual --num-scenes 2 --seed 42
```

运动学回放直接设置机器人姿态，仅用于检查几何。动力学回放将实测关节反馈插值为 100 Hz 位置目标，物理步长 2 ms。视频按原始时间戳采样，导出为平均帧率。--stride 只控制导出抽帧间隔。若浏览器不支持 OpenCV 的 mp4v，可用 FFmpeg 转成 H.264 的 comparison.mp4 后再生成报告。

批处理示例：

```bash
python -m simgen.batch_build --dataset /data1/dwb/strawberry_teleop --output outputs/all
for scene in outputs/all/episode_*; do
    python -m simgen.replay --scene "$scene"
done
python -m simgen.evaluate --scene outputs/all
```

每次新实验用独立输出目录。对同一条原始视频、相同标定和相同分割设置，可加 --reuse 复用关键帧和掩码。更换标定或分割模型时重新生成。生成的变体使用分段平移和阻尼最小二乘逆运动学更新轨迹，经关节范围、初始穿透和静置检查后逐个回放。按 physics_metrics.json 的 success 筛选演示，生成数量包含失败的回放。

## 历史轨迹无板自标定

同一相机支架、焦距、分辨率和采集时钟设置下，可联合使用至少三条 PIPER-X 采摘记录。每段都需能检测到闭合事件，接近时有足够视差和静态纹理。不同段的物体可以重新摆放。运行示例见 [自标定报告](outputs/autocalib/report.html) 和 [逐条留出结果](outputs/autocalib/reprojection_errors.csv)。

```bash
source local_env.sh
python -m simgen.autocalib --dataset /data1/dwb/strawberry_teleop \
    --output outputs/new_calibration --device cuda:1 \
    --geo .models/geocalib.tar --da3 .models/da3 --sam /data1/dwb/models/sam3 \
    --estimate-intrinsics --estimate-time-offset

python -m simgen.build --episode /data1/dwb/strawberry_teleop/episode_20261209_194113 \
    --calibration outputs/new_calibration/camera.yaml --output outputs/new_calibrated_scene \
    --sam /data1/dwb/models/sam3 --da3 .models/da3 \
    --device cuda:1
python -m simgen.replay --scene outputs/new_calibrated_scene --compare-video --stride 4
python -m simgen.evaluate --scene outputs/new_calibrated_scene --visual
```

本机已准备 [GeoCalib](https://github.com/cvg/GeoCalib) 代码和 [pinhole 权重](https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar)。在新机器上可安装 `python -m pip install git+https://github.com/cvg/GeoCalib.git`，将权重保存为 .models/geocalib.tar。去掉三个模型参数即可运行 CPU 版，使用颜色过滤、默认焦距和安装先验初始化。用 --no-gripper 可关闭指尖约束。对同一输出目录追加 --reuse 会重新提取光流和求解，并复用已有的网络测量，校验输入大小、修改时间和模型路径。原地替换权重后需换输出目录。

算法在每段闭合前按末端运动选取最多 42 帧，利用 SAM 3、颜色和夹爪开度排除动态区域。DA3 不接收机器人位姿，独立预测每段视觉运动。按多尺度 AX=XB 估计各段比例和公共外参，按重投影误差在此初始化与安装先验间选择。GeoCalib 给出共享焦距弱先验。先按 5 ms 间隔搜索 ±300 ms 的静态特征误差，再通过关节插值联合精化共享时差、手眼变换和可选的焦距、两项径向畸变。主点固定在 (320,240)，像素为正方形。用逆深度和两轮加权三角化消去各段的独立三维点，辅以简化夹爪的双指尖角点约束。初值采用标称支架几何，不引用单条采摘记录。

每次留出完整一段，使用其余段估计相机，在留出段六帧窗口中用五帧重建点并预测第三帧。每段的 *_excluded.yaml 仅供实验。observability.json 记录缩放后的图像雅可比奇异值、拟合诊断和全量解相对留出解的变化。无效深度按图像对角线 800 px 计。仅当优化收敛且未触界、全量图像雅可比满秩且条件数小于 10000、汇总中位误差优于旧参数且低于 2 px、P90 低于 5 px、平移和旋转最大变化分别小于 5 mm 和 1° 时才置 calibrated 为真。这个标志代表内部一致性，不能证明真实毫米精度。未通过的估计保留供实验，不会更改默认参数。

启用 SAM 时还会用开度框提示提取每段首帧夹爪轮廓，在原始畸变图像上与简化几何的投影比较。至少三帧有效且留出 IoU 中位数达到 0.85 才允许已通过检查的相机使用机器人遮罩。jaw_iou.json 中参考掩码由模型预测。绝对误差需另用实测尺寸、触点或标定板验证。历史视频没有这些真值。


对比同一原始视频的两次重建时，可在基线场景绑定的同一组目标果实掩码上计算 IoU。每个场景按自身时间偏移设置关节，把理想针孔渲染投回原始像素。paired.jpg 中绿色表示基线的 SAM 3 掩码，橙色表示各自仿真投影，paired.json 保存各帧分数。这项检查同时受资产形状、物体位置与相机估计影响，不能当作独立的标定真值。

```bash
python -m simgen.calib_compare --baseline outputs/multi --scene outputs/auto_scene
python -m simgen.batch_build --dataset /data1/dwb/strawberry_teleop \
    --calibration outputs/autocalib/camera.yaml --output outputs/new_light
python -m simgen.benchmark --source outputs/new_light --output outputs/new_benchmark --workers 4
```

## 一次性标定板标定

1. 固定 7×5 格、DICT_4X4_50、方格边长 30 mm、标记边长 22 mm 的 ChArUco 板。用原采集软件录制相同格式的标定轨迹。建议覆盖 20–30 个不同姿态，至少绕两个轴旋转，每个姿态停稳。
2. 运行 `python -m simgen.calibrate --dataset 标定轨迹目录 --output camera.yaml`。可用 --squares、--square、--marker 调整板参数。--offset 单位为秒，表示机器人采样时间减视频时间。默认零，需独立测量。标定程序通过重投影误差和板在基座系中的位置离散度检查结果。
3. 在 camera.yaml 填写实测 table_z 和 joint_offsets。TCP 和各物体物理尺寸在 models.yaml 中配置，使用米。
4. 生成时加 `--calibration camera.yaml`。K 为相机内参，D 为畸变系数，hand_eye 将 OpenCV 相机系变换到 link6。历史数据必须核对支架、焦距和安装偏移是否保持一致。

当前记录缺少外参真值和力传感器读数。果梗脱离阈值及接触参数属于仿真假设。

## 环境接口

```python
import simgen

env = simgen.make("outputs/183304", camera_names=["wrist", "front"])
try:
    obs, info = env.reset()
    action = env.scene["initial_action"].copy()
    action[6] = 0.055
    obs, reward, terminated, truncated, info = env.step(action)
    print(info["grasped"], info["detached"], info["in_cup"], info["success"])
finally:
    env.close()
```

动作是六个关节目标角加完整夹爪开度，单位为弧度和米。观测包括关节角、速度、夹爪开度、TCP 位姿和请求的 RGB 图像。四元数使用 wxyz。奖励仅在稳定入杯时为 1。默认无时间上限，可自行包装 Gymnasium TimeLimit。

## 如何理解结果

- scene.xml 和 assets 可独立载入 MuJoCo。任务状态机和断开果梗需要 Python 环境。scene.yaml 记录生成参数和拟合证据，编辑后用 `simgen.compiler.compile_scene(scene_dict, output_directory)` 重编译。
- trajectory.npz 包含原时间轴、视频时间轴、动作、相机位姿和 TCP。events.json 中的 close 和 release 是视频帧索引，null 表示未检测到。输出 video.mp4 是原数据软链接，移动目录后需要重新关联才能导出对比视频。
- reconstruction/pointcloud.ply 来自接触前的 SIFT 特征三角化。稠密模式采用重叠视图组、DA3 预测、置信度过滤和体素降采样，输出 dense.ply、类别点云及深度缓存。位置证据见 reconstruction.json。
- physics_metrics.json 记录首次触发时刻和关节跟踪误差。visual_metrics.json 比较接触前每帧最匹配的草莓掩码与仿真果实几何。它受遮挡影响，不能作为三维位置真值。使用了同一演示里的闭合、释放位置和反馈状态，批量结果不能视作独立验证、真实任务标注或策略泛化成绩。
- 已知简化包括固定花盆和杯子、刚性椭球果实碰撞体、近似指尖和关节式柔性植株。叶片碰撞只作用于机器人。复杂多盆场景只重建目标附近的单株。尚未实现 3DGS 或 RoboSuite 集成。

新版场景的 visual_metrics.json 使用闭合前分配给目标实例的掩码。缺少实例关联记录的旧场景按每帧最匹配的掩码计算。

## 验证与来源

运行 `python -m unittest discover -s tests -v`。测试使用合成手眼标定和实际 MuJoCo 动力学，无需原始视频、GPU 或显示器。

网格推理使用 [Meta SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) 的模型组件和 [MoGe](https://github.com/microsoft/MoGe)，本机 SAM 3D 权重来自 [魔搭社区](https://www.modelscope.cn/models/facebook/sam-3d-objects)。上游代码与权重的许可文件保留在各自目录。项目里的 prepare_sam3d.py 对独立下载的 FlexiCubes 代码做了形状检查兼容修改。

PIPER-X 的 URDF 和七个 STL 来自 [AgileX agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf/tree/main/piper_x)，许可见 [资产许可证](simgen/assets/LICENSE)。使用官方关节原点、轴、范围和连杆惯性，指尖及腕部相机按任务近似。视觉权重分别遵循 [SAM 3](https://github.com/facebookresearch/sam3) 与 [DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL) 的许可。

## 真实夹爪、滑移与杯口标定

先运行上面的自动相机标定，保留每段的 `*_excluded.yaml`。下面命令使用独立输出目录。批量验证复用 `outputs/auto_batch` 的原始检测中心并转换到各段留出相机，重新提取夹指、搬运果实及杯子掩码。更换数据或模型时使用新的输出目录。

```bash
source local_env.sh
D=/data1/dwb/strawberry_teleop
A=outputs/autocalib
P=outputs/physical_new
S=outputs/scenes_new

python -m simgen.physical_views --dataset "$D" --calibration "$A" \
    --sam /data1/dwb/models/sam3 --device cuda:2 --output "$P/views"
python -m simgen.gripper_fit --dataset "$D" --calibration "$A" \
    --views "$P/views" --output "$P/gripper"
python -m simgen.physical_eval --dataset "$D" --calibration "$A" \
    --source outputs/auto_batch --root "$P" --scenes "$S"
python -m simgen.contact_fit --dataset "$D" --scenes "$S" \
    --views "$P/views" --output "$P/contact" --workers 4 --abc
python -m simgen.physical_eval --root "$P" --scenes "$S" --workers 4 --video
python -m simgen.physical_report --root "$P" --scenes "$S" --render-check
```

打开 `$P/report.html` 查看消融回放、滑移曲线、夹指轮廓和杯口叠加图。报告引用相邻的场景目录。省略 `--video` 和 `--render-check` 可在无渲染环境下验证动力学。基线用同一组留出相机，可能与旧批量实验不同。每段留出对应的相机和夹爪，摩擦交叉验证复用各段独立生成的场景损失，未在每一折内再次重标全部训练段。

单段实验可用以下命令。批量构建支持相同的三个新增参数。省略参数时保持原有建模方式。

```bash
python -m simgen.build --episode "$D/episode_20261209_182925" \
    --calibration "$A/camera.yaml" --output outputs/physical_example \
    --gripper "$P/gripper/gripper.yaml" --contact "$P/contact/contact.yaml" \
    --cup-fit multiview --sam /data1/dwb/models/sam3 --device cuda:2
```

- `--gripper` 显式加载实验几何。每指的可视外形由四段凸网格组成。新标定文件以 `collision: box` 保留原有盒形碰撞面和惯量。未指定此字段的旧文件沿用网格碰撞，内侧两段用于夹持判定。固定相机和 TCP，按开度分箱初始化，用 Sobel 亚像素边缘、双向轮廓距离、指尖和截线宽度进行逐帧优化。轮廓可见部分约束强，隐藏面、左右偏差和指根长度依赖先验。尺寸和全开度零偏为毫米，tilt 为无量纲斜率。只有相机通过标定、全量和各留出折的最终拟合均收敛、有效帧至少三帧、留出 IoU 中位数达到 0.85 且边界误差不超过 4 px 才打开机器人遮罩。
- 当前构建默认启用固定尺寸杯口拟合。历史物理消融脚本仍可单独运行，旧版尺寸拟合与位置补偿仅保留在历史实验中。
- `--contact` 只应用通过验证的等效参数。腕相机相对 TCP 固定，按约 10 Hz 跟踪果实投影，相对初始三帧居中。每段至少十个样本且持续至少一秒。辨识回放从闭合前 1.5 秒开始，比较限幅 100 px 的平均相对位移误差，各段等权。搜索 0.3 到 3.0 的滑动摩擦及相邻中点，固定扭转、滚动、果梗和驱动基准。区间覆盖近优解和 500 次按段 bootstrap 最优值的 2.5% 至 97.5% 分位数。区间过宽、曲线平坦或留出改善不足 20% 时不更新默认参数。局部遮挡、可见表面变化和反馈开度代替控制命令都会影响结果。
- `jaw.csv`、`motion.csv` 和 `comparison.csv` 分别记录轮廓、可见运动与回放结果。回放以摘下后至释放前 0.1 秒内果心离 TCP 超过 60 mm 标记提前掉落，在释放前 0.3 到 0.1 秒窗口末次检查双侧夹持。没有对应事件的字段留空。真实视频中的疑似离开仅供核查。


### 物理诊断与补采

- `comparison.csv` 包含夹爪、杯位、摩擦的八种组合，另有网格碰撞和固定滑动摩擦 2.0、1.3 的显式接触对照。比较固定摩擦时使用两组显式接触。训练折不可辨识时，摩擦组合不覆盖默认接触。报告同时显示共同可评估片段的搬运结果。为隔离动力学差异，各组复用原始果实检测，未用新遮罩重新分割训练数据。
- `python -m simgen.replay --scene 路径 --trace` 生成每 10 ms 一行的 contacts.csv，批量消融自动启用。记录指间距、双侧接触点数、法向力总和、按力加权的世界系接触法线、果实世界系四元数、果心到 TCP 的距离和 TCP 系相对速度。双侧瞬时接触与持续 40 ms 的夹持判据分开记录。若在报告目录的 previous/ablation 下提供 baseline、mesh 两组旧场景接触记录，报告也列出旧网格的首次差异和末次双侧接触时间。
- `--abc` 额外计算均匀离散先验下的拒绝式近似贝叶斯分布。7 档滑动摩擦与 3 档位置伺服增益倍率（0.8、1、1.2）、3 档接触时间常数倍率（0.75、1、1.25）组成 63 组。距离结合相对位移、速度差和连续三次位移超过 12 px 的开始时刻，接受距离不超过第 20 百分位的组合。可用 `--drops 路径` 加入人工确认的掉落时间，JSON 以完整 episode 名称为键，值为相对第一条有效跟踪样本的秒数，仿真侧以连续三次超过 60 px 近似。缺失标注请省略。contact/abc.json 包含按段留出权重、预测损失和参数相关性。零方差时相关性为空。该分布受网格和阈值影响，仅用于敏感性分析，不能绕过 contact.yaml 验证。
- 需要抽查时，在报告目录提供 landmarks.csv，列为 episode、frame、x、y。像素坐标取原始 640×480 图像，帧号从零开始。标点仅用于报告。可选 `--render-check` 使用 MuJoCo 分割渲染检查投影一致性。cup_consistency.json 记录每段相对其他已验证段杯心 XY 中位数的偏移（米），不覆盖独立定位结果。
- 补采时保存独立批次及同步时间戳。静止杯子拍摄 5–10 个有效视角，争取 50–100 mm 横向基线，并记录是否移动过杯子。接触标定先用已知质量和尺寸的替代物，分别记录开度指令、反馈、经标定的夹持力、夹持与初滑时间，再用独立草莓轨迹检验。没有测力数据时保留等效参数的不确定性。
