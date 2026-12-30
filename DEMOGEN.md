# SimGen-Demo · 用 PIPER-X 真机记录合成草莓采摘示范

目标是生成可独立执行的关节位置控制序列。完整采摘包括接近、抓取、拉脱、持果搬运、释放、稳定入杯。真实关节角和开度来自反馈，真机控制指令、人工成功标签和夹持力均缺失。重建可能使用闭爪和释放位置。所有成功率、力和滑移指标都描述仿真，不能据此判断实机可执行性、果实损伤或策略表现。

## 已有数据

- [技能库](outputs/demo_library/index.json) 收录 12 条原始记录的对齐和回放结果。其中 5 条完整，6 条可用作采摘片段，1 条缺少释放事件。早期通过搬运和入杯的 183916 在拉脱后触发刚性碰撞检查，仅保留局部技能。
- [百条视觉示范](outputs/synthetic_v1/report.html) 使用 B4、L1 和 L2。每条带有腕部 RGB、视频、接触曲线和物理回放。该批次使用早期闭环补偿，并在首次成功时停止。100 条中 46 条达到 Gold，500 次微扰中 287 次在原有长度内成功。额外保持末动作一秒，203 次稳定超时中有 202 次成功。此项诊断没有修改分级。
- [千条物理示范](outputs/synthetic_1k/report.html) 使用 B3、L1 至 L3 和独立随机种子 1042。首次成功后最多保留 100 步剩余原动作。1,513 次尝试后发布 1,000 条，含 4,612,615 个动作。L1、L2、L3 分别有 387、347、266 条。独立回放最大误差为 0。5,000 次位置微扰通过 4,719 次，924 条 Gold、76 条 Silver。24 条预渲染 RGB，可按编号生成其余图像。[文件审计](outputs/synthetic_1k/audit.json)与[统计](outputs/synthetic_1k/summary.json)记录各项结果。仅 120 条的果实和杯口同时来自多视角视觉拟合，其余使用了至少一项动作辅助定位。该批次的[代码快照](outputs/synthetic_1k/implementation.zip)保留了生成时的版本。两批次共用来源，方法、场景采样和观察时长不同，不能直接比较分级比例。
- [六组对照](outputs/demo_ablation_final/summary.json) 每种方法执行同样 12 个场景。每次排除当前布局来源的动作。B0 至 B5 分别通过 0、8、9、9、9、9 个场景，样本不足以区分表现接近的方法。该对照使用改进后的相对下沉补偿。所有候选成功后重新实例化仿真并仅用动作验证，无策略训练。

- [局部片段拼接实验](outputs/demo_partial_final/report.html) 通过 4/40 次，四条的采摘段均来自 183916。另有 26 次未能抓稳。样本量和来源多样性都有限，默认关闭强制拼接。

## 从记录生成

从项目根目录执行。默认沿用现有环境，使用 CPU 完成物理回放。只有渲染需要 OpenGL。已安装 h5py 的环境可直接运行。

```bash
source local_env.sh
D=/data1/dwb/strawberry_teleop
S=outputs/pipeline/final
L=outputs/my_library
O=outputs/my_demos

# 对新数据，先用现有端到端管线构建场景
# python -m simgen.pipeline --dataset "$D" --output "$S" --workers 3

python -m simgen.demogen.library --scenes "$S" --dataset "$D" --output "$L" --workers 4
python -m simgen.demogen.generate --library "$L" --output "$O" \
    --method B4 --levels L1 L2 --num-demos 100 --max-attempts 2000 \
    --seed 42 --workers 4 --perturbations 5 --settle-steps 100
python -m simgen.demogen.audit --root "$O"
python -m simgen.demogen.report --root "$O"
```

建库读取每个子目录的 scene.yaml、scene.xml、assets 和 trajectory.npz。传入 --dataset 时核对原始状态和图像时间线。省略时可仅从场景建库。保留原场景目录以供检索。生成完成后，每条发布示范可独立迁移。

生成任务使用新的输出目录。断点续跑追加 --resume，保留相同方法、种子、等级、来源、代码和微扰次数，允许提高尝试预算、目标数量或改变并发。预算耗尽会以非零状态退出，已验收示范保留。终端输出以去重后的条数为准。不要同时向同一目录运行多个写入进程。

```bash
# 千条规模，先生成和验证物理轨迹
python -m simgen.demogen.generate --library "$L" --output outputs/my_1k \
    --method B3 --levels L1 L2 L3 --seed 1042 --num-demos 1000 \
    --max-attempts 3000 --settle-steps 100 --workers 8

# 独立重放所有已保存动作。0 表示保留已有分级，只验证动作
python -m simgen.demogen.validation --root "$O" --perturbations 0 --workers 4

# 重新运行五次位置微扰并更新每条示范的评级
python -m simgen.demogen.validation --root "$O" --perturbations 5 --workers 4

# 对未能及时稳定的微扰单独延长一秒，结果写入 extended_settle.json
python -m simgen.demogen.diagnostics --root "$O" --workers 4

# 仅检查前五条对指定接触、阻尼及拉脱参数的敏感性
python -m simgen.demogen.diagnostics --root "$O" --physics outputs/demo_sensitivity.json --limit 5

# 同一组场景下比较六种方法，输出逐次结果和分组统计
python -m simgen.demogen.benchmark --library "$L" --output outputs/my_ablation \
    --attempts 12 --leave-one-out --workers 4
```

--holdout 接受完整源 episode 名称列表，同时排除相应场景和技能。--leave-one-out 只用于对照实验，每次仍可使用被留出场景的几何数据。校准与动作辅助重建可能存在共享信息。跨来源示范需要按所有来源和布局联合分组，不能将两个随机种子的合成数据视作独立训练集和测试集。

## 方法与边界

| 方法 | 处理方式 |
| --- | --- |
| B0 | 在新环境原样下发源反馈序列 |
| B1 | 复用 simgen.generate 的时间节点平移和逆运动学 |
| B2 | 以果实和杯子为参考迁移 TCP 位姿，使用阻尼最小二乘、平滑位置和时间插值 |
| B3 | 增加多来源检索、刚性碰撞预查和 RRT-Connect 连接，运动规划的持果代理只在独立的运动学数据中使用 |
| B4 | 增加接近、重抓、拉脱延长、滑移减速和释放对准，执行中仅改变关节控制目标 |
| B5 | 在 B4 上拟合接近段的笛卡尔动态运动基元，跟踪动态目标 |

参考 [MimicGen](https://arxiv.org/abs/2310.17596) 的物体相关分段、[SkillMimicGen](https://arxiv.org/abs/2410.18907) 的自由空间连接、[MinInter](https://arxiv.org/abs/2606.24078) 的短连接检索思路及 [DynaMimicGen](https://arxiv.org/abs/2511.16223) 的动态适应。针对本项目的弹性果梗，接触前补偿目标相对于源果实的额外下沉，抓取后冻结接近修正。当前果梗初始方向固定向上，采样绕竖轴的抓取朝向，未从视频估计果实完整三维姿态。真实时间戳决定开度候选，抓稳、拉脱、双指离开和入杯来自物理回放。首个抓稳前一秒及开爪标记前 0.1 秒是分段标注的近似边界。

L0 使用原始布局。L1 在桌面上分别平移盆、杯各轴最多 15 mm。L2 放宽至 35 mm，并将目标果实各轴扰动最多 6 mm。L3 还会改变叶片和果实数量。扰动同时作用于自由空间速度、接近路点、抓取偏航、拉动路点、搬运高度及释放高度。L4 为单独的参数敏感性诊断，使用显式指定的滑动摩擦、夹指增益、果梗阻尼和拉脱位移倍率，不能将这些假设值解释为实测参数。现有摩擦标定未通过可辨识性验证。

B3–B5 可追加 --splice。已抓稳且拉脱后，检查两条源轨迹的持果位置、夹爪开度、姿态、关节速度和碰撞，再使用一秒五次平滑过渡。不匹配时保留同源轨迹。--partial-grasps 强制从已验证的局部采摘片段开始，接上完整示范的搬运阶段，不兼容则拒绝本次尝试。所有拼接路径均重新执行物理验收。

已生成的批次应作为冻结产物使用。工具版本和验收代码会进入续跑指纹。新实验请使用新目录，以免与旧批次混写。使用 [安装包](outputs/demo_wheel/simgen-0.1.0-py3-none-any.whl) 时仍需提供场景、技能库和本机可用的 MuJoCo 渲染环境。

## 数据验收和读取

场景初始穿透不得超过 0.5 mm，静置 0.5 秒后每颗果实漂移须小于 15 mm。动作不得越界，相邻控制周期关节角和开度跳变不得超过 0.045 rad 和 12 mm。禁止机器人与桌面、墙、盆或杯发生超过 0.5 mm 的穿透。允许触碰柔性叶片。按已有状态机检查双指持续夹持、果梗断开和稳定入杯。搬运时果心离 TCP 超过 60 mm 或连续四个控制周期完全失去接触即拒绝。误摘、释放前没有稳定夹持、短暂入杯和只在运动学回放中成功的候选均不能发布。

独立动作重放要求位置与速度最大绝对误差不超过 1e-6，约束状态相同，事件偏差不超过一个控制周期。将每个阶段重采样为 32 个点。果、盆、杯中心变化都小于 5 mm 且相对 TCP 位置、旋转、开度均方根差异分别低于 5 mm、3°、2 mm 时判为重复，优先保留微扰通过次数更多、修正比例更低、持果更靠近 TCP 的样本。

默认在目标果实 XYZ 和杯子 XY 各轴 ±2 mm 的位置扰动下固定动作重放五次。至少五次且通过率达到 80% 标为 Gold，其余通过基础验收的标为 Silver。微扰布局无效也计入未通过。未复测的 Silver 不能推断鲁棒性。--settle-steps 默认 0，正值表示首次成功后继续执行指定数量的剩余动作，最多到原动作末尾。只延长观察的诊断单独记录。

仅从 manifest.json 读取发布目录。attempts.jsonl 保存尝试历史，替换掉的重复样本位于 superseded。每条目录有独立 scene、metadata.json 和 demo.hdf5，后者标记为 simgen_demo_v1 和 synthetic。时间单位为秒，角度为弧度，长度为米，四元数为 wxyz。

```python
import json
from pathlib import Path
import h5py

root = Path("outputs/synthetic_v1")
episode = root / json.loads((root / "manifest.json").read_text())[0]
with h5py.File(episode / "demo.hdf5") as f:
    actions = f["actions"][:]                     # T × 7，六关节目标和完整夹爪开度
    qpos = f["states/qpos"][:]                    # T+1，包含初始状态
    phase = f["annotations/phase"][:]             # T，0–5
    sources = f["annotations/source_episode"].asstr()[:]  # 每阶段一个 ID
    metadata = json.loads(f.attrs["metadata"])
    if "obs/wrist_rgb" in f:
        image = f["obs/wrist_rgb"][0]
        state_index = f["camera_indices"][0]
```

obs 还包括关节角、速度、夹爪开度和 TCP。privileged 保存果实位姿、杯位、双指法向力、果梗约束力、滑移及任务事件。annotations/correction_mask 标记在线修正，离线规划和迁移属于参考动作。源事件和任务事件使用状态索引，动作 i 将状态 i 推到 i+1。腕部图像以 30 Hz 从最近状态渲染，每帧有独立时间戳和状态索引。预览视频中的文字不进入 RGB。

```bash
# 渲染全部，约每条 200–300 MB。可追加 --limit 5 或 --episode episode_000000
python -m simgen.demogen.report --root "$O" --render --workers 2

# 同一物理轨迹的额外光照、桌面、背景和腕部相机微扰，保存到 appearance_1
python -m simgen.demogen.report --root "$O" --render --appearance 1 --limit 1
```

报告为可离线打开的 HTML。筛选质量、难度、来源后点击事件可跳转到视频时刻。安装支持 libx264 的 ffmpeg 时自动转为 H.264，其他环境保留 OpenCV 的 MP4V 视频。
