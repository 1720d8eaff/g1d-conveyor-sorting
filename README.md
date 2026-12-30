# G1-D 传送带移动抓取与分拣

宇树 G1-D 用左臂和 RH56H1 灵巧手，从运动的传送带上抓起黄、绿方块，按颜色放到对应分区，再回到预备姿态。仓库包含视觉定位、移动抓取、避障搬运、板端控制和 MuJoCo 接触仿真。

![仿真中黄色方块释放后的画面](docs/yellow_release.jpg)

## 流程

```mermaid
flowchart LR
  A[RGB-D 定位方块<br/>识别颜色] --> B[按带速预测位置<br/>转腰跟随，等待入区]
  B --> C[从上方追上方块<br/>高位随动 1 秒]
  C --> D[随带下降并闭手<br/>抬升 5 cm]
  D --> E[腰部与左臂避障搬运]
  E --> F[在同色分区上方张手]
  F --> G[空载返回预备姿态]
```

- **定位**：从同一帧深度和颜色中拟合方块顶面与带面，得到几何中心。连续 3 次有效且跨度不少于 0.35 秒才锁定目标。
- **预测**：带速和方向由操作者填写；视觉测速稳定且与填写值相差不超过 25% 时，改用视觉测速。锁定后按匀速外推，手遮挡相机也不影响本轮目标。
- **入区**：独立进程搜索未来 30 秒内可以抓取的位置，每个位置都检查完整路径，再决定何时起手。
- **抓取**：手先到方块上方 8 cm 处同向随动 1 秒，再边跟随边下降。横向误差、高度和对齐时间都满足后才闭手。
- **搬运**：腰部 1 个自由度加左臂 7 个自由度一起规划，保持抬升高度到达分区上方；放手前按关节反馈确认方块投影落在分区内。
- **返回**：张手并保持 2 秒，确认手已张开后空载返回，为下一轮做准备。

策略的参数和判断条件见 [docs/METHOD.md](docs/METHOD.md)。

## 目录

| 目录 | 内容 |
| --- | --- |
| `g1_move/src/g1_move/` | 定位、预测抓取、分拣搬运、规划、仿真和网页控制台 |
| `g1_move/tools/` | 真机与仿真入口、离线回放工具 |
| `g1_move/tests/` | 离线测试，不连接机器人 |
| `G1D_Grasp_Project/` | 板端 500 Hz 控制后端、灵巧手驱动、ROS 2 接口、AnyGrasp 与 GraspNet 适配 |
| `Documents/MuJoCo/` | G1-D 的 MuJoCo 场景 |

主要代码：

| 功能 | 文件（`g1_move/src/g1_move/`） |
| --- | --- |
| 方块几何定位 | `conveyor_cube_localization.py`、`conveyor_vision.py` |
| 移动抓取策略 | `conveyor_predictive_grasp.py`、`conveyor_dynamic_grasp.py` |
| 入区搜索 | `conveyor_entry_window.py`、`conveyor_entry_process.py` |
| 分拣搬运与返回 | `conveyor_sorting_hardware.py`、`conveyor_sorting_motion.py`、`conveyor_sorting_return.py` |
| 接触仿真 | `rh56h1_physics.py`、`conveyor_contact_scene.py` |

## 运行仿真

需要 Linux x86_64 和 Python 3.10。

```bash
bash setup.sh
bash start-simulation.sh --sorting     # 黄绿分拣，http://127.0.0.1:8776/simulation
bash start-simulation.sh               # 只抓取，http://127.0.0.1:8774/simulation
```

运行测试：

```bash
cd g1_move && PYTHONPATH=src ../.venv-offline/bin/python -m pytest -q
```

有一部分用例依赖没有收录的文件、原 CAD，或者没有跟上最新代码，会标为预期失败。名单和原因见 [known_failures.txt](g1_move/tests/known_failures.txt)。

### 手部模型

RH56H1 的厂家 CAD 没有公开分发许可，仓库里的手部网格是用包围盒生成的**占位模型**（`tools/make_placeholder_hand.py`）。仿真可以启动并查看流程，但手指外形不准，方块会从手里滑落，不能用来判断抓取是否成功。有 CAD 时，把 `g1_move/models/conveyor_rh56h1/solid_*.stl`、`g1_move/models/meshes/` 和 `Documents/MuJoCo/models/` 下的 `rh56h1_left.stl`、`rh56h1_right.stl` 换成原零件即可。

## 真机

真机入口是 `g1_move/tools/run_conveyor_hardware_preview.py`，还需要：

- ROS 2 Humble（笔记本）与 Foxy（板端）、Unitree SDK2、CycloneDDS、RealSense D435I；
- cuRobo V2 和 NVIDIA GPU，由 `g1_move/tools/install.sh` 安装；
- AnyGrasp 的官方 SDK、权重和授权，仓库不包含。

配置里的地址、相机标定、桌面位置和立柱高度属于原工位，换机器后必须重新登记。先只读检查状态和停止按钮，再由现场人员启动动作。板端部署见 [G1D_Grasp_Project/docs/BOARD_DEPLOYMENT.md](G1D_Grasp_Project/docs/BOARD_DEPLOYMENT.md)。

## 验证情况

- **真机**：2026 年 11 月在现场跑通了移动抓取、搬运和张手放置。真机抓取 20 次，成功 17 次（85%）。
- **仿真**：用原 CAD 手模型回放一次搬运与释放，方块落点距分区中心黄色 6.59 mm、绿色 3.67 mm，整块都在 8 cm 见方的分区内。

## 来源

代码整理自 2026-11-23 的换机部署包，去掉了内部现场记录、个人路径、设备序列号和没有分发许可的文件。G1-D 模型来自 Unitree 开源资料，许可见 [g1_move/models/LICENSE.unitree_ros](g1_move/models/LICENSE.unitree_ros)；`g1_move/config/examples/grasp_evaluation/` 中的公开样例来自 GraspGenX，许可在同一目录。
