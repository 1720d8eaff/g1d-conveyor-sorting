# 立柱：从机械最低点定位到指定厘米数

这是一条独立的立柱操作入口。它复用 `../onboard/height/g1d_height_control.reference.cpp` 的 Unitree 反馈 PD 控制，不修改前任机械臂抓取代码，不发送 ARM，也不自动修改桌面几何。

## 第一次使用／机器人重启后

1. 确保机械臂已 DISARM、机器人处于 ai 模式，手里没有悬空物体，立柱运动范围畅通。
2. 使用遥控器把立柱降到**机械最低位置**，等待静止。
3. 在笔记本执行：

   ```bash
   cd /home/user/G1D_Grasp_Project
   ./tracks/predecessor_anygrasp/column-height zero-bottom
   ```

4. 提示出现后输入 `BOTTOM`，记录当前位置的反馈值作为机械零位。

SDK 现有接口没有本模块可用的底部限位／自动回零完成信号。程序不自动向下顶住机械限位；它依赖操作者确实将立柱放在最低处。`zero-bottom` 只读取反馈、保存零位，不发送升降命令，也不会沿用之前约 2 cm 的估算零点。机器人启动标识改变后要求重新记录，避免跨重启使用未经验证的反馈零点。

## 日常定位：打开后输入一个数字

```bash
cd /home/user/G1D_Grasp_Project
./tracks/predecessor_anygrasp/column-height
```

输入 `15` 并回车，定位到机械最低点上方 15 cm；输入 `10` 定位到上方 10 cm；输入 `0` 返回记录的机械零位。**这是相对最低点的绝对目标，不是从当前位置再升这么多。** 比如已在 15 cm，再输入 15 不会升到 30 cm；从 15 输入 10 会下降。

也可以直接给数字（此命令会立即进行定位）：

```bash
./tracks/predecessor_anygrasp/column-height 15
```

只读查看：

```bash
./tracks/predecessor_anygrasp/column-height status
```

若 SSH 需要密码，在自己的终端输入机器人密码即可。此入口复用已有 SSH 主连接，连接失效时可按正常 SSH 登录。

## 停止与结果

- Ctrl+C 请求原反馈控制器发送 `HeightAdjust(0)` 并退出；断开 SSH 时包装器同样尝试停止。通信异常时以现场急停为准，不将软件请求当成实物已停。
- 反馈超时、SDK 返回失败、定位超时均结束本次，不自动重试。
- 原控制器即使失败也可能返回退出码 0，包装器还检查明确的到位输出、停止警告和新鲜位置反馈；不以退出码独自判成功。
- 成功要求原控制器到达其 1 mm 反馈容差并稳定，退出后再读反馈验证。**这不是绝对毫米级标定精度声明。**
- 机械臂仍有 LowCmd 发布或未确认 ai 时拒绝升降；模块本身不接管／切换机械臂模式。
- 机器人上的 `state/mechanical-bottom.json` 保存零位；`runs/<时间>/` 保存控制日志与结果。不要拷贝其他机器的零位文件。

## 范围与场景

`settings.json` 默认允许 **0～15 cm**，这是本次已有现场验证的范围，不宣称机械行程只有 15 cm。更大的范围须按机器人实际规格和现场空间核实后修改机器人上的 `max_height_cm`；`timeout_sec` 默认 20 秒。网络接口默认 `eth0`。

当前前任双桌场景按约 15 cm 工位配置。改变立柱高度后，桌面相对躯干的高度也会变；在其他高度抓取前应同步场景，不能直接重用旧轨迹。本工具不更改现场几何的 `verified` 状态。

## 文件和部署

| 文件 | 作用 |
|---|---|
| `height.py` | 终端交互、机械零位、反馈读取、调用原控制器及结果记录 |
| `run` | 板端入口，加载已有 Foxy / DDS / SDK 环境 |
| `build.sh` | 用现有 SDK 编译原反馈控制源文件，不安装依赖 |
| `settings.json` | 网卡、允许高度范围和超时 |
| `bin/` | 本机架构编译产物，不提交 |
| `state/` | 当前机器人／当前开机的机械零位，不提交 |
| `runs/` | 本模块运行记录，不提交 |

笔记本入口位于 `../../column-height`，通过 SSH 调用机器人端的 `column_height/run`。

机器人上独立构建、使用：

```bash
cd /home/unitree/G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/column_height
./build.sh
./run status
./run zero-bottom
./run
```

只需构建一次；四个抓取服务不必全部启动。模块仍需要现有专用 ROS 环境、Unitree SDK、机器人网络和实时立柱反馈。新版板端打包清单包含本模块源码，排除零位、日志与二进制。

模式查询由 `mode_probe.py` 在独立子进程中只读执行，避免与反馈读取进程中的 ROS CycloneDDS 域配置冲突。检查失败或超时不会启动升降。
