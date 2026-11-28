# 一代训练环境的本地加速验证

本目录基于 bpblakely/sts_lightspeed，上游提交为 `482b3ef29c93746ada7d6fd0fd16885d7cc30b1f`。
游戏规则、原生环境、OpenMP 向量环境和 Python 绑定来自上游。本次新增本机构建脚本及 Python 检查与基准脚本。
pybind11 从上游锁定的 2.7.1 更新到 2.13.6，以适配本机 Python 3.12。
JSON 子模块保持上游提交 `0b345b20c888f7dc8888485768e4bf9a6be29de0`。

## 数据路径

原生 `VecEnv` 在 C++ 内推进多局，生成批量观测和合法动作掩码。
Python 一次提交整批动作，C++ 通过 OpenMP 并行执行，结束的槽位自动开新局。
`final_obs` 保存重置前的终局观测，`terminated` 与 `truncated` 区分自然终局和步数截断。
后续接 PPO 时，自举计算应使用这些字段。

## 历史本地构建记录

以下命令记录合并前工作目录的验证过程。当前仓库的构建与复跑命令请以根目录 README 为准。

## Windows 构建

首次准备时获取 pybind11 的兼容版本。

```sh
git -C pybind11 fetch origin tag v2.13.6
git -C pybind11 checkout v2.13.6
```

本机已安装 Visual Studio 2022 C++ 工具链。默认 CMake/MSBuild 检查出现停顿，
Ninja 配置的调试信息编译报 C1902。本次使用不生成调试数据库的直接 Release 编译完成验证。

在 x64 Visual Studio Developer Command Prompt 中执行以下命令。

```bat
python tools/build_msvc.py
python tools/local_benchmark.py --seconds 5
build\direct\sts_env_check.exe check 100 0 IRONCLAD
build\direct\sts_env_check.exe check 50 20 IRONCLAD
build\direct\sts_env_check.exe control 10 IRONCLAD
build\direct\sts_env_check.exe bench 1 3 0 IRONCLAD
build\direct\sts_env_check.exe bench 8 3 0 IRONCLAD
```

`control` 主动植入隐藏信息泄漏，输出 `caught` 表示检测有效。
本次 A0 100 局、A20 50 局检查通过，两种负向对照均被检出。
检查覆盖重复执行、槽位复用、8 线程一致性、复制及隐藏状态扰动。
这些检查衡量模拟器内部性质，实机对拍需要另外执行。

基准结果写入 `build/python_benchmark.json`，包含配置、终局数量、截断数量和非法动作数量。
测试包含 Python 随机合法动作选择、观测、掩码及自动重置。关闭轨迹详细记录，未接神经网络。
短窗口随机策略的对局分布与实际训练存在差异。

2026-11-28 本机 Windows 11、16 逻辑处理器、Python 3.12.7 的 5 秒采样窗口结果如下。

| 环境数 | 线程数 | 每秒决策数 |
|---|---|---|
| 1 | 1 | 37,253 |
| 64 | 1 | 190,985 |
| 256 | 4 | 489,158 |
| 256 | 8 | 596,666 |

四组均为零非法动作。64 环境组有一局到达 2000 步上限并正确截断。
原生 C++ 的另一轮 3 秒测试约为单线程 382,622 步/秒、8 线程 2,112,264 步/秒。
两种基准均未计入神经网络推理。

## 远程服务器

服务器按 Python 环境重新编译扩展。Linux 可使用仓库原有 CMake 配置。
需要 C++17 编译器、CMake、OpenMP、Python 开发头文件及 NumPy。

```sh
python tools/build_env.py --jobs 8
python tools/local_benchmark.py --seconds 5
./build/sts_env_check check 100 0 IRONCLAD
```

Linux 构建尚未在本轮验证。仓库源码、依赖提交和测试命令应随实验一起记录。

## 原版展示

模型训练后可以在原版 Java 游戏中部署。模型读取原版状态转换出的观测，
再由动作适配器通过 CommunicationMod 提交指令。
模拟器动作下标必须转换成牌、目标、奖励选项等实际语义，逐步核对状态与候选。
实机调用速度决定展示速度，训练环境的吞吐不限制播放速度。

上游另有配套项目 https://github.com/bpblakely/sts-lightspeed-toolkit 提供实机播放和对拍工具。
本轮已验证 Java 接口和 C++ 后端各自运行，统一观测适配及跨后端回放仍待实现。
公开仓库可沿用上游 MIT 授权并保留版权与许可证。开发目录里的游戏 JAR、个人存档和模组副本应单独存放。
