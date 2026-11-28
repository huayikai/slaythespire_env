# 杀戮尖塔一代强化学习环境

基于 bpblakely 的 sts_lightspeed 和 sts-lightspeed-toolkit，提供 C++ 高速模拟、Python 批量环境与原版游戏逐步对拍。
适合作为策略网络和 PPO 迁移的环境基础。来源、版本及本地改动见 [THIRD_PARTY.md](THIRD_PARTY.md) 和 [SOURCES.json](SOURCES.json)。

## 目录

| 路径 | 内容 |
|---|---|
| sim/ | C++ 规则、环境、Python 绑定及固定版本的构建依赖 |
| bindings/sts_rl/ | 批量环境、Gymnasium 适配、奖励、统计及对局归档 |
| oracle/、verify/ | 原版游戏启动、记录、命令转换与逐步对拍 |
| scripts/ | 构建、自检、基准与本地轨迹诊断 |
| examples/ | 随机策略及自定义奖励示例 |
| docs/ | 上游说明和本地验证记录 |

## Linux 服务器安装和验证

需要 C++17 编译器、CMake 3.19+、OpenMP、Python 开发头文件及 Python 3.10 至 3.12。
Ubuntu/Debian 可先安装系统依赖，已有这些工具时可直接创建 Python 环境。

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake python3-dev python3-venv

git clone https://github.com/huayikai/slaythespire_env.git
cd slaythespire_env
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/build.py --jobs 8
python scripts/verify.py
python scripts/benchmark.py --seconds 5
```

构建脚本在当前 Python 环境注册 sts_rl 和 verify 包，扩展及原生程序写入 build/core/Release/。
依赖源码已随仓库提供，普通 git clone 即可构建。
更换 Python 主次版本后，需要重新构建扩展。

自检成功时五项输出均为 PASS，退出码为 0，build/validation/summary.json 中 passed 为 true。
它检查 A0/A20 的确定性、复制、线程及槽位一致性，隐藏信息泄漏负向对照，
Python 批量与单环境一致性，以及四条轨迹的动作到游戏命令转换。
负向对照会主动植入泄漏，其日志里的 FAIL 与 caught 表示检测器成功发现了测试故障。
基准报告位于 build/python_benchmark.json，包含观测、掩码、随机合法动作和自动重置的耗时。

上述自检在 C++ 环境内运行。验证与原版的一致性需执行后面的实机流程。
已在 Windows 11、Python 3.12.7、Visual Studio 2022 验证集成包，Linux 命令尚待服务器实测。

## Windows 本地构建

在 x64 Visual Studio Developer Command Prompt 中创建并激活 Python 环境，安装 requirements.txt 后执行。

```bat
python scripts/build.py --direct-msvc
python scripts/verify.py
python scripts/benchmark.py --seconds 5
```

也可使用标准 CMake 构建 `python scripts/build.py`。本机 CMake 调试数据库检测遇到 C1902，
本轮用直接 MSVC Release 编译完成验证。

## 训练程序接入示例

```python
import numpy as np
from sts_rl import StsVecEnv
from sts_rl.vec import random_actions

env = StsVecEnv(n=64, ascension=0, threads=4, max_steps=2000, characters="ironclad")
obs, info = env.reset(seed=42)
rng = np.random.default_rng(42)
for _ in range(100):
    actions = random_actions(info["mask"], rng)
    obs, reward, terminated, truncated, info = env.step(actions)
```

策略应依据动作掩码采样。自动重置后的 obs 属于下一局，终局观测通过 info["final_obs"] 获取。
计算价值自举时要区分 terminated 和 truncated。模型推理速度需在接入网络后单独测量。
环境包含四角色的实现，本地实机对拍目前只覆盖铁甲战士。

## 本地原版游戏对拍

准备 Windows 原版 V2.3.4，以及 ModTheSpire、BaseMod。复制 sts.config.example.json 为 sts.config.json，
填入自己的 Steam 游戏路径、创意工坊路径及独立 truth_dir。游戏与模组版本会按 TARGET.json 校验。
truth_dir 请放在仓库外。启动流程使用自己的游戏副本和测试档，通信配置路径应避免空格。

```sh
python scripts/setup_game.py
python -m verify.env_replay --test 2
python -m verify.playback runs/env_replay/test/a0_000.cm.json --instance 0
python -m verify.playback runs/env_replay/test/a0_001.cm.json --instance 0
python -m verify.playback runs/env_replay/test/a20_000.cm.json --instance 0
python -m verify.playback runs/env_replay/test/a20_001.cm.json --instance 0
python scripts/check_local_traces.py
```

playback 输出 exact 表示该轨迹在比较的字段上全部一致。诊断输出 runs/local_correctness.json，
分别记录状态、出牌可用性和严格随机数比较结果，保留首次分歧及未覆盖领域。
原始实机轨迹保存在 runs/playback/，可离线重复检查。
此实机启动工具目前依赖 Windows，Linux 服务器可进行模拟器训练和自检。

## 当前验证边界

此前本地四局铁甲战士 A0/A20，共 322 个状态比对点和 855 次单牌出牌/结束回合可用性检查，差异为 0。
四局均止于第一幕。完整牌与目标组合、状态效果及计数器、敌人意图、全部观测列、Boss 和后续各幕仍需扩展覆盖。
严格随机数比较存在遗物流计数及战斗外敌人随机数状态差异，详情见 [本地验证记录](docs/LOCAL_CORRECTNESS.md)。
上游还记录了一个未公开轨迹的静默猎手差异案例。A1 至 A19 的上游验证程度低于 A0/A20。
当前结果支持已测轨迹一致，完整环境仍需持续对拍和回归。

## 本地性能参考

随机合法策略、5 秒窗口，包含 Python 动作选择，未计神经网络推理，关闭详细轨迹记录。

| 环境数 | CPU 线程数 | 每秒决策数 |
|---|---|---|
| 1 | 1 | 约 3.73 万 |
| 64 | 1 | 约 19.1 万 |
| 256 | 4 | 约 48.9 万 |
| 256 | 8 | 约 59.7 万 |

这些结果来自合并前相同 C++ 核心的本机构建。服务器请重新运行 benchmark.py，保留报告作为实验记录。
