# 从 0 训练你的第一个强化学习模型：PyTorch → Isaac Lab

> **适合对象**：会写 PyTorch（懂 `nn.Module`、反向传播、优化器），但没有接触过强化学习的同学。
> **学习目标**：学完后你能 ① 说清楚强化学习的核心概念，并能推导策略梯度；② 亲手用 PyTorch 写出 REINFORCE 和 PPO 并训练成功；③ 在 Isaac Lab 里用 GPU 并行仿真训练机器人，并能读懂、修改、新建任务配置；④ 写出**有完整类型注释、通过 ruff 与 basedpyright 检查**的工程化 RL 代码。
> **预计用时**：10–12 小时（建议分 4 次课：第 1–3 章 / 第 4–5 章 / 第 6–8 章 / 第 9–10 章）。

---

## 目录

- [第 0 章 学习路线图](#第-0-章-学习路线图)
- [第 1 章 环境准备与代码规范](#第-1-章-环境准备与代码规范)
- [第 2 章 强化学习的基本概念](#第-2-章-强化学习的基本概念)
- [第 3 章 第一个算法：REINFORCE](#第-3-章-第一个算法reinforce)
- [第 4 章 Actor-Critic 与优势函数](#第-4-章-actor-critic-与优势函数)
- [第 5 章 从零实现 PPO](#第-5-章-从零实现-ppo)
- [第 6 章 进入 Isaac Lab：第一次并行训练](#第-6-章-进入-isaac-lab第一次并行训练)
- [第 7 章 读懂 Isaac Lab 的任务配置](#第-7-章-读懂-isaac-lab-的任务配置)
- [第 8 章 动手实验：改奖励，看行为变化](#第-8-章-动手实验改奖励看行为变化)
- [第 9 章 进阶：让四足机器人学会走路](#第-9-章-进阶让四足机器人学会走路)
- [第 10 章 把你自己的 PPO 接入 Isaac Lab（挑战）](#第-10-章-把你自己的-ppo-接入-isaac-lab挑战)
- [第 11 章 常见问题排查](#第-11-章-常见问题排查)
- [第 12 章 练习与作业](#第-12-章-练习与作业)
- [附录 术语表、代码清单与参考资料](#附录-术语表代码清单与参考资料)

---

## 第 0 章 学习路线图

很多教程一上来就是 Isaac Lab 的几千行配置，学生看完只会"跑命令"，不懂原理。本教程反过来：

```
第 2–5 章：在 CartPole 上，用纯 PyTorch 把 RL 算法亲手写一遍（笔记本 CPU 就能跑）
        ↓  理解了"算法在干什么"
第 6–9 章：到 Isaac Lab，看同样的 PPO 如何在 GPU 上同时训练几千个机器人
        ↓  理解了"为什么要并行、任务怎么定义"
第 10 章：把自己写的 PPO 接进 Isaac Lab（选做）
```

**核心心法**：算法是通用的，任务由"观测、动作、奖励"定义。第 5 章写出的 PPO，和第 6 章 Isaac Lab 里跑的 PPO，本质是同一个东西。

### 0.1 知识前置检查

| 你应该会 | 自测 |
|---|---|
| 写 `nn.Module`，用 `loss.backward()` + `optimizer.step()` | 能手写一个 MLP 分类器 |
| 理解张量形状、`torch.no_grad()` | 知道 `(B, D)` 和 `(D,)` 的区别；知道 `x.squeeze(-1)` 做了什么 |
| 基础概率 | 知道什么是分布、期望、对数概率；知道 $\nabla \log f = \nabla f / f$ |
| Python 类型注释 | 看得懂 `def f(x: int) -> list[float]:`、`X \| None`、`dataclass` |

### 0.2 本教程的代码约定

所有代码都是**可以直接运行的完整文件**（不是片段），并且满足：

1. **完整的类型注释**：每个函数的参数和返回值、每个类属性都写了类型。
2. **通过 `ruff check`（打开全部规则）和 `ruff format`**。
3. **通过 `basedpyright`（默认的 `recommended` 模式）0 error、0 warning**。
4. 超参数集中在一个 `@dataclass(frozen=True)` 里，不用散落的全局变量。
5. 每个脚本都有 `main()` 和 `if __name__ == "__main__":`，可以被其他文件安全地 `import`。

为什么在 RL 教程里强调这些？因为 RL 代码的 bug **不会报错，只会让曲线不涨**。张量形状写错、把 `terminated` 和 `truncated` 搞混、忘了 `no_grad`……这些都不会让程序崩溃。类型注释 + 静态检查能在运行之前帮你排除一大类低级错误，把精力留给真正难的部分。

---

## 第 1 章 环境准备与代码规范

### 1.1 Part A：纯 PyTorch 环境（第 2–5 章，所有同学必须）

新建一个项目目录 `rl_tutorial/`，后面第 2–5 章、第 10 章的所有文件都放在这里。

**方式一：conda + pip**

```bash
conda create -n rl python=3.10 -y
conda activate rl
pip install torch numpy matplotlib "gymnasium[classic-control]" tensorboard typing-extensions
pip install ruff basedpyright pytest      # 开发工具
```

**方式二：uv（更快，推荐）**

```bash
cd rl_tutorial
uv venv -p 3.10
source .venv/bin/activate
uv pip install torch numpy matplotlib "gymnasium[classic-control]" tensorboard typing-extensions
uv pip install ruff basedpyright pytest
```

> 只有 CPU 的同学：第 2–5 章完全不需要 GPU。若 `pip install torch` 下载很慢，可以用 CPU 版：
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`

验证安装：

```bash
python -c "import torch, gymnasium; print(torch.__version__, gymnasium.__version__)"
ruff --version
basedpyright --version
```

### 1.2 项目配置：`pyproject.toml`

在 `rl_tutorial/` 下新建 `pyproject.toml`。它同时告诉 ruff 和 basedpyright 该怎么检查我们的代码：

```toml
[project]
name = "rl-tutorial"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.4",
    "numpy>=1.26",
    "matplotlib>=3.8",
    "gymnasium[classic-control]>=1.0",
    "tensorboard>=2.16",
    "typing-extensions>=4.12",
]

[dependency-groups]
dev = ["ruff>=0.8", "basedpyright>=1.20", "pytest>=8"]

# ---------------- ruff ----------------
[tool.ruff]
target-version = "py310"
line-length = 100

[tool.ruff.lint]
select = ["ALL"]          # 打开全部规则，再按需关闭
ignore = [
    "COM812",  # 与 ruff format 冲突（官方建议关闭）
    "T201",    # 教程脚本需要 print 输出训练进度
    "INP001",  # 教程脚本放在普通目录里，不是 Python 包
    "CPY001",  # 教学代码不需要版权声明头
    "D400",    # 中文 docstring 以"。"结尾，D400/D415 只认英文标点
    "D415",
]
# 中文注释里的全角标点与希腊字母不是"易混淆字符"
allowed-confusables = ["，", "：", "（", "）", "；", "！", "？", "γ", "×", "∑", "∈", "−"]

[tool.ruff.lint.per-file-ignores]
# Isaac Lab 脚本必须先启动仿真应用、再 import isaaclab 模块，所以 import 不能都放在文件顶部
"*isaac*.py" = ["E402"]
# 测试里用 assert 是 pytest 的标准写法
"test_*.py" = ["S101"]

[tool.ruff.lint.pydocstyle]
convention = "google"

[tool.ruff.format]
quote-style = "double"

# ---------------- basedpyright ----------------
[tool.basedpyright]
pythonVersion = "3.10"
typeCheckingMode = "recommended"   # basedpyright 的默认模式，几乎打开了全部检查
# 下面两条检查的是"第三方库自身没写全类型注释"的问题，而不是我们代码的问题：
#   PyTorch 的 Tensor.backward()、Optimizer.step()、SummaryWriter.add_scalar() 等
#   参数没有注释，会被报成 "partially unknown"。关掉它们之后，
#   我们自己写的函数参数、返回值、变量仍然被要求有完整、精确的类型。
reportUnknownMemberType = false
reportUnusedCallResult = false
```

逐项解释：

| 配置 | 含义 | 为什么这样设 |
|---|---|---|
| `select = ["ALL"]` | 打开 ruff 的**全部**规则（800+ 条） | 最严格的起点；不需要的再逐条关掉，而且每条都写明理由 |
| `COM812` | 多行结构末尾必须加逗号 | 与 `ruff format` 冲突，官方建议关闭 |
| `T201` | 禁止 `print` | 教学脚本需要打印训练进度 |
| `INP001` | 目录里必须有 `__init__.py` | 我们是脚本目录，不是可安装的包 |
| `CPY001` | 文件头必须有版权声明 | 教学代码不需要 |
| `D400` / `D415` | docstring 首行必须以英文 `.` 结尾 | 中文以"。"结尾，这两条规则不认 |
| `allowed-confusables` | 允许的"易混淆字符" | 中文全角标点 `，：（）` 和 `γ`、`×` 会被 RUF001–003 误报 |
| `per-file-ignores` | 对特定文件关闭某些规则 | Isaac Lab 脚本必须先启动仿真再 import（E402）；测试里用 `assert`（S101） |
| `convention = "google"` | docstring 采用 Google 风格（`Args:` / `Returns:`） | 最常见的风格之一 |
| `typeCheckingMode = "recommended"` | basedpyright 的默认模式 | 几乎打开全部检查，包括"禁止 `Any`"（`reportAny`） |
| `reportUnknownMemberType = false` | 不报"第三方库成员类型未知" | PyTorch 的 `Tensor.backward()`、`Optimizer.step()` 等参数没写注释，这是库的问题，不是我们的 |
| `reportUnusedCallResult = false` | 不要求把每个返回值都赋给 `_` | 否则 `loss.backward()` 要写成 `_ = loss.backward()`，可读性太差 |

日常使用的四条命令：

```bash
ruff format .            # 自动格式化（相当于 black + isort）
ruff check .             # 静态检查
ruff check --fix .       # 自动修复能修的问题
basedpyright             # 类型检查（自动读取 pyproject.toml）
```

> **VS Code / Cursor 用户**：安装 *Ruff* 和 *BasedPyright* 两个扩展（并禁用自带的 Pylance，避免重复报错），保存文件时就会自动格式化、实时提示类型错误。

### 1.3 公共模块 `common.py`：为什么需要一个"带类型的 MLP"

先看一个类型检查器眼里的"坑"：

```python
net = nn.Sequential(nn.Linear(4, 2))
y = net(x)        # basedpyright: Type of "y" is Any   (reportAny)
```

PyTorch 把 `nn.Module.__call__` 声明成 `Callable[..., Any]`，所以**任何模型调用的返回值都是 `Any`**。`Any` 会像病毒一样传染：`y` 是 `Any`，`y.sum()` 也是 `Any`，后面整条计算链都失去了类型检查。

解决方法：写一个自己的 `MLP`，**重写 `__call__` 并给出精确签名**。运行时行为完全不变（仍然走 `nn.Module.__call__`，hooks 照常生效），只是告诉类型检查器"这个模块输入 `Tensor`、输出 `Tensor`"。

新建 `common.py`：

```python
"""全教程共用的小工具：CartPole 环境的类型别名、带精确类型的 MLP。

为什么要单独写一个 ``MLP``？
    PyTorch 把 ``nn.Module.__call__`` 声明成 ``Callable[..., Any]``，
    所以 ``model(x)`` 在类型检查器眼里返回的是 ``Any``，
    后面所有用到它的变量都会"失去类型"。这里给 ``MLP`` 补一个
    签名精确的 ``__call__``，下游代码拿到的就全是 ``Tensor`` 了。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypeAlias, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray
from torch import Tensor, nn
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Sequence

# CartPole 的观测是 4 维 float32 数组，动作是整数 0/1
CartPoleEnv: TypeAlias = gym.Env[NDArray[np.float32], int]

# 正交初始化的默认增益：适合 Tanh / ReLU 隐藏层
HIDDEN_GAIN: float = math.sqrt(2.0)


def make_cartpole(render_mode: str | None = None) -> CartPoleEnv:
    """创建一个 CartPole-v1 环境（最多 500 步后被截断）。"""
    env: CartPoleEnv = gym.make("CartPole-v1", render_mode=render_mode)
    return env


def cartpole_dims(env: CartPoleEnv) -> tuple[int, int]:
    """从环境的空间定义里读出 (观测维度, 动作个数)。"""
    obs_space = env.observation_space
    act_space = env.action_space
    if not isinstance(obs_space, spaces.Box) or not isinstance(act_space, spaces.Discrete):
        msg = "本函数只支持 Box 观测 + Discrete 动作的环境"
        raise TypeError(msg)
    num_actions = cast("np.int64", act_space.n)  # gymnasium 没有给 Discrete.n 标注类型
    return obs_space.shape[0], int(num_actions)


def layer_init(layer: nn.Linear, gain: float = HIDDEN_GAIN) -> nn.Linear:
    """正交初始化权重、偏置置零（PPO 常用的初始化方式）。"""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class MLP(nn.Module):
    """多层感知机：Linear → 激活 → ... → Linear（最后一层不加激活）。

    Args:
        in_dim: 输入维度。
        hidden_dims: 每个隐藏层的宽度，例如 ``(64, 64)``。
        out_dim: 输出维度。
        activation: 激活函数的类（注意传类本身，不是实例），默认 ``nn.Tanh``。
        out_gain: 最后一层的初始化增益。策略输出层常用 0.01（初始动作接近均匀/零均值），
            价值输出层常用 1.0。
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        activation: type[nn.Module] = nn.Tanh,
        out_gain: float = 1.0,
    ) -> None:
        """按 ``hidden_dims`` 逐层搭建网络。"""
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = in_dim
        for hidden_dim in hidden_dims:
            layers += [layer_init(nn.Linear(last_dim, hidden_dim)), activation()]
            last_dim = hidden_dim
        layers.append(layer_init(nn.Linear(last_dim, out_dim), gain=out_gain))
        self.layers: nn.Sequential = nn.Sequential(*layers)

    @override
    def forward(self, x: Tensor) -> Tensor:
        return cast("Tensor", self.layers(x))

    @override
    def __call__(self, x: Tensor) -> Tensor:
        # 只为了类型：行为与 nn.Module.__call__ 完全一致（hooks 等照常生效）
        return cast("Tensor", super().__call__(x))
```

几个值得注意的写法：

- **`CartPoleEnv: TypeAlias = gym.Env[NDArray[np.float32], int]`**：`gym.Env` 是泛型类，两个类型参数分别是观测类型和动作类型。写清楚之后，`env.step()` 返回的 `obs` 就是 `NDArray[np.float32]`，`env.action_space.sample()` 返回的就是 `int`。
- **`from __future__ import annotations`**：让所有注释变成"字符串"，运行时不求值。这样 `Sequence` 之类只在注释里用到的名字就可以放进 `if TYPE_CHECKING:` 块，减少运行时 import（ruff 的 `TC` 规则会提醒你这么做）。
- **`cast("np.int64", act_space.n)`**：gymnasium 没有给 `Discrete.n` 写类型注释，`cast` 是在告诉检查器"相信我，它是 `np.int64`"。`cast` 在运行时什么也不做，只是原样返回。
- **`layer_init`（正交初始化）**：PPO 实践中常用的初始化方式。策略输出层增益取 0.01，让初始策略接近均匀分布（充分探索）；价值输出层取 1.0。
- **抛异常的写法**：`msg = "..."; raise TypeError(msg)`，而不是 `raise TypeError("...")`。这是 ruff `EM101` 规则的要求：让 traceback 里不重复显示一长串字符串。

检查一下：

```bash
ruff check common.py && basedpyright common.py
# All checks passed!
# 0 errors, 0 warnings, 0 notes
```

### 1.4 Part B：Isaac Lab 环境（第 6–10 章）

**硬件要求**

- NVIDIA RTX 系列 GPU（需要支持 RTX 光线追踪的卡；本教程的 Cartpole 实验 8 GB 显存即可，四足机器人建议 12 GB 以上）
- Linux（Ubuntu 22.04 / 24.04 最稳）；Windows 也可以，但踩坑多一些
- 没有合适 GPU 的同学：第 2–5 章照常做，第 6 章之后跟着老师的演示看，或使用云 GPU

**安装**（版本变化较快，**请以官方文档为准**：<https://isaac-sim.github.io/IsaacLab/>）

典型流程：

1. 按官方文档安装对应版本的 Isaac Sim（pip 安装或二进制安装都可以）
2. 克隆 Isaac Lab 仓库并安装：

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install        # Windows 使用 isaaclab.bat --install
```

3. 验证安装（会弹出一个空仿真窗口）：

```bash
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py
```

> **提示**：第一次启动会编译 shader、下载资源，可能要等几分钟，别以为卡死了。
> **提示**：Isaac Lab、Isaac Sim、Python 三者的版本必须匹配，装之前先看官方的版本对应表。
> **提示**：`./isaaclab.sh -p xxx.py` 等价于"用 Isaac Lab 的 Python 解释器运行 xxx.py"。我们自己写的脚本也用这种方式运行。

**让类型检查器认识 Isaac Lab**：Isaac Lab 装在它自己的 Python 环境里。对第 7、10 章的脚本做类型检查时，要把 basedpyright 指向那个解释器：

```bash
# 在 IsaacLab 目录下查出解释器路径
./isaaclab.sh -p -c "import sys; print(sys.executable)"
# 然后在 rl_tutorial 目录下
basedpyright --pythonpath <上面打印出的路径> ch10_ppo_isaaclab.py
```

> Isaac Lab 自身的类型注释并不完整（例如 `env.scene["robot"]` 返回 `Any`），本教程在这些地方用 `cast(...)` 明确标出类型。不同版本的 Isaac Lab 签名可能略有差异，若出现个别 `reportUnknown*` 警告，以你本地的源码为准做调整。

### ✅ 本章检查点

- [ ] `python -c "import torch, gymnasium"` 不报错
- [ ] 建好 `pyproject.toml` 与 `common.py`，`ruff check . && basedpyright` 全部通过
- [ ] （有 GPU 的同学）`create_empty.py` 能弹出仿真窗口

---

## 第 2 章 强化学习的基本概念

### 2.1 一个循环，六个概念

```
        ┌──────────── 动作 a_t ────────────┐
        ▼                                  │
   ┌─────────┐                       ┌───────────┐
   │  环境   │ ── 观测 s_{t+1},  ───▶│  智能体    │
   │         │    奖励 r_{t+1}       │  (策略 π)  │
   └─────────┘                       └───────────┘
```

每一个时间步 $t$：智能体看到状态 $s_t$ → 按策略选出动作 $a_t$ → 环境转移到 $s_{t+1}$ 并给出奖励 $r_{t+1}$ → 循环。

| 概念 | 符号 | 含义 | CartPole 中的例子 |
|---|---|---|---|
| 状态/观测 | $s_t$ | 智能体看到的信息 | 4 个数：小车位置、小车速度、杆角度、杆角速度 |
| 动作 | $a_t$ | 智能体能做什么 | 0 = 向左推，1 = 向右推 |
| 奖励 | $r_t$ | 环境给的即时反馈 | 杆没倒，每步 +1 |
| 策略 | $\pi(a\|s)$ | 状态到动作**分布**的映射（神经网络） | 输入 4 维，输出 2 个动作的概率 |
| 回报 | $G_t$ | 未来累计奖励 | 杆从现在起还能撑多久 |
| 价值函数 | $V(s)$ | 从该状态出发，按当前策略期望能拿多少回报 | "这个姿势还能撑多久" |

> **记号说明**：不同教材对奖励下标的约定不同。本教程代码里 `rewards[t]` 表示"在 $s_t$ 执行 $a_t$ 之后拿到的奖励"，数学上写作 $r_t$ 或 $r_{t+1}$ 都有，意思相同。

### 2.2 马尔可夫决策过程（MDP）

强化学习问题在数学上被建模为一个 **MDP**，由五元组 $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ 定义：

| 符号 | 名称 | CartPole |
|---|---|---|
| $\mathcal{S}$ | 状态空间 | $\mathbb{R}^4$ |
| $\mathcal{A}$ | 动作空间 | $\{0, 1\}$ |
| $P(s'\|s,a)$ | 状态转移概率 | 由物理方程决定（这里是确定性的） |
| $R(s,a)$ | 奖励函数 | 没倒就是 1 |
| $\gamma$ | 折扣因子 | 0.99 |

**马尔可夫性**：下一个状态只取决于当前状态和动作，与更早的历史无关：$P(s_{t+1}\mid s_t, a_t, s_{t-1}, \dots) = P(s_{t+1}\mid s_t, a_t)$。
这就是为什么 CartPole 的观测必须包含**速度**：只给位置和角度，策略就不知道杆是在往左倒还是往右倒。（思考：Isaac Lab 四足任务的观测里为什么有"上一步的动作"？）

一次完整的交互叫一个**回合（episode）**，回合中的状态-动作-奖励序列叫**轨迹（trajectory）**：

$$\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots, s_T)$$

### 2.3 回报与目标

**回报（Return）** 带折扣因子 $\gamma \in [0,1)$：

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots = \sum_{k=0}^{\infty}\gamma^k r_{t+k}$$

它满足一个非常好用的**递推关系**（后面写代码全靠它）：

$$G_t = r_t + \gamma\, G_{t+1}$$

> 为什么要折扣？① 近处的奖励更确定；② 保证无限长任务的回报有限（每步奖励为 1 时，$G \le 1/(1-\gamma) = 100$）；③ 鼓励尽早拿到奖励。
> $1/(1-\gamma)$ 也叫**有效视野（effective horizon）**：$\gamma=0.99$ 大约"看"100 步之后，$\gamma=0.9$ 只看 10 步。

**强化学习的目标**：找到策略参数 $\theta$，最大化期望回报

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[G_0\right]$$

注意期望的下标 $\tau \sim \pi_\theta$：**数据分布本身依赖于参数**。这正是 RL 和监督学习最大的不同，也是第 3 章推导要处理的难点。

### 2.4 价值函数与贝尔曼方程

两种价值函数：

- **状态价值** $V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]$：在 $s$ 下按策略 $\pi$ 走下去，期望能拿多少回报。
- **动作价值** $Q^\pi(s,a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]$：在 $s$ 先做 $a$、之后按 $\pi$ 走，期望能拿多少回报。

把 $G_t = r_t + \gamma G_{t+1}$ 两边取期望，就得到**贝尔曼方程**：

$$V^\pi(s_t) = \mathbb{E}\left[r_t + \gamma V^\pi(s_{t+1})\right]$$

直觉：**"现在的价值 = 眼前的奖励 + 打折后的未来价值"**。第 4 章的 TD 误差、GAE 都建立在这个式子上。

两者之差叫**优势（Advantage）**：$A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$，表示"在 $s$ 选动作 $a$，比按策略平均水平好多少"。这是 PPO 里最核心的量。

### 2.5 和监督学习的本质区别

| | 监督学习 | 强化学习 |
|---|---|---|
| 数据从哪来 | 固定数据集 | **智能体自己和环境交互产生** |
| 有没有标准答案 | 有（label） | **没有，只有延迟的、稀疏的奖励** |
| 数据分布 | 固定、独立同分布 | **随策略变化而变化**（策略变好，看到的数据也变），且前后强相关 |
| 难点 | 泛化 | **信用分配**：哪一步动作导致了最终结果？**探索**：没试过的动作怎么知道好不好？ |

### 2.6 动手：让随机策略玩 CartPole

新建 `ch2_random.py`：

```python
"""第 2 章：让随机策略玩 CartPole，得到一个基线分数。

运行：python ch2_random.py
"""

from __future__ import annotations

import statistics

from common import CartPoleEnv, make_cartpole

NUM_EPISODES: int = 20


def run_random_episode(env: CartPoleEnv, seed: int) -> tuple[float, int]:
    """用均匀随机的动作玩一回合。

    Returns:
        (该回合总奖励, 该回合步数)。CartPole 每步奖励都是 +1，所以两者相等。
    """
    env.reset(seed=seed)
    env.action_space.seed(seed)  # 让 sample() 也可复现
    total_reward = 0.0
    num_steps = 0
    done = False
    while not done:
        action = env.action_space.sample()  # 0 = 向左推，1 = 向右推
        _obs, reward, terminated, truncated, _info = env.step(action)
        total_reward += float(reward)
        num_steps += 1
        # terminated：杆倒了 / 车出界（真正的失败）
        # truncated ：撑满 500 步被强行截断（时间到了，并不是失败）
        done = terminated or truncated
    return total_reward, num_steps


def main() -> None:
    """跑若干回合随机策略，打印平均回报。"""
    env = make_cartpole()
    returns = [run_random_episode(env, seed=ep)[0] for ep in range(NUM_EPISODES)]
    env.close()
    print(f"每回合回报: {[int(r) for r in returns]}")
    print(f"随机策略平均回报: {statistics.mean(returns):.1f} ± {statistics.stdev(returns):.1f}")


if __name__ == "__main__":
    main()
```

运行：

```bash
python ch2_random.py
```

预期输出（gymnasium 版本不同，具体数字可能略有差异）：

```
每回合回报: [18, 29, 14, 15, 11, 39, 30, 11, 27, 16, 22, 36, 31, 14, 36, 18, 13, 23, 18, 22]
随机策略平均回报: 22.1 ± 8.8
```

**记住这个基线**：随机策略平均约 22 分，满分 500。我们的目标是训练出 500 分的策略。

代码要点：

- `env.reset(seed=seed)` 设置环境随机数种子，`env.action_space.seed(seed)` 设置动作采样的种子，两者都设才能完全复现。
- `_obs`、`_info` 以下划线开头：告诉读者（和 ruff、basedpyright）"这个变量我故意不用"。
- 因为 `env` 的类型是 `CartPoleEnv`，basedpyright 知道 `action` 是 `int`、`reward` 是 `SupportsFloat`（所以要 `float(reward)`）、`terminated` 是 `bool`。

> **关键细节：`terminated` vs `truncated`**
> `terminated`：任务真的结束了（杆倒了 / 车出界），之后**没有**未来奖励，$V(s_{\text{终止}}) = 0$。
> `truncated`：时间到了被强行截断（500 步），但任务本身没结束，**如果继续玩还能拿奖励**。
> 这个区别在算价值时很重要：把截断当成终止，等于告诉 Critic"第 500 步的状态一文不值"，这是错的。第 5 章会正确处理它。Isaac Lab 里也有同样的区分（`terminated` / `time_outs`）。

### ✅ 本章检查点

- [ ] 能不看资料说出：观测、动作、奖励、策略、回报、价值分别是什么
- [ ] 能写出 $G_t$ 的递推式和贝尔曼方程，并解释其含义
- [ ] 跑出随机策略的基线分数，`ruff check ch2_random.py && basedpyright ch2_random.py` 通过

---

## 第 3 章 第一个算法：REINFORCE

### 3.1 核心思想

> **让带来高回报的动作更容易出现，让带来低回报的动作更不容易出现。**

数学上，这就是**策略梯度定理**：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)\cdot G_t\right]$$

翻译成 PyTorch 语言：

> 损失 = $-\sum_t \log\pi_\theta(a_t|s_t)\cdot G_t$，然后正常 `backward()`。

直觉：$G_t$ 是一个**权重**。回报高的动作，$\log\pi$ 被推高（概率变大）；回报低（或为负）的动作，概率被压低。可以把它看成一个"**加权的分类损失**"：如果把采样到的动作当作标签，$-\log\pi(a_t|s_t)$ 就是交叉熵；REINFORCE 只是给每个样本乘上了一个"这个标签有多值得学"的权重 $G_t$。

### 3.2 推导：策略梯度定理从哪来（选读，但强烈建议看懂）

难点在于：$J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]$ 里，**参数 $\theta$ 在期望的分布上**，而不是在被积函数里，没法直接对样本求导。

**第 1 步：log-derivative trick（对数导数技巧）**。把期望写成求和，利用 $\nabla p = p\,\nabla\log p$：

$$\nabla_\theta J = \nabla_\theta \sum_\tau P(\tau;\theta)R(\tau) = \sum_\tau P(\tau;\theta)\,\nabla_\theta\log P(\tau;\theta)\,R(\tau) = \mathbb{E}_\tau\big[\nabla_\theta \log P(\tau;\theta)\,R(\tau)\big]$$

现在梯度又变回了"期望"的形式，可以用采样来估计。

**第 2 步：展开轨迹概率**。一条轨迹的概率是

$$P(\tau;\theta) = p(s_0)\prod_t \pi_\theta(a_t|s_t)\,P(s_{t+1}|s_t,a_t)$$

取对数后，乘积变求和；初始分布 $p(s_0)$ 和环境转移 $P(s_{t+1}|s_t,a_t)$ **都不含 $\theta$，求导后消失**：

$$\nabla_\theta \log P(\tau;\theta) = \sum_t \nabla_\theta \log\pi_\theta(a_t|s_t)$$

这一步非常关键：**我们不需要知道环境的物理方程**，只需要能和它交互、拿到样本。这就是"无模型（model-free）"RL 的由来。

**第 3 步：因果性**。$t$ 时刻的动作不可能影响 $t$ 之前的奖励，所以把 $R(\tau)$ 换成"从 $t$ 开始的未来回报" $G_t$（reward-to-go），期望不变、方差更小：

$$\nabla_\theta J = \mathbb{E}_\tau\Big[\sum_t \nabla_\theta\log\pi_\theta(a_t|s_t)\,G_t\Big]$$

**第 4 步：基线不改变期望**。对任意只依赖状态的函数 $b(s)$：

$$\mathbb{E}_{a\sim\pi}\big[\nabla_\theta\log\pi_\theta(a|s)\,b(s)\big] = b(s)\sum_a \nabla_\theta \pi_\theta(a|s) = b(s)\,\nabla_\theta \underbrace{\sum_a \pi_\theta(a|s)}_{=1} = 0$$

所以把 $G_t$ 换成 $G_t - b(s_t)$，梯度的期望不变，但方差可以大幅下降。第 3 章用"标准化"做一个粗糙的基线；第 4 章用一个神经网络 $V(s)$ 做精确的基线。

### 3.3 完整代码

新建 `ch3_reinforce.py`：

```python
"""第 3 章：REINFORCE（蒙特卡洛策略梯度）在 CartPole 上的完整实现。

运行：python ch3_reinforce.py
输出：reinforce_cartpole.pt（模型参数）、reinforce_curve.png（训练曲线）
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.distributions import Categorical

from common import MLP, CartPoleEnv, cartpole_dims, make_cartpole


@dataclass(frozen=True)
class Config:
    """REINFORCE 的全部超参数（frozen=True：训练过程中不允许被意外修改）。"""

    gamma: float = 0.99  # 折扣因子
    lr: float = 1e-2  # Adam 学习率
    episodes_per_iter: int = 8  # 每次参数更新用多少条完整轨迹
    iterations: int = 100  # 一共更新多少次
    hidden_dim: int = 128  # 隐藏层宽度
    normalize_returns: bool = True  # 是否对回报做标准化（强烈建议打开）
    seed: int = 0
    log_interval: int = 10  # 每多少次迭代打印一次
    save_path: Path = Path("reinforce_cartpole.pt")
    plot_path: Path = Path("reinforce_curve.png")


@dataclass
class Episode:
    """一条完整轨迹里训练需要的东西。"""

    log_probs: Tensor  # 形状 (T,)，每一步所选动作的 log π(a_t|s_t)，带计算图
    rewards: list[float]  # 长度 T，每一步的奖励

    @property
    def total_reward(self) -> float:
        """整条轨迹的（不折扣）总奖励，用来衡量策略好坏。"""
        return sum(self.rewards)


def run_episode(env: CartPoleEnv, policy: MLP) -> Episode:
    """用当前策略完整地玩一回合，并记录 log_prob 与奖励。"""
    obs, _info = env.reset()
    log_probs: list[Tensor] = []
    rewards: list[float] = []
    done = False
    while not done:
        logits = policy(torch.as_tensor(obs))  # (2,) 未归一化的分数
        dist = Categorical(logits=logits)  # softmax 之后的类别分布
        action = dist.sample()  # 按概率采样，而不是取 argmax
        # 注意：这里不能用 torch.no_grad()，反向传播要用到 log_prob 的计算图
        log_probs.append(cast("Tensor", dist.log_prob(action)))
        obs, reward, terminated, truncated, _info = env.step(int(action.item()))
        rewards.append(float(reward))
        done = terminated or truncated
    return Episode(log_probs=torch.stack(log_probs), rewards=rewards)


def compute_returns(rewards: list[float], gamma: float) -> Tensor:
    """从后往前递推 G_t = r_t + γ·G_{t+1}，得到每一步的"未来回报"（reward-to-go）。"""
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return torch.tensor(returns, dtype=torch.float32)


def reinforce_loss(episodes: list[Episode], gamma: float, *, normalize: bool) -> Tensor:
    """REINFORCE 损失：-Σ_t log π(a_t|s_t) · G_t，再对轨迹数取平均。"""
    log_probs = torch.cat([ep.log_probs for ep in episodes])  # (ΣT,)
    returns = torch.cat([compute_returns(ep.rewards, gamma) for ep in episodes])  # (ΣT,)
    if normalize:
        # 在整个 batch 上标准化：大约一半动作被"鼓励"、一半被"抑制"，显著降低方差
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    # 负号：优化器做的是"梯度下降"，而我们想让期望回报"上升"
    return -(log_probs * returns).sum() / len(episodes)


def train(cfg: Config) -> tuple[MLP, list[float]]:
    """训练 REINFORCE，返回 (策略网络, 每次迭代的平均回报曲线)。"""
    torch.manual_seed(cfg.seed)
    env = make_cartpole()
    env.reset(seed=cfg.seed)  # 只在开头设一次种子，之后的 reset 沿用同一个随机数流
    obs_dim, act_dim = cartpole_dims(env)

    policy = MLP(obs_dim, [cfg.hidden_dim], act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    history: list[float] = []
    for it in range(cfg.iterations):
        episodes = [run_episode(env, policy) for _ in range(cfg.episodes_per_iter)]
        loss = reinforce_loss(episodes, cfg.gamma, normalize=cfg.normalize_returns)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        mean_return = statistics.mean(ep.total_reward for ep in episodes)
        history.append(mean_return)
        if it % cfg.log_interval == 0:
            print(f"iter {it:3d} | 平均回报 {mean_return:6.1f} | loss {loss.item():8.3f}")

    env.close()
    return policy, history


def plot_curve(history: list[float], path: Path) -> None:
    """把训练曲线画成 PNG。"""
    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot()
    ax.plot(history, label="mean return per iteration")
    ax.axhline(500, linestyle="--", color="gray", label="max (500)")
    ax.set_xlabel("iteration")
    ax.set_ylabel("return")
    ax.set_title("REINFORCE on CartPole-v1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """入口：训练、保存模型、画曲线。"""
    cfg = Config()
    policy, history = train(cfg)
    torch.save(policy.state_dict(), cfg.save_path)
    plot_curve(history, cfg.plot_path)
    print(f"模型已保存到 {cfg.save_path}，训练曲线已保存到 {cfg.plot_path}")


if __name__ == "__main__":
    main()
```

### 3.4 代码逐段讲解

**形状速查表**（$T$ = 一条轨迹的长度，$\Sigma T$ = 一个 batch 内所有轨迹长度之和）：

| 变量 | 形状 | 说明 |
|---|---|---|
| `obs` | `(4,)` numpy | 单步观测 |
| `logits` | `(2,)` | 两个动作的未归一化分数 |
| `action` | `()` 标量 | 采样出的动作 |
| `Episode.log_probs` | `(T,)` | 带计算图！ |
| `compute_returns(...)` | `(T,)` | 每一步的 $G_t$ |
| `reinforce_loss` 里的 `log_probs`、`returns` | `(ΣT,)` | 把 8 条轨迹拼在一起 |

**`run_episode`**

- `Categorical(logits=logits)`：对 logits 做 softmax 得到类别分布。传 `logits=` 而不是 `probs=`，数值更稳定。
- `dist.sample()` **按概率随机采样**，而不是 `argmax`。训练时必须保留随机性，否则策略只会重复同一个动作，永远发现不了更好的选择（这就是"探索"）。
- **不能**包在 `torch.no_grad()` 里：反向传播要从 `log_prob` 一路传回网络参数。
- `cast("Tensor", dist.log_prob(action))`：PyTorch 没给 `Categorical.log_prob` 写返回类型，用 `cast` 告诉 basedpyright 它是 `Tensor`。

**`compute_returns`**：从最后一步往前，用 $G_t = r_t + \gamma G_{t+1}$ 递推，$O(T)$ 时间算完所有 $G_t$。如果从前往后直接按定义算，是 $O(T^2)$。

**`reinforce_loss`**

- 先把一个 batch 里所有轨迹的 `log_probs`、`returns` 拼起来，**在整个 batch 上**标准化回报：减均值后，大约一半动作的权重为正（被鼓励）、一半为负（被抑制）。这就是一个最简单的"基线"。
- 最后除以轨迹条数，让 loss 的量级不随 `episodes_per_iter` 改变。

**`train`**：标准的"采样 → 算 loss → 反向传播 → 更新"循环。和监督学习唯一的区别是：**每一轮的数据都是用最新的策略重新采出来的**，用完就扔（这叫 on-policy）。

**`Config` 用 `@dataclass(frozen=True)`**：所有超参数集中在一处，带类型和默认值；`frozen=True` 保证训练途中不会被意外修改。想做实验时可以这样改一个参数而不动源码：

```python
from dataclasses import replace
cfg = replace(Config(), lr=3e-3, seed=1)
```

### 3.5 运行与预期结果

```bash
python ch3_reinforce.py
```

在笔记本 CPU 上大约 4 分钟（后期每条轨迹都有 500 步，比较慢）。一次实际运行的输出：

```
iter   0 | 平均回报   22.4 | loss   -0.029
iter  10 | 平均回报   93.6 | loss   -0.501
iter  20 | 平均回报  179.8 | loss   -0.339
iter  30 | 平均回报  500.0 | loss   -2.789
iter  40 | 平均回报  500.0 | loss    0.712
iter  50 | 平均回报  500.0 | loss    0.842
iter  60 | 平均回报  495.9 | loss   -1.236
iter  70 | 平均回报  500.0 | loss    1.358
iter  80 | 平均回报  495.4 | loss    0.302
iter  90 | 平均回报  500.0 | loss   -2.169
模型已保存到 reinforce_cartpole.pt，训练曲线已保存到 reinforce_curve.png
```

- 平均回报从 ~20 开始，通常几十次迭代内就能冲到 500
- 训练曲线保存在 `reinforce_curve.png`。你会看到**曲线抖动明显，换一个随机种子结果可能差很多**，这是正常的
- `loss` 的数值本身**没有意义**（它不是"误差"，会正负跳动），不要用它判断训练好坏，要看回报

### 3.6 为什么 REINFORCE 不稳定？

| 问题 | 原因 | 后续章节的解决办法 |
|---|---|---|
| 方差大 | $G_t$ 是一次采样得到的，运气成分很大 | 第 4 章：用 Critic 做基线、用 GAE |
| 样本效率低 | 每条轨迹只用一次就丢掉 | 第 5 章：PPO 让同一批数据训练多轮 |
| 一步可能走太远 | 学习率稍大，策略就可能崩溃，之后采到的数据更差 | 第 5 章：PPO 的裁剪 |
| 必须等回合结束 | 要算完整的 $G_t$ | 第 4 章：用 $V(s)$ "预估"未来，随时可以截断 |

### 3.7 小实验

用 `dataclasses.replace` 改参数，每个实验至少跑 2 个种子：

| 实验 | 做法 | 观察什么 |
|---|---|---|
| 去掉标准化 | `normalize_returns=False` | 收敛是否变慢、更不稳定？ |
| 更少的轨迹 | `episodes_per_iter=2` | 每次更新更快，但曲线更抖？ |
| 更大的学习率 | `lr=5e-2` | 是否出现"涨上去又崩下来"？ |

### ✅ 本章检查点

- [ ] 能解释为什么 loss 前面有负号
- [ ] 能解释为什么不能对 `log_prob` 使用 `no_grad`
- [ ] 能复述策略梯度推导的 4 步，说出"环境转移概率为什么消失了"
- [ ] 完成 3.7 至少 1 个实验

---

## 第 4 章 Actor-Critic 与优势函数

### 4.1 用基线降方差

REINFORCE 用 $G_t$ 作权重。问题：即使所有动作都"还不错"，$G_t$ 全是正数，所有动作概率都被推高，只是推多推少的区别，学习信号很弱。

改进：减去一个**基线** $V(s_t)$（3.2 节第 4 步证明了这不改变梯度的期望）：

$$A_t = G_t - V(s_t)$$

- $A_t > 0$：这个动作**比平均水平好** → 增大概率
- $A_t < 0$：这个动作**比平均水平差** → 减小概率

$A_t$ 就是第 2 章说的**优势函数（Advantage）**的一个估计。$V(s)$ 由另一个神经网络（**Critic**）学习，训练目标是回归回报：

$$L_V = \big(V_\phi(s_t) - G_t\big)^2$$

于是有两个网络：

- **Actor**：策略 $\pi_\theta(a|s)$，负责做动作
- **Critic**：价值 $V_\phi(s)$，负责打分

> 类比：运动员（Actor）在场上踢球，教练（Critic）在场边评价"这脚球比你平时踢得好还是差"。教练自己也在学习——看得越多，评价越准。

### 4.2 TD 误差：不等回合结束也能学

$G_t$ 要等回合结束才能算。但贝尔曼方程告诉我们 $V(s_t) \approx r_t + \gamma V(s_{t+1})$，于是可以用**一步之后的估计**代替完整回报：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

$\delta_t$ 叫 **TD 误差（时序差分误差）**，它本身就是优势的一个估计："实际拿到的 $r_t$ 加上新位置的价值"比"原先预期的价值"多了多少。

| 估计方式 | 公式 | 偏差 | 方差 |
|---|---|---|---|
| 蒙特卡洛 | $G_t - V(s_t)$ | 无偏 | 大（整条轨迹的随机性都累积进来） |
| 一步 TD | $\delta_t$ | 有偏（依赖 $V$ 准不准） | 小（只有一步的随机性） |

### 4.3 GAE：在偏差与方差之间折中

**广义优势估计（GAE）** 用 TD 误差的指数加权和，在两者之间连续插值：

$$A_t^{\text{GAE}} = \sum_{k=0}^{\infty} (\gamma\lambda)^k \delta_{t+k} = \delta_t + \gamma\lambda\,\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} + \cdots$$

- $\lambda = 0$：$A_t = \delta_t$，只看一步（低方差、高偏差）
- $\lambda = 1$：$A_t = G_t - V(s_t)$，退化为蒙特卡洛（高方差、低偏差）
- 常用 $\lambda = 0.95$

和 $G_t$ 一样，它可以**从后往前递推**：

$$A_t = \delta_t + \gamma\lambda\,A_{t+1}$$

Critic 的回归目标则取 $R_t = A_t + V(s_t)$（叫 "λ-return"）。

**回合边界怎么办？** 如果第 $t$ 步之后回合结束了（`done_t = 1`），那么 $s_{t+1}$ 属于**下一个回合**，不能再借用它的价值，也不能把下一回合的优势传回来：

$$\delta_t = r_t + \gamma V(s_{t+1})\,(1-\text{done}_t) - V(s_t), \qquad A_t = \delta_t + \gamma\lambda\,(1-\text{done}_t)\,A_{t+1}$$

第 5 章的 `compute_gae` 就是这两行公式的逐字翻译。

### 4.4 手算一个例子（并写成单元测试）

设 $\gamma = 0.9,\ \lambda = 0.8$，一个环境跑了 3 步，没有回合结束：

| $t$ | $r_t$ | $V(s_t)$ | $V(s_{t+1})$ | $\delta_t = r_t + 0.9V(s_{t+1}) - V(s_t)$ |
|---|---|---|---|---|
| 0 | 1 | 0.5 | 0.6 | $1 + 0.54 - 0.5 = 1.04$ |
| 1 | 1 | 0.6 | 0.7 | $1 + 0.63 - 0.6 = 1.03$ |
| 2 | 1 | 0.7 | 0.8（rollout 之后那一帧） | $1 + 0.72 - 0.7 = 1.02$ |

从后往前，$\gamma\lambda = 0.72$：

- $A_2 = \delta_2 = 1.02$
- $A_1 = 1.03 + 0.72 \times 1.02 = 1.7644$
- $A_0 = 1.04 + 0.72 \times 1.7644 = 2.310368$

RL 代码"跑得动但不对"的情况非常多，**最好的防御是对核心函数写单元测试**。下面的测试用的是第 5 章 `ch5_ppo.py` 里的 `compute_gae`，可以等写完第 5 章再运行。新建 `test_gae.py`：

```python
"""第 4 章：用手算的小例子给 compute_gae 写单元测试。

运行：pytest test_gae.py -v
"""

from __future__ import annotations

import pytest
import torch

from ch5_ppo import RolloutBuffer, compute_gae

GAMMA: float = 0.9
LAMBDA: float = 0.8
REWARDS: list[float] = [1.0, 1.0, 1.0]
VALUES: list[float] = [0.5, 0.6, 0.7]
NEXT_VALUE: float = 0.8  # V(s_3)，即 rollout 结束后那一帧的价值


def make_buffer(rewards: list[float], values: list[float], dones: list[float]) -> RolloutBuffer:
    """构造只有 1 个环境、T = len(rewards) 步的缓冲区。"""
    buf = RolloutBuffer.empty(num_steps=len(rewards), num_envs=1, obs_dim=1)
    buf.rewards[:, 0] = torch.tensor(rewards)
    buf.values[:, 0] = torch.tensor(values)
    buf.dones[:, 0] = torch.tensor(dones)
    return buf


def test_gae_matches_hand_computation() -> None:
    """与教程 4.4 节手算的结果一致。"""
    buf = make_buffer(REWARDS, VALUES, dones=[0.0, 0.0, 0.0])
    adv, ret = compute_gae(buf, torch.tensor([NEXT_VALUE]), GAMMA, LAMBDA)
    expected_adv = torch.tensor([2.310368, 1.7644, 1.02])
    torch.testing.assert_close(adv[:, 0], expected_adv)
    torch.testing.assert_close(ret[:, 0], expected_adv + torch.tensor(VALUES))


@pytest.mark.parametrize(
    ("lam", "expected"),
    [
        (0.0, [1.04, 1.03, 1.02]),  # λ=0：A_t 就是一步 TD 误差 δ_t
        (1.0, [2.7932, 1.948, 1.02]),  # λ=1：A_t = G_t - V(s_t)（蒙特卡洛回报减基线）
    ],
)
def test_gae_extremes(lam: float, expected: list[float]) -> None:
    """λ 取两个极端值时，GAE 退化成两种熟悉的估计。"""
    buf = make_buffer(REWARDS, VALUES, dones=[0.0, 0.0, 0.0])
    adv, _ = compute_gae(buf, torch.tensor([NEXT_VALUE]), GAMMA, lam)
    torch.testing.assert_close(adv[:, 0], torch.tensor(expected))


def test_done_blocks_bootstrap() -> None:
    """第 1 步之后回合结束：A_1 只能等于 r_1 - V(s_1)，不能"借用"下一回合的价值。"""
    buf = make_buffer(REWARDS, VALUES, dones=[0.0, 1.0, 0.0])
    adv, _ = compute_gae(buf, torch.tensor([NEXT_VALUE]), GAMMA, LAMBDA)
    assert adv[1, 0].item() == pytest.approx(REWARDS[1] - VALUES[1])
```

```bash
pytest test_gae.py -v
# 4 passed
```

注意第二个测试：$\lambda = 1$ 时 $A_t = G_t - V(s_t)$，其中 $G_2 = 1 + 0.9 \times 0.8 = 1.72$，$G_1 = 1 + 0.9 \times 1.72 = 2.548$，$G_0 = 1 + 0.9\times 2.548 = 3.2932$。你可以自己验算一遍。

### 4.5 截断（truncated）时的 bootstrap

回顾 2.6 节：截断不是失败。如果第 $t$ 步因为时间到被截断，正确的做法是**把被砍掉的未来回报用 $V$ 估回来**：

$$r_t \leftarrow r_t + \gamma\,V(s_{\text{最后一帧}})$$

然后照常把这一步标记为 `done`。这样 GAE 在这里停止向后传播，但"未来的价值"已经通过奖励补上了。

- 第 5 章：我们自己的向量化环境会返回 reset **之前**的最后一帧观测 `final_obs`，可以精确计算 $V(s_{\text{最后一帧}})$。
- 第 10 章 / rsl_rl：Isaac Lab 在 `step` 内部就自动 reset 了，拿不到最后一帧，于是用当前状态的价值 $V(s_t)$ 近似。

### 4.6 问题：更新步子太大会怎样？

策略梯度只在**当前策略附近**有效（它是在当前参数处的一阶近似）。一次更新步子太大，策略可能崩溃，而崩溃后采到的数据更差，形成恶性循环——这在监督学习里不会发生，因为监督学习的数据集是固定的。

另外，REINFORCE / Actor-Critic 每批数据只用一次。能不能**用同一批数据多更新几次**，又**不让策略跑太远**？这就是 PPO 要解决的问题。

### ✅ 本章检查点

- [ ] 能解释 $\lambda=0$ 和 $\lambda=1$ 时 GAE 分别退化成什么
- [ ] 能解释为什么 `done` 时要乘 $(1-\text{done}_t)$
- [ ] 能说出"截断"和"终止"在价值计算上的区别

---

## 第 5 章 从零实现 PPO

### 5.1 重要性采样：让旧数据也能用

REINFORCE 每批数据只能用一次，因为梯度公式要求数据来自**当前**策略 $\pi_\theta$。可是更新一步之后，策略就变了，手里的数据变成了"旧策略 $\pi_{\theta_{old}}$ 采的"。

**重要性采样**解决这个问题：用旧分布的样本估计新分布下的期望，只需乘一个概率比作为修正：

$$\mathbb{E}_{a\sim\pi_\theta}[f(a)] = \mathbb{E}_{a\sim\pi_{\theta_{old}}}\left[\frac{\pi_\theta(a|s)}{\pi_{\theta_{old}}(a|s)}f(a)\right]$$

定义新旧策略**概率比**：

$$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$$

于是得到"替代目标"（surrogate objective）$L(\theta) = \mathbb{E}[r_t(\theta)A_t]$。在 $\theta = \theta_{old}$ 处它的梯度与策略梯度完全相同，而且可以对同一批数据反复优化。

但问题来了：$\pi_\theta$ 离 $\pi_{\theta_{old}}$ 越远，这个估计越不准（$r_t$ 可能变得很大，方差爆炸）。所以必须**限制新策略不要离旧策略太远**。

### 5.2 PPO 的核心：裁剪目标函数

PPO-Clip 目标：

$$L^{CLIP}(\theta) = \mathbb{E}\left[\min\Big(r_t A_t,\ \mathrm{clip}(r_t,\,1-\epsilon,\,1+\epsilon)\,A_t\Big)\right]$$

通常 $\epsilon = 0.2$。把四种情况列出来就很清楚了：

| 情况 | $A_t$ | $r_t$ 的位置 | `min` 选中 | 有没有梯度 | 含义 |
|---|---|---|---|---|---|
| ① | > 0（好动作） | $r_t > 1+\epsilon$ | 裁剪项（常数） | **没有** | 已经提升够多了，别再推 |
| ② | > 0 | $r_t < 1-\epsilon$ | 未裁剪项 | 有 | 好动作概率反而降了，赶紧拉回来 |
| ③ | < 0（坏动作） | $r_t < 1-\epsilon$ | 裁剪项（常数） | **没有** | 已经压低够多了，别再压 |
| ④ | < 0 | $r_t > 1+\epsilon$ | 未裁剪项 | 有 | 坏动作概率反而升了，赶紧压回来 |

总结成一句话：**取 min 就是取"更悲观"的估计——只限制"往好的方向走太远"，不限制"纠正错误"**。这样同一批数据可以安全地多更新几轮，策略又不会一步跑太远。这也是 PPO 成为机器人 RL 标配的原因：稳定、好调。

代码里我们最小化的是 loss，所以写成等价形式：

```python
policy_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - eps, 1 + eps)).mean()
#            max(-x, -y) = -min(x, y)
```

### 5.3 PPO 总损失

$$L = -L^{CLIP} + c_1 \cdot L_V - c_2 \cdot H[\pi]$$

- $L_V = \frac{1}{2}(V_\phi(s_t) - R_t)^2$：价值网络的 MSE 损失（$c_1 \approx 0.5$）
- $H[\pi] = -\sum_a \pi(a|s)\log\pi(a|s)$：策略熵，越大越随机。减去它等于**奖励随机性**，鼓励探索、防止策略过早变成确定性的（$c_2 \approx 0.01$）

Actor 和 Critic 的损失加在一起，一次 `backward()` 同时更新两个网络。

### 5.4 算法流程

```
初始化 Actor-Critic 网络
重复 num_updates 次:
  1. 采样：用当前策略在 N 个环境里各跑 T 步，收集 (s, a, logπ_old(a|s), r, done, V(s))
  2. 计算：用 GAE 得到优势 A 和价值目标 R = A + V
  3. 更新：把 N×T 条数据打乱，切成 M 个 minibatch，重复 K 个 epoch:
       计算新的 logπ(a|s)、V(s)、熵 → 算损失 → 反向传播 → 梯度裁剪 → 一步优化
```

注意第 1 步里的 **N 个环境并行**。这一点与 Isaac Lab 的"4096 个环境"完全同构，只是我们这里 N=8，用 CPU。

### 5.5 完整代码

新建 `ch5_ppo.py`：

```python
"""第 5 章：从零实现 PPO（离散动作版），在 CartPole 上训练。

运行：python ch5_ppo.py
监控：tensorboard --logdir runs
输出：ppo_cartpole.pt

代码按 PPO 的三个阶段组织：
    1. collect_rollout  —— 用当前策略在 N 个环境里各跑 T 步，填满缓冲区
    2. compute_gae      —— 用 GAE 计算优势 A_t 和价值目标 R_t
    3. ppo_update       —— 把 N×T 条数据打乱成 minibatch，更新 K 个 epoch
"""

from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
from typing_extensions import Self

from common import MLP, CartPoleEnv, cartpole_dims, make_cartpole

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ============================================================================
# 超参数
# ============================================================================


@dataclass(frozen=True)
class PPOConfig:
    """PPO 的全部超参数。右侧注释给出 rsl_rl（Isaac Lab 默认库）里对应的名字。"""

    num_envs: int = 8  # 并行环境数 N（rsl_rl：--num_envs）
    num_steps: int = 128  # 每个环境每轮采样步数 T（rsl_rl：num_steps_per_env）
    total_timesteps: int = 200_000  # 总交互步数 = 更新次数 × N × T
    learning_rate: float = 1e-3  # Adam 学习率（rsl_rl：learning_rate）
    anneal_lr: bool = True  # 学习率线性衰减到 0（rsl_rl 用 schedule="adaptive"）
    gamma: float = 0.99  # 折扣因子 γ（rsl_rl：gamma）
    gae_lambda: float = 0.95  # GAE 的 λ（rsl_rl：lam）
    update_epochs: int = 10  # 同一批数据重复训练 K 轮（rsl_rl：num_learning_epochs）
    num_minibatches: int = 4  # 每轮切成几个 minibatch（rsl_rl：num_mini_batches）
    clip_eps: float = 0.2  # PPO 裁剪范围 ε（rsl_rl：clip_param）
    ent_coef: float = 0.01  # 熵奖励系数 c2（rsl_rl：entropy_coef）
    vf_coef: float = 0.5  # 价值损失系数 c1（rsl_rl：value_loss_coef）
    max_grad_norm: float = 0.5  # 梯度范数裁剪阈值（rsl_rl：max_grad_norm）
    norm_adv: bool = True  # 是否在 minibatch 内标准化优势
    hidden_dim: int = 64
    seed: int = 1
    log_interval: int = 10
    save_path: Path = Path("ppo_cartpole.pt")
    log_dir: Path = Path("runs")

    @property
    def batch_size(self) -> int:
        """一次迭代采到的样本总数 N×T。"""
        return self.num_envs * self.num_steps

    @property
    def minibatch_size(self) -> int:
        """每个 minibatch 的样本数。"""
        return self.batch_size // self.num_minibatches

    @property
    def num_updates(self) -> int:
        """一共要做多少次"采样 + 更新"的大循环。"""
        return self.total_timesteps // self.batch_size


# ============================================================================
# 网络：Actor（策略）+ Critic（价值）
# ============================================================================


class PolicyOutput(NamedTuple):
    """``get_action_and_value`` 的返回值，所有张量形状都是 (B,)。"""

    action: Tensor
    log_prob: Tensor
    entropy: Tensor
    value: Tensor


class ActorCritic(nn.Module):
    """两个互相独立的 MLP：actor 输出动作 logits，critic 输出状态价值 V(s)。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        """策略输出层的初始化增益取 0.01，让初始策略接近均匀分布（充分探索）。"""
        super().__init__()
        hidden = [hidden_dim, hidden_dim]
        self.actor: MLP = MLP(obs_dim, hidden, act_dim, out_gain=0.01)
        self.critic: MLP = MLP(obs_dim, hidden, 1, out_gain=1.0)

    def get_value(self, obs: Tensor) -> Tensor:
        """V(s)，形状 (B, obs_dim) → (B,)。"""
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: Tensor, action: Tensor | None = None) -> PolicyOutput:
        """采样阶段：action=None，按策略采样新动作。

        更新阶段：传入缓冲区里的旧动作，计算它在"新策略"下的 log_prob。
        """
        dist = Categorical(logits=self.actor(obs))
        if action is None:
            action = dist.sample()
        return PolicyOutput(
            action=action,
            log_prob=cast("Tensor", dist.log_prob(action)),
            entropy=dist.entropy(),
            value=self.get_value(obs),
        )

    def act_greedy(self, obs: Tensor) -> Tensor:
        """评估时用：直接取概率最大的动作（确定性策略）。"""
        return self.actor(obs).argmax(dim=-1)


# ============================================================================
# 迷你"向量化环境"：接口故意模仿 Isaac Lab（输入输出都是批量张量）
# ============================================================================


class VecStep(NamedTuple):
    """``VecCartPole.step`` 的返回值。N = 环境个数。"""

    obs: Tensor  # (N, obs_dim) 下一步观测；已结束的环境已自动 reset，这里是新回合的第一帧
    reward: Tensor  # (N,)
    terminated: Tensor  # (N,) bool：真正失败（杆倒 / 出界）
    truncated: Tensor  # (N,) bool：时间到被截断
    final_obs: Tensor  # (N, obs_dim) reset 之前的"最后一帧"；没结束的环境等于 obs
    finished_returns: list[float]  # 本步结束的所有回合的总回报（用于打日志）


class VecCartPole:
    """把 N 个 CartPole 打包成一个批量环境，并在回合结束时自动 reset。"""

    def __init__(self, num_envs: int, seed: int) -> None:
        """创建 N 个子环境。"""
        self.envs: list[CartPoleEnv] = [make_cartpole() for _ in range(num_envs)]
        self.num_envs: int = num_envs
        self.seed: int = seed
        self.obs_dim: int
        self.act_dim: int
        self.obs_dim, self.act_dim = cartpole_dims(self.envs[0])
        self._episode_returns: list[float] = [0.0] * num_envs  # 每个环境当前回合的累计奖励

    def reset(self) -> Tensor:
        """重置所有环境，返回 (N, obs_dim) 的初始观测。"""
        obs = [env.reset(seed=self.seed + i)[0] for i, env in enumerate(self.envs)]
        return torch.as_tensor(np.stack(obs))

    def step(self, actions: Tensor) -> VecStep:
        """让 N 个环境各走一步。actions 形状 (N,)。"""
        next_obs: list[NDArray[np.float32]] = []
        final_obs: list[NDArray[np.float32]] = []
        rewards: list[float] = []
        terminateds: list[bool] = []
        truncateds: list[bool] = []
        finished: list[float] = []
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, _info = env.step(int(actions[i].item()))
            self._episode_returns[i] += float(reward)
            final_obs.append(obs)
            if terminated or truncated:
                finished.append(self._episode_returns[i])
                self._episode_returns[i] = 0.0
                obs, _info = env.reset()  # 自动重置（Isaac Lab 在 GPU 上替你做这件事）
            next_obs.append(obs)
            rewards.append(float(reward))
            terminateds.append(terminated)
            truncateds.append(truncated)
        return VecStep(
            obs=torch.as_tensor(np.stack(next_obs)),
            reward=torch.tensor(rewards, dtype=torch.float32),
            terminated=torch.tensor(terminateds, dtype=torch.bool),
            truncated=torch.tensor(truncateds, dtype=torch.bool),
            final_obs=torch.as_tensor(np.stack(final_obs)),
            finished_returns=finished,
        )

    def close(self) -> None:
        """关闭所有子环境。"""
        for env in self.envs:
            env.close()


# ============================================================================
# 阶段 1：采样
# ============================================================================


@dataclass
class RolloutBuffer:
    """存放一轮采样数据，所有张量第 0 维是时间 T、第 1 维是环境 N。"""

    obs: Tensor  # (T, N, obs_dim)
    actions: Tensor  # (T, N)  long
    log_probs: Tensor  # (T, N)  采样时（旧策略下）动作的 log_prob
    rewards: Tensor  # (T, N)
    dones: Tensor  # (T, N)  1.0 表示"第 t 步之后回合结束了"
    values: Tensor  # (T, N)  采样时 critic 给出的 V(s_t)

    @classmethod
    def empty(cls, num_steps: int, num_envs: int, obs_dim: int) -> Self:
        """分配一块全零缓冲区，之后每轮采样原地覆盖，避免反复申请内存。"""
        shape = (num_steps, num_envs)
        return cls(
            obs=torch.zeros((*shape, obs_dim)),
            actions=torch.zeros(shape, dtype=torch.long),
            log_probs=torch.zeros(shape),
            rewards=torch.zeros(shape),
            dones=torch.zeros(shape),
            values=torch.zeros(shape),
        )

    @property
    def num_steps(self) -> int:
        """时间维长度 T。"""
        return self.rewards.shape[0]


def collect_rollout(
    envs: VecCartPole,
    agent: ActorCritic,
    buf: RolloutBuffer,
    next_obs: Tensor,
    gamma: float,
) -> tuple[Tensor, list[float]]:
    """用当前策略跑 T 步填满 ``buf``。

    Returns:
        (最后一步之后的观测，供下一轮继续用; 本轮结束的所有回合回报)
    """
    finished: list[float] = []
    for t in range(buf.num_steps):
        with torch.no_grad():  # 采样阶段不需要梯度
            out = agent.get_action_and_value(next_obs)
        step = envs.step(out.action)

        reward = step.reward
        # 截断 ≠ 失败：被时间截断的回合"本来还能继续拿奖励"，
        # 所以把 γ·V(最后一帧) 加回奖励里，近似补上被砍掉的未来回报（bootstrap）。
        bootstrap = step.truncated & ~step.terminated
        if bool(bootstrap.any()):
            with torch.no_grad():
                final_value = agent.get_value(step.final_obs)
            reward = reward + gamma * final_value * bootstrap.float()

        buf.obs[t] = next_obs
        buf.actions[t] = out.action
        buf.log_probs[t] = out.log_prob
        buf.values[t] = out.value
        buf.rewards[t] = reward
        buf.dones[t] = (step.terminated | step.truncated).float()

        next_obs = step.obs
        finished.extend(step.finished_returns)
    return next_obs, finished


# ============================================================================
# 阶段 2：GAE
# ============================================================================


def compute_gae(
    buf: RolloutBuffer, next_value: Tensor, gamma: float, gae_lambda: float
) -> tuple[Tensor, Tensor]:
    """广义优势估计（从后往前递推）。

    δ_t = r_t + γ·V(s_{t+1})·(1 - done_t) - V(s_t)
    A_t = δ_t + γ·λ·(1 - done_t)·A_{t+1}

    Args:
        buf: 采样缓冲区。
        next_value: 最后一步之后的观测的价值 V(s_T)，形状 (N,)。
        gamma: 折扣因子。
        gae_lambda: GAE 的 λ。

    Returns:
        (advantages, returns)，形状都是 (T, N)；returns = advantages + values 是 critic 的回归目标。
    """
    advantages = torch.zeros_like(buf.rewards)
    last_gae = torch.zeros_like(next_value)
    for t in reversed(range(buf.num_steps)):
        next_val = next_value if t == buf.num_steps - 1 else buf.values[t + 1]
        not_done = 1.0 - buf.dones[t]  # 回合在 t 结束，就不能再"借用"下一帧的价值
        delta = buf.rewards[t] + gamma * next_val * not_done - buf.values[t]
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        advantages[t] = last_gae
    returns = advantages + buf.values
    return advantages, returns


# ============================================================================
# 阶段 3：PPO 更新
# ============================================================================


class Batch(NamedTuple):
    """展平成 (T*N, ...) 之后的训练数据。"""

    obs: Tensor
    actions: Tensor
    log_probs: Tensor
    advantages: Tensor
    returns: Tensor
    values: Tensor


def flatten_batch(buf: RolloutBuffer, advantages: Tensor, returns: Tensor) -> Batch:
    """(T, N, ...) → (T*N, ...)：PPO 更新时不再关心样本来自哪个时刻、哪个环境。"""
    obs_dim = buf.obs.shape[-1]
    return Batch(
        obs=buf.obs.reshape(-1, obs_dim),
        actions=buf.actions.reshape(-1),
        log_probs=buf.log_probs.reshape(-1),
        advantages=advantages.reshape(-1),
        returns=returns.reshape(-1),
        values=buf.values.reshape(-1),
    )


class UpdateStats(NamedTuple):
    """一次 PPO 更新的统计量（对所有 minibatch 取平均）。"""

    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float  # 新旧策略的近似 KL 散度：太大说明一步走得太远
    clip_frac: float  # 被裁剪的样本比例：常见范围 0.05 ~ 0.3
    grad_norm: float  # 裁剪前的梯度范数


def ppo_update(
    agent: ActorCritic, optimizer: torch.optim.Optimizer, batch: Batch, cfg: PPOConfig
) -> UpdateStats:
    """对同一批数据做 K 个 epoch 的 minibatch 梯度下降。"""
    batch_size = batch.obs.shape[0]
    records: dict[str, list[float]] = {name: [] for name in UpdateStats._fields}

    for _epoch in range(cfg.update_epochs):
        perm = torch.randperm(batch_size)  # 每个 epoch 重新打乱
        for start in range(0, batch_size, cfg.minibatch_size):
            mb = perm[start : start + cfg.minibatch_size]
            out = agent.get_action_and_value(batch.obs[mb], batch.actions[mb])

            # 概率比 r = π_new / π_old，用 log 相减再 exp，数值更稳定
            log_ratio = out.log_prob - batch.log_probs[mb]
            ratio = log_ratio.exp()

            adv = batch.advantages[mb]
            if cfg.norm_adv:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # 裁剪策略损失：取 "未裁剪" 和 "裁剪后" 两者中更悲观（更大的 loss）的那个
            unclipped = -adv * ratio
            clipped = -adv * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            policy_loss = torch.max(unclipped, clipped).mean()

            value_loss = 0.5 * (out.value - batch.returns[mb]).pow(2).mean()
            entropy = out.entropy.mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                # 一个低方差的 KL(π_old || π_new) 估计：E[(r - 1) - log r]
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
            records["policy_loss"].append(policy_loss.item())
            records["value_loss"].append(value_loss.item())
            records["entropy"].append(entropy.item())
            records["approx_kl"].append(approx_kl.item())
            records["clip_frac"].append(clip_frac.item())
            records["grad_norm"].append(grad_norm.item())

    return UpdateStats(**{name: statistics.mean(vals) for name, vals in records.items()})


def explained_variance(values: Tensor, returns: Tensor) -> float:
    """1 - Var(R - V) / Var(R)：越接近 1，critic 预测得越准；≤ 0 说明 critic 没学到东西。"""
    var_returns = returns.var()
    if var_returns.item() == 0.0:
        return float("nan")
    return (1.0 - (returns - values).var() / var_returns).item()


# ============================================================================
# 主循环
# ============================================================================


def log_update(writer: SummaryWriter, stats: UpdateStats, batch: Batch, global_step: int) -> None:
    """把一次更新的统计量写进 TensorBoard。"""
    writer.add_scalar("losses/policy_loss", stats.policy_loss, global_step)
    writer.add_scalar("losses/value_loss", stats.value_loss, global_step)
    writer.add_scalar("losses/entropy", stats.entropy, global_step)
    writer.add_scalar("diagnostics/approx_kl", stats.approx_kl, global_step)
    writer.add_scalar("diagnostics/clip_frac", stats.clip_frac, global_step)
    writer.add_scalar("diagnostics/grad_norm", stats.grad_norm, global_step)
    writer.add_scalar(
        "diagnostics/explained_variance",
        explained_variance(batch.values, batch.returns),
        global_step,
    )


def train(cfg: PPOConfig) -> ActorCritic:
    """完整的 PPO 训练流程，返回训练好的网络。"""
    torch.manual_seed(cfg.seed)
    envs = VecCartPole(cfg.num_envs, cfg.seed)
    agent = ActorCritic(envs.obs_dim, envs.act_dim, cfg.hidden_dim)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)
    writer = SummaryWriter(str(cfg.log_dir / f"ppo_cartpole_seed{cfg.seed}_{int(time.time())}"))

    buf = RolloutBuffer.empty(cfg.num_steps, cfg.num_envs, envs.obs_dim)
    next_obs = envs.reset()
    recent_returns: deque[float] = deque(maxlen=20)  # 最近 20 个回合的回报
    global_step = 0
    start_time = time.perf_counter()

    for update in range(1, cfg.num_updates + 1):
        if cfg.anneal_lr:  # 学习率从 lr 线性降到接近 0
            frac = 1.0 - (update - 1) / cfg.num_updates
            optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

        # ---- 阶段 1：采样 ----
        next_obs, finished = collect_rollout(envs, agent, buf, next_obs, cfg.gamma)
        global_step += cfg.batch_size
        recent_returns.extend(finished)

        # ---- 阶段 2：GAE ----
        with torch.no_grad():
            next_value = agent.get_value(next_obs)
        advantages, returns = compute_gae(buf, next_value, cfg.gamma, cfg.gae_lambda)
        batch = flatten_batch(buf, advantages, returns)

        # ---- 阶段 3：更新 ----
        stats = ppo_update(agent, optimizer, batch, cfg)

        # ---- 日志 ----
        log_update(writer, stats, batch, global_step)
        avg_return = statistics.mean(recent_returns) if recent_returns else 0.0
        writer.add_scalar("charts/avg_return", avg_return, global_step)
        if update % cfg.log_interval == 0 or update == cfg.num_updates:
            sps = int(global_step / (time.perf_counter() - start_time))
            fields = [
                f"update {update:3d}/{cfg.num_updates}",
                f"step {global_step:7d}",
                f"avg_return {avg_return:6.1f}",
                f"kl {stats.approx_kl:.4f}",
                f"clip {stats.clip_frac:.3f}",
                f"{sps} sps",
            ]
            print(" | ".join(fields))

    envs.close()
    writer.close()
    return agent


def main() -> None:
    """入口：训练并保存。"""
    cfg = PPOConfig()
    agent = train(cfg)
    torch.save(agent.state_dict(), cfg.save_path)
    print(f"训练完成，模型已保存到 {cfg.save_path}")


if __name__ == "__main__":
    main()
```

### 5.6 代码逐段讲解

**形状速查表**（$N$ = `num_envs` = 8，$T$ = `num_steps` = 128，$B = N\times T$ = 1024）：

| 变量 | 形状 | 说明 |
|---|---|---|
| `next_obs` | `(N, 4)` | 所有环境的当前观测 |
| `PolicyOutput.*` | `(N,)` | 采样时：每个环境一个动作 / log_prob / 熵 / 价值 |
| `RolloutBuffer.obs` | `(T, N, 4)` | 时间维在前，方便 GAE 按时间倒推 |
| `RolloutBuffer.{actions, log_probs, rewards, dones, values}` | `(T, N)` | |
| `advantages`, `returns` | `(T, N)` | `compute_gae` 的输出 |
| `Batch.*` | `(B, ...)` | 展平后，不再区分时间和环境 |
| `mb` | `(B/M,)` = `(256,)` | 一个 minibatch 的下标 |

**① `ActorCritic`**：两个互相独立的 MLP。`get_action_and_value` 有两种用法——采样阶段不传 `action`，让策略采样新动作；更新阶段传入缓冲区里的旧动作，计算它们在**新参数**下的 log_prob，这正是计算概率比 $r_t$ 需要的。返回值用 `NamedTuple`，比返回裸 4 元组更不容易搞错顺序，类型也更清晰。

**② `VecCartPole`**：我们自己写的迷你"向量化环境"。它把 N 个 gymnasium 环境包成一个对象，`step` 输入 `(N,)` 的动作张量，输出批量张量，并在回合结束时**自动 reset**。这个接口是故意模仿 Isaac Lab 的——到第 10 章你会发现，换成 Isaac Lab 几乎不用改训练代码。唯一的区别是：这里用 Python for 循环逐个 step，Isaac Lab 在 GPU 上一次算完。

**③ `collect_rollout`**

- 整个采样阶段在 `torch.no_grad()` 下进行：这里只是"收集数据"，不需要梯度，省内存也更快。
- `bootstrap = step.truncated & ~step.terminated`：只有"被截断且没失败"的环境才需要把 $\gamma V(s_{\text{最后一帧}})$ 加回奖励（见 4.5 节）。
- `buf.dones[t]` 记录的是"**第 t 步之后**回合是否结束"，这和 4.3 节公式里的 $\text{done}_t$ 含义完全一致。

**④ `compute_gae`**：4.3 节公式的逐行翻译，`test_gae.py` 已经验证过它。注意 `last_gae` 的初值是全 0 张量、形状 `(N,)`，N 个环境的优势是**同时**倒推的。

**⑤ `ppo_update`**

- `torch.randperm`：每个 epoch 重新打乱下标，保证 minibatch 之间不相关。
- **优势标准化**（`norm_adv`）：每个 minibatch 内减均值除标准差，让 loss 的量级稳定，不受奖励尺度影响。
- `log_ratio.exp()` 而不是 `new_prob / old_prob`：在 log 空间相减再 exp，数值上更稳定。
- `clip_grad_norm_`：把整体梯度范数限制在 0.5 以内，防止偶发的大梯度把策略推崩。它的返回值是裁剪**前**的范数，正好拿来记日志。
- `approx_kl` 用的是 $\mathbb{E}[(r-1) - \log r]$，这是 KL 散度一个低方差、恒非负的估计。

**⑥ `train`**：把三个阶段串起来；`anneal_lr` 让学习率从初值线性降到接近 0，后期更新更细致、更稳定。

### 5.7 运行与预期结果

```bash
python ch5_ppo.py
tensorboard --logdir runs        # 另开一个终端，浏览器打开 http://localhost:6006
```

在笔记本 CPU 上约 1–2 分钟。一次实际运行的输出（每 10 次更新打印一行）：

```
update  10/195 | step   10240 | avg_return  165.7 | kl 0.0014 | clip 0.003 | 3198 sps
update  20/195 | step   20480 | avg_return  304.4 | kl 0.0174 | clip 0.200 | 3000 sps
update  30/195 | step   30720 | avg_return  244.0 | kl 0.0003 | clip 0.000 | 3026 sps
update  40/195 | step   40960 | avg_return  318.9 | kl 0.0018 | clip 0.014 | 3162 sps
update  50/195 | step   51200 | avg_return  476.3 | kl 0.0033 | clip 0.027 | 3108 sps
update  60/195 | step   61440 | avg_return  500.0 | kl 0.0011 | clip 0.007 | 3152 sps
update  70/195 | step   71680 | avg_return  500.0 | kl 0.0028 | clip 0.026 | 3192 sps
update  80/195 | step   81920 | avg_return  500.0 | kl 0.0015 | clip 0.010 | 3240 sps
update  90/195 | step   92160 | avg_return  500.0 | kl 0.0026 | clip 0.022 | 3214 sps
update 100/195 | step  102400 | avg_return  500.0 | kl 0.0021 | clip 0.023 | 3250 sps
update 110/195 | step  112640 | avg_return  500.0 | kl 0.0019 | clip 0.018 | 3148 sps
update 120/195 | step  122880 | avg_return  500.0 | kl 0.0026 | clip 0.030 | 3003 sps
update 130/195 | step  133120 | avg_return  500.0 | kl 0.0005 | clip 0.003 | 2997 sps
update 140/195 | step  143360 | avg_return  500.0 | kl 0.0015 | clip 0.011 | 2963 sps
update 150/195 | step  153600 | avg_return  500.0 | kl 0.0018 | clip 0.016 | 2952 sps
update 160/195 | step  163840 | avg_return  500.0 | kl 0.0025 | clip 0.029 | 2924 sps
update 170/195 | step  174080 | avg_return  500.0 | kl 0.0024 | clip 0.030 | 2935 sps
update 180/195 | step  184320 | avg_return  500.0 | kl 0.0025 | clip 0.032 | 2944 sps
update 190/195 | step  194560 | avg_return  500.0 | kl 0.0001 | clip 0.000 | 2927 sps
update 195/195 | step  199680 | avg_return  500.0 | kl 0.0000 | clip 0.000 | 2924 sps
训练完成，模型已保存到 ppo_cartpole.pt
```

- 通常 **5–10 万步**平均回报就能到 500 并稳定住（作者用 seed = 1、2、3 各跑一次，都在 10 万步前达到 500）
- `avg_return` 是**带随机采样**的策略的成绩；用 5.9 节的贪心评估，分数通常更高

### 5.8 读懂 TensorBoard：每条曲线说明什么

| 曲线 | 健康的样子 | 不健康的信号 |
|---|---|---|
| `charts/avg_return` | 上升并稳定在 500 | 长期不涨；涨上去又崩下来 |
| `losses/entropy` | 从 $\ln 2 \approx 0.69$ 缓慢下降 | 很快掉到接近 0：策略过早变确定，探索不足 |
| `losses/value_loss` | 先升后降（回报变大，目标变大，之后 Critic 跟上） | 持续爆炸：奖励尺度太大 |
| `diagnostics/approx_kl` | 大多在 0.001–0.02 | 经常 > 0.05：更新太猛（减小学习率或 epoch 数） |
| `diagnostics/clip_frac` | 0–0.2 | 长期 > 0.3：同上 |
| `diagnostics/explained_variance` | 逐渐接近 1 | ≤ 0：Critic 什么都没学到，优势估计全是噪声 |
| `diagnostics/grad_norm` | 平稳 | 尖峰很多：考虑减小学习率 |

> 训练后期 `approx_kl`、`clip_frac` 接近 0 是正常的：策略已经收敛、学习率也衰减到很小，每次更新几乎不改变策略。

### 5.9 评估你的模型

新建 `ch5_eval.py`：

```python
"""第 5 章：加载训练好的 PPO 模型，用确定性策略评估（可选打开窗口观看）。

运行：
    python ch5_eval.py                 # 只打印分数
    python ch5_eval.py --render        # 弹出窗口看小车
    python ch5_eval.py --episodes 20 --checkpoint ppo_cartpole.pt
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from ch5_ppo import ActorCritic, PPOConfig
from common import CartPoleEnv, cartpole_dims, make_cartpole


class Args(argparse.Namespace):
    """给命令行参数声明类型，``args.xxx`` 就不再是 Any。"""

    checkpoint: Path = Path("ppo_cartpole.pt")
    episodes: int = 5
    render: bool = False


def parse_args() -> Args:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="评估 PPO CartPole 模型")
    parser.add_argument("--checkpoint", type=Path, default=Args.checkpoint)
    parser.add_argument("--episodes", type=int, default=Args.episodes)
    parser.add_argument("--render", action="store_true", help="打开窗口实时显示")
    return parser.parse_args(namespace=Args())


def load_agent(path: Path, env: CartPoleEnv) -> ActorCritic:
    """按与训练时相同的结构建网络，再载入参数。"""
    obs_dim, act_dim = cartpole_dims(env)
    agent = ActorCritic(obs_dim, act_dim, PPOConfig().hidden_dim)
    # weights_only=True：只反序列化张量，避免加载不可信文件时执行任意代码
    state = cast("dict[str, Tensor]", torch.load(path, weights_only=True))
    agent.load_state_dict(state)
    agent.eval()
    return agent


def evaluate_episode(env: CartPoleEnv, agent: ActorCritic, seed: int) -> float:
    """用贪心（argmax）动作跑一回合，返回总回报。"""
    obs, _info = env.reset(seed=seed)
    total = 0.0
    done = False
    while not done:
        with torch.no_grad():
            action = agent.act_greedy(torch.as_tensor(obs))
        obs, reward, terminated, truncated, _info = env.step(int(action.item()))
        total += float(reward)
        done = terminated or truncated
    return total


def main() -> None:
    """入口。"""
    args = parse_args()
    env = make_cartpole(render_mode="human" if args.render else None)
    agent = load_agent(args.checkpoint, env)
    returns = [evaluate_episode(env, agent, seed=1000 + i) for i in range(args.episodes)]
    env.close()
    print(f"各回合回报: {returns}")
    print(f"平均回报: {statistics.mean(returns):.1f}")


if __name__ == "__main__":
    main()
```

```bash
python ch5_eval.py                 # 只打印分数
python ch5_eval.py --render        # 弹窗观看（需要图形界面）
```

预期输出：

```
各回合回报: [500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0]
平均回报: 500.0
```

要点：

- 因为 `ch5_ppo.py` 把训练放在 `main()` 里，这里 `from ch5_ppo import ActorCritic` **不会**触发训练。这就是第 0 章强调"每个脚本都有 `main()`"的原因。
- `class Args(argparse.Namespace)` + `parser.parse_args(namespace=Args())`：给命令行参数声明类型，否则 `args.episodes` 在类型检查器眼里是 `Any`。
- `torch.load(..., weights_only=True)`：只加载张量，不执行任意 Python 代码。加载别人给的 checkpoint 时尤其重要。
- 评估用 `argmax`（确定性策略），训练用采样（随机策略）。

### 5.10 PPO 的"实现细节"清单

PPO 论文里没细说、但对效果影响很大的细节，本章代码全都用上了：

| 细节 | 在代码哪里 | 作用 |
|---|---|---|
| 正交初始化，策略输出层增益 0.01 | `common.layer_init` | 初始策略接近均匀分布，探索充分 |
| Adam 的 `eps=1e-5` | `train` | 比默认的 1e-8 更稳 |
| 学习率线性衰减 | `anneal_lr` | 后期更新更细，减少抖动 |
| GAE | `compute_gae` | 平衡偏差与方差 |
| minibatch 内优势标准化 | `norm_adv` | 让 loss 量级稳定 |
| 全局梯度范数裁剪 | `max_grad_norm` | 防止偶发大梯度 |
| 截断时 bootstrap | `collect_rollout` | 正确区分"失败"和"时间到" |
| Actor、Critic 不共享网络 | `ActorCritic` | 避免两个损失互相干扰 |

### 5.11 实验：理解每个超参数

用下面的方式在不改源码的情况下跑实验：

```python
from dataclasses import replace
from ch5_ppo import PPOConfig, train

train(replace(PPOConfig(), clip_eps=100.0, seed=2))
```

下表是作者在 CPU 上、3 个种子（seed = 1, 2, 3）实际跑出来的 `avg_return`（分别取训练到 5 万、10 万、20 万步时的值），供你对照：

| 实验 | 改动 | 5 万步 | 10 万步 | 20 万步（最终） |
|---|---|---|---|---|
| 基线 | 默认配置 | 477 / 493 / 493 | 500 / 500 / 500 | 500 / 500 / 500 |
| 去掉裁剪 | `clip_eps=100.0` | **10** / 500 / **10** | 154 / **18** / 448 | 500 / 194 / 500 |
| 去掉熵 | `ent_coef=0.0` | 492 / 490 / 500 | 500 / 500 / 500 | 500 / 500 / 500 |
| 增加并行环境 | `num_envs=32` | — | — | 439 / 365 / 500 |
| 常见默认值 | `learning_rate=2.5e-4, update_epochs=4` | 229 / 193 / 189 | 366 / 261 / 388 | 207 / 207 / 286 |

（每格三个数分别是 seed = 1 / 2 / 3；`num_envs=32` 时每 4096 步才更新一次，只在最后打印。）

几点说明：

- RL 的结果方差很大，**一个种子说明不了问题**，至少跑 3 个种子看趋势。
- **去掉裁剪**是最有教育意义的一组：策略会突然崩到 10 分左右（比随机策略还差！），然后再慢慢爬回来。打开 TensorBoard 看 `diagnostics/approx_kl`，崩溃前后 KL 会出现 0.1 量级的尖峰，而基线一般只有 0.001–0.003。这就是 4.6 节说的"一步走太远 → 数据变差 → 恶性循环"。
- **去掉熵**在 CartPole 上几乎没有影响：任务太简单，加上输出层 0.01 增益的初始化本身就让初始策略足够随机。到动作空间更大、奖励更稀疏的任务上，熵项的作用才会显现。不要把"在简单任务上没影响"推广成"没用"。
- **增加并行环境**反而变差了：总步数固定为 20 万时，`num_envs=32` 让每次迭代的数据量变成 4 倍，但更新次数只剩 48 次。数据多了、梯度更准了，可"走的步数"少了。Isaac Lab 能用 4096 个环境，是因为它的总步数是几千万到几亿。
- **最后一行**：很多 PPO 实现里常见的默认值 `lr=2.5e-4, epochs=4`，在本章的设置下 20 万步远未收敛。本章把默认值调成了 `lr=1e-3, epochs=10`——**超参数要和"每次迭代的数据量""总训练步数"一起看**，没有放之四海而皆准的默认值。

### ✅ 本章检查点

- [ ] PPO 训练到平均回报 ≥ 450，`ch5_eval.py` 贪心评估达到 500
- [ ] 能向同学解释：`ratio`、`clip`、`GAE`、`entropy bonus`、`bootstrap` 分别在做什么
- [ ] 能画出 5.2 节的四种情况，说明哪几种没有梯度
- [ ] 完成至少 2 个 5.11 的实验并记录现象
- [ ] `pytest test_gae.py` 通过，`ruff check . && basedpyright` 通过

---

## 第 6 章 进入 Isaac Lab：第一次并行训练

### 6.1 为什么需要 Isaac Lab？

RL 的最大痛点是**样本效率低**：机器人要试错成千上万次。第 5 章的 CartPole 只要 10 万步，而一个四足机器人学会走路通常要**几亿步**。

| | 传统做法 | Isaac Lab |
|---|---|---|
| 仿真位置 | CPU，一个进程一个环境 | **GPU，一块卡上几千个环境** |
| 数据流 | CPU 仿真 → 拷贝到 GPU → 训练 | **仿真和训练都在 GPU，数据不搬运** |
| 每秒步数 | 第 5 章约 3 千步/秒 | **几万到几十万步/秒** |
| 训练时间 | 数小时 ~ 数天 | **几分钟 ~ 几十分钟** |

回忆第 5 章：`VecCartPole.step` 里用 Python for 循环逐个 `env.step`。Isaac Lab 把这个 for 循环换成了**一次 GPU 张量运算**，观测、奖励、动作全是形状为 `(num_envs, ...)` 的 CUDA 张量。

### 6.2 一次 `env.step(actions)` 内部发生了什么

理解这个流程，后面看配置文件就会非常顺：

```
env.step(actions)                        actions: (num_envs, act_dim)，在 GPU 上
 ├─ ActionManager：处理动作（乘 scale、加偏移），转成关节指令
 ├─ 重复 decimation 次：                   例如 Cartpole decimation=2
 │    └─ 物理引擎前进一个 sim.dt            例如 1/120 秒
 ├─ 更新计数器、CommandManager 更新指令
 ├─ TerminationManager：算出 terminated、time_outs（截断）
 ├─ RewardManager：按权重累加所有奖励项 → reward (num_envs,)
 ├─ 对 terminated | time_outs 的环境：EventManager(mode="reset") 重置它们
 └─ ObservationManager：计算新观测 → obs["policy"] (num_envs, obs_dim)
返回 (obs, reward, terminated, truncated, extras)
```

所以：**策略每 `decimation × sim.dt` 秒做一次决策**（Cartpole 是 2 × 1/120 = 1/60 秒，即 60 Hz）；**回合结束的环境在 `step` 内部就被自动重置了**，返回的 `obs` 已经是新回合的第一帧——和第 5 章的 `VecCartPole` 一模一样。

### 6.3 项目结构一瞥

```
IsaacLab/
├── isaaclab.sh                        # 统一入口脚本
├── scripts/
│   ├── tutorials/                     # 入门教程脚本
│   ├── environments/                  # list_envs / zero_agent / random_agent 等
│   └── reinforcement_learning/        # rsl_rl, skrl, rl_games, sb3 的 train/play
├── logs/                              # 训练日志与模型（训练后自动生成）
└── source/
    ├── isaaclab/                      # 核心库（仿真、资产、传感器、管理器）
    ├── isaaclab_assets/               # 机器人模型配置（Cartpole、ANYmal、Franka…）
    ├── isaaclab_tasks/                # 内置任务（Cartpole、Ant、ANYmal ...）
    └── isaaclab_rl/                   # 各 RL 库的封装（把 Isaac Lab 环境接到 rsl_rl 等）
```

> 不同版本的目录略有差别（例如较早版本的训练脚本在 `scripts/rsl_rl/`），**以你本地仓库为准**。找不到时用 `find scripts -name "train.py"`。

### 6.4 查看所有可用任务

```bash
./isaaclab.sh -p scripts/environments/list_envs.py
```

我们挑一个最简单的：**`Isaac-Cartpole-v0`**，就是第 2 章的那个小车倒立摆，只不过用物理引擎重新实现了。你已经完全理解这个任务了。

两个版本的 Cartpole 对比：

| | gymnasium `CartPole-v1` | Isaac Lab `Isaac-Cartpole-v0` |
|---|---|---|
| 动作 | 离散：左 / 右 | **连续**：一个实数，乘 100 后作为推力（N） |
| 观测 | 4 维 | 4 维（2 个关节位置 + 2 个关节速度） |
| 奖励 | 每步 +1 | 5 项加权和（第 7 章详解） |
| 失败条件 | 杆角度 > 12° 或车出界 | 车出界（±3 m）；杆可以转圈，但会被奖励惩罚 |
| 回合长度 | 最多 500 步 | 最多 5 秒 = 300 步 |
| 环境数 | 我们手动开 8 个 | 默认 4096 个 |

### 6.5 先看看环境本身（不训练）

```bash
# 零动作：什么都不做，看杆怎么倒
./isaaclab.sh -p scripts/environments/zero_agent.py --task Isaac-Cartpole-v0 --num_envs 32

# 随机动作
./isaaclab.sh -p scripts/environments/random_agent.py --task Isaac-Cartpole-v0 --num_envs 32
```

你会看到 32 个小车并排摆放，各自独立运行。这就是"并行环境"。

GUI 小技巧：滚轮缩放；在左侧 Stage 面板选中一个物体后按 `F` 键，视角会聚焦到它。

### 6.6 开始训练

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Cartpole-v0 \
    --num_envs 4096 \
    --headless
```

参数解释：

| 参数 | 含义 |
|---|---|
| `--task` | 选择任务（注册在 gym 里的名字） |
| `--num_envs` | **并行环境数**，Isaac Lab 的杀手锏；显存不够就调小 |
| `--headless` | 不开图形界面，训练更快 |
| `--max_iterations` | 可选，覆盖配置里的训练迭代次数 |
| `--seed` | 可选，随机种子 |
| `--video` | 可选，训练中周期性录视频（需要相机渲染，会额外占用显存） |

终端里每个迭代会打印一张表，重点看：

| 终端里的指标 | 对应第 5 章的哪个量 | 应该怎么变 |
|---|---|---|
| `Mean reward` | `avg_return` | 上升 |
| `Mean episode length` | （回合步数） | 上升，Cartpole 最多 300 |
| `Mean value_function loss` | `value_loss` | 先升后降 |
| `Mean surrogate loss` | `policy_loss` | 在 0 附近小幅波动，**不用**看它判断好坏 |
| `Mean action noise std` | 熵的替代指标 | 逐渐下降（策略越来越确定） |
| `Episode_Reward/xxx` | — | 每个奖励项单独的平均值，第 8 章会大量使用 |
| `Computation: xxx steps/s` | `sps` | 比第 5 章快几十到几百倍 |

Cartpole 通常**一两分钟**就能训练好。

### 6.7 用 TensorBoard 看曲线

日志默认保存在 `logs/rsl_rl/<experiment_name>/<时间戳>/`，里面有：

```
logs/rsl_rl/cartpole/2025-xx-xx_xx-xx-xx/
├── events.out.tfevents.*     # TensorBoard 日志
├── model_0.pt, model_50.pt…  # 每 save_interval 次迭代保存一次
└── params/                   # 本次训练用的 env.yaml / agent.yaml，方便复现
```

```bash
./isaaclab.sh -p -m tensorboard.main --logdir=logs
```

### 6.8 回放训练好的策略

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Cartpole-v0 \
    --num_envs 32
```

默认加载最近一次训练的最新 checkpoint；要指定某个文件，加 `--checkpoint logs/.../model_xxx.pt`。`play.py` 还会把策略导出到同目录的 `exported/` 下（TorchScript 的 `policy.pt` 和 `policy.onnx`），部署到真机时用的就是它们。

你会看到 32 个小车同时稳稳地把杆立住。🎉 **这就是你的第一个 Isaac Lab 强化学习模型。**

### 6.9 对照：你的 PPO vs rsl_rl 的 PPO

| 你在第 5 章写的 | rsl_rl 里的对应 |
|---|---|
| `num_envs = 8` | `--num_envs 4096` |
| `num_steps = 128` | `num_steps_per_env`（Cartpole 配置里是 16） |
| `update_epochs`, `num_minibatches` | `num_learning_epochs`, `num_mini_batches` |
| `clip_eps` | `clip_param` |
| `gamma`, `gae_lambda` | `gamma`, `lam` |
| `ent_coef`, `vf_coef` | `entropy_coef`, `value_loss_coef` |
| `anneal_lr`（线性衰减） | `schedule="adaptive"`（按 KL 自动调，见第 10 章） |
| `Categorical`（离散动作） | **高斯分布**（连续动作，见第 10 章） |
| `VecCartPole.step` 里的 for 循环 | **一次 GPU 张量调用** |
| 截断时用 `V(final_obs)` bootstrap | 截断时用 `V(s_t)` 近似 bootstrap |

> **结论**：算法一模一样，区别只在于工程规模。这就是为什么我们先花功夫手写第 5 章。

### 6.10 为什么 Isaac Lab 的 PPO 用这么多环境、这么短的 rollout？

- 4096 个环境 × 16 步 ≈ 6.5 万条样本/次迭代，数据量大、方差小
- rollout 短，意味着策略更新得**更频繁**（每 16 步就更新一次），数据也更"新鲜"
- 每次迭代很快（GPU 并行），所以迭代次数可以很多
- 用**广度**（并行）换**时间**；短 rollout 之所以可行，是因为 GAE 用 $V(s)$ 估计了截断之后的未来

### ✅ 本章检查点

- [ ] 成功跑通 `zero_agent` 并看到 GUI
- [ ] 成功训练并回放 Cartpole
- [ ] 能解释终端里每个指标对应第 5 章的哪个量
- [ ] 能画出 6.2 节 `env.step` 的内部流程

---

## 第 7 章 读懂 Isaac Lab 的任务配置

训练命令只是"开关"，**真正定义一个任务的是配置文件**。这一章教你读懂它。

### 7.1 两种工作流与 Manager-Based 的"管理器"

Isaac Lab 提供两种写任务的方式：

| | Manager-Based | Direct |
|---|---|---|
| 写法 | 配置驱动：奖励、观测等每一项都是一个配置条目 | 继承 `DirectRLEnv`，直接写 `_get_rewards()` 等方法 |
| 优点 | 模块化，改一项不影响其他；每个奖励项自动单独记日志 | 灵活，性能可以手动优化到极致 |
| 适合 | 学习、快速实验、大多数任务 | 复杂或对性能要求极高的任务 |

我们先看 Manager-Based，它把 RL 概念拆成清晰的"管理器"：

| RL 概念 | Isaac Lab 管理器 / 配置 | 作用 |
|---|---|---|
| 场景 | `InteractiveSceneCfg` | 机器人、地面、灯光、传感器（会被复制 `num_envs` 份） |
| 动作 | `ActionManager` / `ActionsCfg` | 把网络输出转成关节指令 |
| 观测 | `ObservationManager` / `ObservationsCfg` | 计算、拼接、加噪声 |
| 奖励 | `RewardManager` / `RewardsCfg` | 多个奖励项加权求和 |
| 终止 | `TerminationManager` / `TerminationsCfg` | 何时结束回合（失败 / 超时） |
| 环境变化 | `EventManager` / `EventCfg` | 重置时的随机化、周期性扰动、启动时的域随机化 |
| 课程学习 | `CurriculumManager` | 随训练进度调整难度 |
| 指令 | `CommandManager` | 如行走任务里的目标速度 |

### 7.2 Cartpole 的完整配置

文件位置（可能随版本略有不同，用 `grep -rn "Isaac-Cartpole-v0" source/` 查找）：

```
source/isaaclab_tasks/isaaclab_tasks/manager_based/classic/cartpole/
├── __init__.py               # 注册任务名
├── cartpole_env_cfg.py       # 环境配置（本节）
├── mdp/                      # 本任务专用的奖励、观测函数
│   ├── __init__.py
│   └── rewards.py
└── agents/
    └── rsl_rl_ppo_cfg.py     # PPO 超参数（7.5 节）
```

下面是与源码结构一致、**补全了类型注释和中文注释**的版本（细节以你本地文件为准）：

```python
"""Isaac-Cartpole-v0 的任务配置（与 Isaac Lab 源码结构一致，补全了类型注释与中文注释）。

源码位置：source/isaaclab_tasks/isaaclab_tasks/manager_based/classic/cartpole/cartpole_env_cfg.py
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.cartpole import CARTPOLE_CFG
from isaaclab_tasks.manager_based.classic.cartpole import mdp

# 两个关节的名字来自机器人的 USD 模型：
#   slider_to_cart：小车在导轨上的平移关节（被驱动）
#   cart_to_pole  ：杆绕小车的转动关节（不被驱动，自由摆动）
# SceneEntityCfg("robot", joint_names=[...]) 的意思是"场景里叫 robot 的资产的这些关节"。


# ---------------------------------------------------------------- 场景 ----
@configclass
class CartpoleSceneCfg(InteractiveSceneCfg):
    """一个环境里有什么：地面、小车倒立摆、灯光。会被复制 num_envs 份。"""

    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )
    # {ENV_REGEX_NS} 会被替换成 /World/envs/env_0、env_1……每个环境一台机器人
    robot: ArticulationCfg = CARTPOLE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    dome_light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


# ---------------------------------------------------------------- 动作 ----
@configclass
class ActionsCfg:
    """网络输出 1 个数 a，实际施加在小车关节上的力 = 100 × a（牛顿）。"""

    joint_effort: mdp.JointEffortActionCfg = mdp.JointEffortActionCfg(
        asset_name="robot", joint_names=["slider_to_cart"], scale=100.0
    )


# ---------------------------------------------------------------- 观测 ----
@configclass
class ObservationsCfg:
    """观测分"组"，策略网络只看 policy 组。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """policy 组：2 个关节位置 + 2 个关节速度 = 4 维。"""

        joint_pos_rel: ObsTerm = ObsTerm(func=mdp.joint_pos_rel)  # 相对默认姿态的关节位置
        joint_vel_rel: ObsTerm = ObsTerm(func=mdp.joint_vel_rel)  # 关节速度

        # 组级别的开关（覆盖父类 ObsGroup 里同名字段的默认值）
        enable_corruption: bool = False  # 不给观测加噪声
        concatenate_terms: bool = True  # 把各项拼成一个 (num_envs, 4) 的张量

    policy: PolicyCfg = PolicyCfg()


# ---------------------------------------------------------------- 事件 ----
@configclass
class EventCfg:
    """mode="reset"：每当某个环境的回合结束、被重置时执行。"""

    reset_cart_position: EventTerm = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "position_range": (-1.0, 1.0),  # 小车初始位置在 ±1 m 内随机
            "velocity_range": (-0.5, 0.5),
        },
    )
    reset_pole_position: EventTerm = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "position_range": (-0.25 * math.pi, 0.25 * math.pi),  # 杆初始角度 ±45°
            "velocity_range": (-0.25 * math.pi, 0.25 * math.pi),
        },
    )


# ---------------------------------------------------------------- 奖励 ----
@configclass
class RewardsCfg:
    """总奖励 = Σ weight_i × func_i(env, **params_i)，每一项都会单独记到 TensorBoard。"""

    # (1) 活着就 +1：鼓励尽量不触发终止
    alive: RewTerm = RewTerm(func=mdp.is_alive, weight=1.0)
    # (2) 失败时 -2：让"倒下"比"活着少拿一步奖励"更痛
    terminating: RewTerm = RewTerm(func=mdp.is_terminated, weight=-2.0)
    # (3) 杆角度偏离 0 的平方惩罚：主任务——杆要竖直
    pole_pos: RewTerm = RewTerm(
        func=mdp.joint_pos_target_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]), "target": 0.0},
    )
    # (4) 小车速度的 L1 惩罚：正则项——别乱跑
    cart_vel: RewTerm = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"])},
    )
    # (5) 杆角速度的 L1 惩罚：正则项——别乱晃
    pole_vel: RewTerm = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"])},
    )


# ---------------------------------------------------------------- 终止 ----
@configclass
class TerminationsCfg:
    """满足任一条件，该环境的回合结束并自动重置。"""

    # time_out=True 表示这是"截断"（truncated），不是失败
    time_out: DoneTerm = DoneTerm(func=mdp.time_out, time_out=True)
    # 小车跑出 ±3 m：真正的失败（terminated）
    cart_out_of_bounds: DoneTerm = DoneTerm(
        func=mdp.joint_pos_out_of_manual_limit,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "bounds": (-3.0, 3.0),
        },
    )


# ---------------------------------------------------------------- 汇总 ----
@configclass
class CartpoleEnvCfg(ManagerBasedRLEnvCfg):
    """把上面所有部件拼成一个完整的 RL 环境配置。"""

    scene: CartpoleSceneCfg = CartpoleSceneCfg(num_envs=4096, env_spacing=4.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    decimation: int = 2  # 策略每走 1 步，物理仿真走 2 步
    episode_length_s: float = 5.0  # 回合最长 5 秒

    def __post_init__(self) -> None:
        """需要修改嵌套配置的设置放在这里（configclass 实例化后自动调用）。"""
        self.viewer.eye = (8.0, 0.0, 5.0)  # GUI 相机位置
        self.sim.dt = 1 / 120  # 物理步长 1/120 s ⇒ 策略频率 60 Hz ⇒ 每回合最多 300 步
        self.sim.render_interval = self.decimation
```

### 7.3 逐个部件讲解

**`@configclass`**：Isaac Lab 自己的装饰器，作用类似 `@dataclass`，额外处理了"可变默认值"（所以可以直接写 `= RewTerm(...)` 这样的默认值）和嵌套配置的复制。所有配置类都要加它。

**场景 `CartpoleSceneCfg`**：`{ENV_REGEX_NS}` 是一个占位符，Isaac Lab 会把机器人复制到 `/World/envs/env_0/Robot`、`/World/envs/env_1/Robot`…… `env_spacing=4.0` 表示相邻环境相距 4 米。地面和灯光的 `prim_path` 是 `/World/...`，所以全场只有一份。

**动作 `ActionsCfg`**：`JointEffortActionCfg` 表示"网络输出直接作为关节力矩/力"，`scale=100.0` 把网络输出 $a \in [-1, 1]$ 左右的数放大成 ±100 N 左右的推力。其他常用动作类型还有 `JointPositionActionCfg`（输出目标关节角，四足机器人用的就是它）。

**观测 `ObservationsCfg`**：观测按"组"组织。`policy` 组给策略网络看；有些任务还有 `critic` 组，给 Critic 额外的"特权信息"（仿真里知道、真机上拿不到的量，比如精确的摩擦系数）。`concatenate_terms=True` 把各项拼成一个张量，所以 `obs["policy"]` 的形状是 `(num_envs, 4)`。

**事件 `EventCfg`**：`mode` 决定何时触发：

| `mode` | 何时执行 | 典型用途 |
|---|---|---|
| `"startup"` | 仿真启动时一次 | 随机化质量、摩擦等物理参数 |
| `"reset"` | 某个环境被重置时 | 随机化初始姿态 |
| `"interval"` | 每隔一段时间 | 随机推机器人一把 |

**奖励 `RewardsCfg`**：见 7.4 节。

**终止 `TerminationsCfg`**：`time_out=True` 的项触发时返回 `truncated=True`（截断），其他项触发时返回 `terminated=True`（失败）。这正是第 2 章强调的区别，rsl_rl 会据此决定是否 bootstrap。

**`CartpoleEnvCfg`**：把所有部件拼起来。`decimation`、`sim.dt`、`episode_length_s` 三个数共同决定了"策略频率"和"回合最多多少步"：

$$\text{每回合最大步数} = \frac{\text{episode\_length\_s}}{\text{decimation} \times \text{sim.dt}} = \frac{5}{2 \times 1/120} = 300$$

### 7.4 读懂奖励函数的结构

每个奖励项是一个 `RewTerm(func, weight, params)`：

$$\text{reward} = \sum_i \text{weight}_i \times \text{func}_i(\text{env}, **\text{params}_i) \times \Delta t$$

- `func`：一个 Python 函数，输入 `env`（和 `params` 里的参数），输出形状为 `(num_envs,)` 的 GPU 张量
- `weight`：权重，正数是奖励，负数是惩罚
- $\Delta t$ = `step_dt`：Isaac Lab 的 RewardManager 会把每项再乘以策略步长，让奖励与控制频率无关（所以终端里看到的奖励数值会比"权重 × 函数值"小）

Cartpole 的 5 个奖励项可以分成三类，这个分类适用于几乎所有机器人任务：

| 类型 | Cartpole 中的项 | 作用 |
|---|---|---|
| 主任务奖励 | `alive`、`pole_pos` | 定义"做什么"：活下去、杆要直 |
| 惩罚项 | `terminating` | 明确"绝对不能做什么" |
| 正则项 | `cart_vel`、`pole_vel` | 让行为**平滑、省力、安全**，权重通常很小 |

**自己写一个奖励函数**。新建 `ch7_rewards_isaac.py`（之后要把函数复制进任务的 `mdp/rewards.py`）：

```python
"""第 7、8 章：自定义 Cartpole 奖励函数。

用法：把本文件的函数追加到
    source/isaaclab_tasks/isaaclab_tasks/manager_based/classic/cartpole/mdp/rewards.py
该目录的 mdp/__init__.py 会 ``from .rewards import *``，于是配置里可以直接写
``mdp.cart_center_bonus``。（Isaac Lab 以可编辑模式安装，改完源码不需要重新安装。）

所有函数都遵循同一个约定：
    输入：env（以及配置里 params 传进来的参数）
    输出：形状为 (num_envs,) 的 float 张量，每个环境一个数
    要求：完全向量化，禁止 ``for env_id in range(num_envs)``
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg
    from torch import Tensor


def _first_joint_pos(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> Tensor:
    """取出 asset_cfg 里指定的（第一个）关节的位置，形状 (num_envs,)。

    asset_cfg.joint_ids 由 RewardManager 在初始化时根据 joint_names 自动解析好。
    """
    asset = cast("Articulation", env.scene[asset_cfg.name])
    return asset.data.joint_pos[:, asset_cfg.joint_ids][:, 0]


def cart_center_bonus(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> Tensor:
    """小车越靠近轨道中心奖励越大，范围 (0, 1]。

    params 里需要给出：``asset_cfg=SceneEntityCfg("robot", joint_names=["slider_to_cart"])``
    """
    cart_pos = _first_joint_pos(env, asset_cfg)
    return torch.exp(-cart_pos.square())


def cart_target_bonus(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target: float = 1.5,
    std: float = 0.5,
) -> Tensor:
    """第 8 章实验 4：小车越接近 x = target 奖励越大，范围 (0, 1]。

    std 控制"多近才算近"：|x - target| = std 时奖励约为 0.37。
    """
    cart_pos = _first_joint_pos(env, asset_cfg)
    return torch.exp(-((cart_pos - target) / std).square())
```

关键点：

- **所有计算向量化**，不能写 `for env_id in range(num_envs)`，否则并行的优势就没了。`asset.data.joint_pos` 的形状是 `(num_envs, num_joints)`，一行张量运算就算完所有环境。
- `asset_cfg.joint_ids` 是 RewardManager 在初始化时根据 `joint_names` **自动解析**出来的关节下标，你不需要自己查。
- `env.scene[...]` 在 Isaac Lab 里的返回类型是 `Any`，用 `cast("Articulation", ...)` 标明它是一个关节型机器人。
- 用 `exp(-x²)` 形式而不是 `-x²`：前者有界（0 到 1），后者无界。有界的奖励更不容易让 Critic 的数值爆炸，也是 Isaac Lab 里"跟踪类"奖励的标准写法（例如四足任务的 `track_lin_vel_xy_exp`）。

### 7.5 训练超参数配置

PPO 的超参数在 `agents/rsl_rl_ppo_cfg.py` 里：

```python
"""Cartpole 的 rsl_rl PPO 超参数配置。

源码位置：.../manager_based/classic/cartpole/agents/rsl_rl_ppo_cfg.py
（字段名随 rsl_rl 版本略有变化，以本地文件为准。）
"""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class CartpolePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """runner：管"怎么训练"（每轮采样多少步、训练多少轮、多久存一次）。"""

    num_steps_per_env: int = 16  # 每个环境每轮采 16 步（第 5 章是 128）
    max_iterations: int = 150  # 一共 150 次"采样 + 更新"
    save_interval: int = 50  # 每 50 次迭代存一个 checkpoint
    experiment_name: str = "cartpole"  # 日志目录 logs/rsl_rl/cartpole/
    policy: RslRlPpoActorCriticCfg = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,  # 高斯策略初始标准差（探索强度）
        actor_hidden_dims=[32, 32],
        critic_hidden_dims=[32, 32],
        activation="elu",
    )
    algorithm: RslRlPpoAlgorithmCfg = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",  # 根据 KL 自动调学习率
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
```

对照第 5 章，每个字段你都认识。注意 Cartpole 的网络只有 `[32, 32]`：**机器人 RL 的网络通常很小**，因为输入只是几十维的关节数据，不是图像。

### 7.6 "一个任务"是如何被注册的

`cartpole/__init__.py` 里通过 `gym.register` 把配置绑定到任务名：

```python
"""任务注册：source/.../classic/cartpole/__init__.py 的写法。"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Cartpole-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",  # 用哪个环境类
    disable_env_checker=True,
    kwargs={
        # "模块路径:类名"，训练脚本按名字找到环境配置与算法配置
        "env_cfg_entry_point": f"{__name__}.cartpole_env_cfg:CartpoleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:CartpolePPORunnerCfg",
    },
)
```

所以 `--task Isaac-Cartpole-v0` 的查找过程是：任务名 → `gym.register` 里的 `kwargs` → 按 `"模块路径:类名"` 字符串 import 出 `CartpoleEnvCfg` 和 `CartpolePPORunnerCfg` → 实例化环境与训练器。这也是为什么脚本里必须 `import isaaclab_tasks`：import 的副作用就是执行所有任务的 `gym.register`。

### 7.7 动手：不用训练脚本，自己用 gym 接口驱动环境

这段代码是第 10 章的基础，请先理解。新建 `ch7_random_agent_isaac.py`：

```python
"""第 7 章：不用训练脚本，直接用 gym 接口驱动 Isaac Lab 环境（随机动作）。

运行（在 IsaacLab 仓库根目录）：
    ./isaaclab.sh -p /path/to/rl_tutorial/ch7_random_agent_isaac.py --num_envs 64
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, cast

from isaaclab.app import AppLauncher

if TYPE_CHECKING:  # 只在类型检查时导入，运行时不执行，所以不受"先启动应用"的限制
    from isaaclab.envs import ManagerBasedRLEnv
    from torch import Tensor


class Args(argparse.Namespace):
    """命令行参数及其类型。后两项由 AppLauncher.add_app_launcher_args 添加。"""

    task: str = "Isaac-Cartpole-v0"
    num_envs: int = 64
    max_steps: int = 1000  # 0 表示一直运行，直到关闭窗口
    device: str = "cuda:0"
    headless: bool = False


def parse_args() -> Args:
    """解析命令行参数（包括 Isaac Sim 启动相关的参数）。"""
    parser = argparse.ArgumentParser(description="Isaac Lab 随机动作示例")
    parser.add_argument("--task", type=str, default=Args.task)
    parser.add_argument("--num_envs", type=int, default=Args.num_envs)
    parser.add_argument("--max_steps", type=int, default=Args.max_steps)
    AppLauncher.add_app_launcher_args(parser)  # 添加 --headless、--device、--enable_cameras 等
    return parser.parse_args(namespace=Args())


# ⚠️ 必须先启动仿真应用（Omniverse Kit），再 import 任何 isaaclab.* / isaaclab_tasks 模块。
# 这就是下面的 import 没有放在文件顶部的原因（pyproject.toml 里对本文件关闭了 E402）。
ARGS = parse_args()
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401  # pyright: ignore[reportUnusedImport]  # 触发任务注册
import torch
from isaaclab_tasks.utils import parse_env_cfg


def main() -> None:
    """创建环境，打印空间信息，然后用随机动作跑若干步。"""
    env_cfg = parse_env_cfg(ARGS.task, device=ARGS.device, num_envs=ARGS.num_envs)
    # gym.make 返回的是层层包装后的 gym.Env；.unwrapped 取出真正的 ManagerBasedRLEnv，
    # 它的 step/reset 有完整的类型注释，返回的都是 GPU 上的批量张量。
    env = cast("ManagerBasedRLEnv", gym.make(ARGS.task, cfg=env_cfg).unwrapped)

    obs, _extras = env.reset()
    policy_obs = obs["policy"]
    print("观测字典的键:", list(obs.keys()))
    if isinstance(policy_obs, torch.Tensor):
        print("policy 观测形状:", tuple(policy_obs.shape))  # (num_envs, 4)
    act_dim = env.action_manager.total_action_dim
    print(f"环境数: {env.num_envs}，动作维度: {act_dim}，设备: {env.device}")
    print(f"每步仿真时长 step_dt = {env.step_dt:.4f} s，回合最长 {env.max_episode_length} 步")

    step = 0
    while SIMULATION_APP.is_running() and (ARGS.max_steps == 0 or step < ARGS.max_steps):
        with torch.inference_mode():
            # 动作形状 (num_envs, act_dim)，范围 [-1, 1]；ActionManager 会再乘以 scale
            actions = 2.0 * torch.rand(env.num_envs, act_dim, device=env.device) - 1.0
            obs, reward, terminated, truncated, _extras = env.step(actions)
            done: Tensor = terminated | truncated
        if step % 100 == 0:
            mean_reward = reward.mean().item()
            num_done = int(done.sum().item())
            print(f"step {step:5d} | 平均奖励 {mean_reward:+.3f} | 本步结束的环境数 {num_done}")
        step += 1

    env.close()


if __name__ == "__main__":
    main()
    SIMULATION_APP.close()
```

运行（在 IsaacLab 目录下）：

```bash
./isaaclab.sh -p /path/to/rl_tutorial/ch7_random_agent_isaac.py --num_envs 64
```

预期会打印出类似：

```
观测字典的键: ['policy']
policy 观测形状: (64, 4)
环境数: 64，动作维度: 1，设备: cuda:0
每步仿真时长 step_dt = 0.0167 s，回合最长 300 步
step     0 | 平均奖励 ... | 本步结束的环境数 0
```

代码要点：

- **启动顺序**：`AppLauncher` 会启动 Omniverse Kit 应用，很多 `isaaclab.*` 模块在 import 时就依赖它。所以必须先解析参数、启动应用，再 import 其他模块。这违反了"import 放文件顶部"的常规（ruff 的 E402），所以在 `pyproject.toml` 里对 `*isaac*.py` 关闭了 E402。
- **`if TYPE_CHECKING:` 里的 import**：只给类型检查器看，运行时不执行，所以可以放在文件顶部而不违反启动顺序。
- **`import isaaclab_tasks  # noqa: F401  # pyright: ignore[reportUnusedImport]`**：这个 import 看起来"没用到"，其实是为了触发任务注册。两条注释分别告诉 ruff 和 basedpyright "我是故意的"。
- **`.unwrapped`**：`gym.make` 返回的是被若干 wrapper 包着的环境，`.unwrapped` 取出最里面的 `ManagerBasedRLEnv`，它的 `step` / `reset` 有完整的类型注释。
- **`torch.inference_mode()`**：比 `no_grad` 更彻底地关闭自动求导，适合纯推理。
- **关键观察**：`env.step(actions)` 一次调用，**64 个环境同时前进一步**，返回的是批量张量。这和第 5 章 `VecCartPole` 的接口完全相同，只是没有 Python for 循环。

### ✅ 本章检查点

- [ ] 找到 Cartpole 的配置文件，指出 5 个奖励项各自的作用和类别
- [ ] 能算出 Cartpole 每回合最多多少步，并说出依据
- [ ] 理解 `terminated` 与 `time_out` 的区别，以及它们在配置里分别对应哪一项
- [ ] 成功运行 7.7 的脚本并打印出观测形状

---

## 第 8 章 动手实验：改奖励，看行为变化

> 这是整套教程**最重要的一章**。奖励设计决定了机器人"学成什么样"。

### 8.1 不改源码也能改配置：命令行覆盖

Isaac Lab 的训练脚本支持 Hydra 风格的命令行覆盖：在命令末尾写 `env.<配置路径>=<值>` 或 `agent.<配置路径>=<值>`，就能临时修改任意配置项，**不用改任何文件**：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Cartpole-v0 --headless \
    --run_name no_terminating_penalty \
    env.rewards.terminating.weight=0.0
```

- 路径和第 7 章配置类的属性一一对应：`env.rewards.terminating.weight` 就是 `CartpoleEnvCfg().rewards.terminating.weight`
- `--run_name` 会追加到日志目录名后面，方便在 TensorBoard 里区分不同实验
- 本次实际生效的完整配置会保存在日志目录的 `params/env.yaml` 里，可以打开确认

> 如果你的 Isaac Lab 版本不支持命令行覆盖，就直接改 `cartpole_env_cfg.py`（改之前先备份：`cp cartpole_env_cfg.py cartpole_env_cfg.py.bak`）。

**通用步骤**：

1. 写下你的**假设**（改了之后会发生什么？）
2. 用命令行覆盖重新训练（Cartpole 只要 1–2 分钟）
3. `play.py --load_run <目录名>` 回放，**用眼睛看**行为
4. 在 TensorBoard 里对比 `Episode_Reward/*` 各项曲线
5. 填写实验记录表，判断假设是否成立

### 实验 1：删掉终止惩罚

- 命令：`env.rewards.terminating.weight=0.0`
- 假设：杆倒下不再"痛"，学习会更慢或更不稳
- 记录：`Mean episode length` 达到 300 所需的迭代次数，与原始配置对比

### 实验 2：去掉杆角度奖励（只看"活着"）

- 命令：`env.rewards.pole_pos.weight=0.0`
- 思考：Isaac Lab 的 Cartpole **只在小车出界时才判失败**，杆倒了并不会结束回合。那么没有 `pole_pos` 之后，智能体还有动力把杆立起来吗？
- 观察：杆是不是不再笔直，甚至直接耷拉着？

### 实验 3：加大正则惩罚

- 命令：`env.rewards.cart_vel.weight=-0.1 env.rewards.pole_vel.weight=-0.05`（各乘以 10）
- 观察：动作是不是变得保守、缓慢？是否反而更难把杆扶起来？
- 再试试乘以 100，看看会不会出现"一动不动最划算"的局面

### 实验 4：设计一个新任务目标（让小车停在 x = 1.5 处）

这次要写代码，并且用**注册新任务**的规范方式，而不是改原任务：

**第 1 步**：把第 7 章 `ch7_rewards_isaac.py` 里的 `cart_target_bonus` 函数追加到
`source/isaaclab_tasks/isaaclab_tasks/manager_based/classic/cartpole/mdp/rewards.py`。

**第 2 步**：在 `cartpole/` 目录下新建 `cartpole_target_env_cfg.py`：

```python
"""第 8 章：在不改动原任务的前提下，派生一个"小车停到 x=1.5"的新任务。

放到：source/.../classic/cartpole/cartpole_target_env_cfg.py
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.classic.cartpole import mdp
from isaaclab_tasks.manager_based.classic.cartpole.cartpole_env_cfg import (
    CartpoleEnvCfg,
    RewardsCfg,
)


@configclass
class CartpoleTargetRewardsCfg(RewardsCfg):
    """继承原来的 5 项奖励，再加一项"靠近目标位置"。"""

    cart_target: RewTerm = RewTerm(
        func=mdp.cart_target_bonus,  # 第 7 章写进 mdp/rewards.py 的函数
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "target": 1.5,
            "std": 0.5,
        },
    )


@configclass
class CartpoleTargetEnvCfg(CartpoleEnvCfg):
    """与 CartpoleEnvCfg 完全相同，只是把奖励配置换成带目标项的版本。"""

    # 声明类型仍写父类的 RewardsCfg（与父类保持一致），默认值换成子类实例
    rewards: RewardsCfg = CartpoleTargetRewardsCfg()
```

这里用了 dataclass 继承的两个技巧：`CartpoleTargetRewardsCfg` 继承原来的 5 项奖励再加一项；`CartpoleTargetEnvCfg` 只把 `rewards` 字段的默认值换掉，其余全部沿用父类。类型仍然声明为父类的 `RewardsCfg`，这样 basedpyright 不会报"子类改变了属性类型"（`reportIncompatibleVariableOverride`）。

**第 3 步**：在 `cartpole/__init__.py` 末尾追加注册：

```python
"""第 8 章：把新任务追加注册到 cartpole/__init__.py 末尾。"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Cartpole-Target-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cartpole_target_env_cfg:CartpoleTargetEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:CartpolePPORunnerCfg",
    },
)
```

**第 4 步**：训练与回放：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Cartpole-Target-v0 --headless
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Cartpole-Target-v0 --num_envs 32
```

- 观察：杆立住的同时，小车是否会移动到 x = 1.5 处？
- 思考：如果把目标奖励权重设得很大（比如 `env.rewards.cart_target.weight=20.0`），杆会怎样？
- 思考：`std` 从 0.5 改成 0.1，奖励变"尖"了，训练会更容易还是更难？（提示：离目标远时梯度信号几乎为 0）

### 实验 5：感受 Reward Hacking（奖励漏洞）

- 命令：只保留 `alive`，其余全部置 0：
  ```bash
  ... env.rewards.terminating.weight=0.0 env.rewards.pole_pos.weight=0.0 \
      env.rewards.cart_vel.weight=0.0 env.rewards.pole_vel.weight=0.0
  ```
- 观察：智能体学会了什么？`Mean episode length` 很可能很快到满分 300，但杆在干什么？
- **结论**：智能体会最大化你**写出来的**奖励，而不是你**心里想的**奖励。"活着"在这个环境里只意味着"小车别出界"，和"杆立着"没有任何关系。

### 实验记录表

| 实验 | 修改内容 | 假设 | 收敛迭代数 | 最终 Mean reward | 最终 episode length | 行为描述 | 与假设是否一致 |
|---|---|---|---|---|---|---|---|
| 基线 | 无 | — | | | | | — |
| 1 | `terminating=0` | | | | | | |
| 2 | `pole_pos=0` | | | | | | |
| 3 | 正则 ×10 | | | | | | |
| 4 | 新增 `cart_target` | | | | | | |
| 5 | 只留 `alive` | | | | | | |

> **注意**：改了奖励之后，不同实验的 `Mean reward` **不能直接比较**（奖励的定义都变了）。要比较就看行为本身，或者看你关心的那个奖励项的曲线（例如 `Episode_Reward/pole_pos`）。

### ✅ 本章检查点

- [ ] 至少完成 3 个实验并填写记录表
- [ ] 完成实验 4，成功注册并训练 `Isaac-Cartpole-Target-v0`
- [ ] 能用自己的话解释什么是 reward hacking，并举出实验 2 或实验 5 中的例子

---

## 第 9 章 进阶：让四足机器人学会走路

现在换一个真正的机器人任务：ANYmal-D 四足机器人在平地上按指令速度行走。

### 9.1 先理解这个任务

| 要素 | 内容 |
|---|---|
| 指令 | 每隔几秒随机采样一个目标速度：前进速度 $v_x$、侧向速度 $v_y$、转向角速度 $\omega_z$ |
| 动作 | 12 维：4 条腿 × 3 个关节的**目标角度偏移**（`JointPositionActionCfg`，scale 0.5，再由底层 PD 控制器转成力矩） |
| 终止 | 机身（base）触地 = 失败；超时（20 秒）= 截断 |
| 网络 | rsl_rl 默认 `[128, 128, 128]`，ELU 激活 |

**观测（平地版共 48 维）**：

| 观测项 | 维度 | 为什么需要它 |
|---|---|---|
| 机身线速度 | 3 | 知道自己走多快，才能跟踪速度指令 |
| 机身角速度 | 3 | 知道自己在不在转 |
| 重力在机身坐标系下的投影 | 3 | 知道自己是正着还是歪着（相当于"内耳"） |
| 速度指令 | 3 | 知道要往哪走 |
| 12 个关节位置（相对默认姿态） | 12 | 知道腿现在的样子 |
| 12 个关节速度 | 12 | 知道腿在往哪动（马尔可夫性！） |
| 上一步的动作 | 12 | 让策略知道自己刚才发了什么指令，便于输出平滑的动作 |

**奖励**（下表是 `velocity_env_cfg.py` 与 ANYmal-D 平地配置里的典型权重，**以你本地文件为准**）：

| 奖励项 | 典型权重 | 类别 | 含义 |
|---|---|---|---|
| `track_lin_vel_xy_exp` | +1.0 | 主任务 | 水平速度跟踪指令，$\exp(-\|v - v^*\|^2/\sigma^2)$ |
| `track_ang_vel_z_exp` | +0.5 | 主任务 | 转向角速度跟踪指令 |
| `feet_air_time` | 正 | 塑形 | 鼓励脚抬起来迈步，而不是拖着走 |
| `lin_vel_z_l2` | −2.0 | 正则 | 别上下颠 |
| `ang_vel_xy_l2` | −0.05 | 正则 | 别前后左右晃 |
| `flat_orientation_l2` | 负（平地版） | 正则 | 机身保持水平 |
| `dof_torques_l2` | 很小的负数 | 正则 | 省力 |
| `dof_acc_l2` | 很小的负数 | 正则 | 关节加速度别太大 |
| `action_rate_l2` | −0.01 | 正则 | 相邻两步动作别跳变，步态平滑 |
| `undesired_contacts` | −1.0 | 惩罚 | 大腿等部位别碰地 |

可以看到和 Cartpole 一样分三类，只是正则项多得多——**真实机器人不只要"做到"，还要做得平滑、省力、不伤硬件**。

### 9.2 训练

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Anymal-D-v0 \
    --num_envs 4096 \
    --headless
```

> 任务名中的机器人型号可能随版本变化（如 Anymal-C / Anymal-D），请先用 `list_envs.py` 确认。显存不够就把 `--num_envs` 降到 2048 或 1024。

训练时长取决于 GPU，通常**十几到几十分钟**能看到机器人学会走路。

### 9.3 观察训练的阶段

| 阶段 | 行为 | TensorBoard 上的迹象 |
|---|---|---|
| 初期 | 站不稳，频繁摔倒，回合很短 | `Mean episode length` 很小；`Episode_Termination/base_contact` 很高 |
| 中期 | 学会站立，开始挪动，但步态怪异 | 回合长度接近上限；`track_lin_vel_xy_exp` 开始上升 |
| 后期 | 稳定的小跑步态，能准确跟踪速度指令 | 跟踪奖励趋于平稳；`action_rate_l2` 等惩罚的绝对值下降 |

在 TensorBoard 里可以单独看**每个奖励项的曲线**（`Episode_Reward/...`）和**每种终止原因的比例**（`Episode_Termination/...`），能看清机器人是先学会"不摔倒"、再学会"跟踪速度"、最后学会"走得省力"。

### 9.4 回放

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-Anymal-D-Play-v0 \
    --num_envs 50
```

> 很多任务都有一个 `-Play` 版本：环境更少、关闭了随机推搡等扰动，方便观察。如果你的版本里没有，就用训练时的任务名。

### 9.5 修改奖励权重的两种方式

**方式一（快速实验）**：命令行覆盖，和第 8 章一样：

```bash
... --task Isaac-Velocity-Flat-Anymal-D-v0 --headless --run_name smooth \
    env.rewards.action_rate_l2.weight=-0.05
```

**方式二（长期保留）**：继承原配置，再按第 8 章的方法注册一个新任务名：

```python
"""第 9 章：通过继承修改 ANYmal-D 平地行走任务的奖励权重（不改原文件）。"""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.flat_env_cfg import (
    AnymalDFlatEnvCfg,
)
from typing_extensions import override


@configclass
class AnymalDFlatSmoothEnvCfg(AnymalDFlatEnvCfg):
    """动作变化率惩罚加大 5 倍：预期步态更平滑，但速度跟踪可能变差。"""

    @override
    def __post_init__(self) -> None:
        """在父类设置完所有权重之后再覆盖。"""
        super().__post_init__()
        self.rewards.action_rate_l2.weight *= 5.0
```

注意这里的 `__post_init__` 必须**先调用** `super().__post_init__()`：父类就是在它自己的 `__post_init__` 里设置各项权重的，顺序反了你的修改会被覆盖。`@override` 装饰器（来自 `typing_extensions`）告诉 basedpyright "我是有意重写父类方法"，如果父类里根本没有这个方法，它会报错——可以防止拼错方法名。

### 9.6 思考题

1. 为什么对"动作变化率"和"关节力矩"加惩罚？没有它们会怎样？（提示：仿真里的电机不会过热，真机会）
2. 为什么要在重置时随机化初始姿态、定期推机器人一把？（提示：Domain Randomization）
3. 这个任务的奖励有十来项，如果你是设计者，调权重的顺序应该是什么？（提示：先让主任务能学会，再逐步加正则）
4. 观测里为什么有"重力投影"而没有"机身的绝对位置"？

### 9.7 Sim-to-Real：为什么仿真里学的东西能搬到真机

仿真与现实存在差距（摩擦、延迟、电机特性、传感器噪声……）。解决思路是**域随机化**：

- 训练时随机化：摩擦系数、机身质量、电机强度、传感器噪声、地面起伏
- 随机推搡：训练策略对扰动的鲁棒性
- 策略在各种"不完美世界"中都能走稳，现实对它来说只是"又一种随机情况"

这在 Isaac Lab 里通过 `EventCfg` 配置，例如：

| 事件 | `mode` | 作用 |
|---|---|---|
| `randomize_rigid_body_material` | `startup` | 随机化脚与地面的摩擦系数 |
| `randomize_rigid_body_mass` | `startup` | 给机身加减一些质量 |
| `reset_root_state_uniform` | `reset` | 随机初始位置、朝向、速度 |
| `push_by_setting_velocity` | `interval` | 每隔 10–15 秒随机推一把 |

此外，`ObservationsCfg.PolicyCfg` 里给各观测项加的 `noise=...` 模拟传感器噪声（`enable_corruption=True` 时生效）。

### ✅ 本章检查点

- [ ] 成功训练并回放行走策略
- [ ] 在 TensorBoard 里指出至少 3 个奖励项的曲线并解释趋势
- [ ] 用命令行覆盖改一项奖励权重，描述步态的变化

---

## 第 10 章 把你自己的 PPO 接入 Isaac Lab（挑战）

> 选做。完成后你就真正打通了"理论 → 工程"。

### 10.1 离散 → 连续：策略分布要改

CartPole 是**离散**动作（左/右），用 `Categorical`。Isaac Lab 的动作是**连续**向量，用**对角高斯分布**：

$$\pi_\theta(a|s) = \prod_{i=1}^{d}\mathcal{N}\big(a_i;\ \mu_\theta(s)_i,\ \sigma_i^2\big)$$

- 均值 $\mu_\theta(s)$ 由网络输出
- 标准差 $\sigma$ 是**与状态无关**的可学习参数（每个动作维度一个），初值 1.0；训练中它逐渐变小，就是终端里的 `Mean action noise std`
- 各维度独立，所以联合 log 概率 = 各维 log 概率**求和**：$\log\pi(a|s) = \sum_i \log\mathcal{N}(a_i;\mu_i,\sigma_i^2)$。熵同理。忘了 `.sum(-1)` 是最常见的 bug 之一。

### 10.2 改造清单

| 第 5 章 | 第 10 章 | 原因 |
|---|---|---|
| `Categorical(logits=...)` | `Normal(mean, std)` | 连续动作 |
| `log_prob`、`entropy` 形状 `(B,)` | 对最后一维 `.sum(-1)` | 多维动作各维独立 |
| `actions` 是 `long`，形状 `(T, N)` | `float`，形状 `(T, N, act_dim)` | |
| `VecCartPole` 的 for 循环 | 一次 `env.step(actions)` | GPU 并行 |
| 缓冲区在 CPU | **所有缓冲区 `device=env.device`** | 数据不出 GPU |
| `obs` 直接是张量 | `obs = obs_dict["policy"]` | Isaac Lab 观测是分组字典 |
| 截断时用 `V(final_obs)` | 用 `V(s_t)` 近似 | Isaac Lab 已自动 reset，拿不到最后一帧 |
| 学习率线性衰减 | 按 KL 自适应 | 与 rsl_rl 一致，适合长时间训练 |
| `Tanh`、64 宽 | `ELU`、`[32, 32]` | 与 rsl_rl 的 Cartpole 配置一致 |

**KL 自适应学习率**（rsl_rl 的 `schedule="adaptive"`）：每个 minibatch 估计一次新旧策略的 KL 散度，

- KL > 2 × `desired_kl`：这一步走太远了 → 学习率 ÷ 1.5
- KL < 0.5 × `desired_kl`：走得太保守 → 学习率 × 1.5

这样不需要手动调学习率衰减曲线，学习率会自动维持在"每次更新恰好改变策略一点点"的水平。（rsl_rl 用的是两个高斯分布之间 KL 的精确公式，这里用第 5 章的近似 KL，思路相同。）

**价值损失裁剪**（rsl_rl 的 `use_clipped_value_loss=True`）：和策略裁剪同样的思路，限制 Critic 的预测一次不要变化超过 $\epsilon$：

$$L_V = \max\Big((V_\phi - R)^2,\ \big(V_{old} + \mathrm{clip}(V_\phi - V_{old}, -\epsilon, \epsilon) - R\big)^2\Big)$$

### 10.3 完整代码

新建 `ch10_ppo_isaaclab.py`（与 `common.py` 放在同一目录，它会 import 其中的 `MLP`）：

```python
"""第 10 章：用自己手写的 PPO（连续动作版）训练 Isaac Lab 的 Cartpole。

运行（在 IsaacLab 仓库根目录）：
    # 训练
    ./isaaclab.sh -p /path/to/rl_tutorial/ch10_ppo_isaaclab.py --headless
    # 回放
    ./isaaclab.sh -p /path/to/rl_tutorial/ch10_ppo_isaaclab.py --num_envs 32 \
        --checkpoint my_ppo_isaac_cartpole.pt

与第 5 章相比，算法完全相同，只改了四件事：
    1. Categorical → Normal（连续动作）
    2. 所有缓冲区放在 GPU 上（device=env.device）
    3. 环境 step 一次就推进全部 num_envs 个环境，并在内部自动 reset
    4. 学习率按 KL 自适应调整（与 rsl_rl 的 schedule="adaptive" 思路一致）
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

from isaaclab.app import AppLauncher

if TYPE_CHECKING:  # 只在类型检查时导入，运行时不执行，所以不受"先启动应用"的限制
    from collections.abc import Sequence

    from isaaclab.envs import ManagerBasedRLEnv, VecEnvObs


class Args(argparse.Namespace):
    """命令行参数及其类型。device / headless 由 AppLauncher 添加。"""

    task: str = "Isaac-Cartpole-v0"
    num_envs: int = 4096
    max_iterations: int = 150
    seed: int = 42
    checkpoint: Path | None = None  # 给出就进入"回放模式"
    device: str = "cuda:0"
    headless: bool = False


def parse_args() -> Args:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="手写 PPO × Isaac Lab")
    parser.add_argument("--task", type=str, default=Args.task)
    parser.add_argument("--num_envs", type=int, default=Args.num_envs)
    parser.add_argument("--max_iterations", type=int, default=Args.max_iterations)
    parser.add_argument("--seed", type=int, default=Args.seed)
    parser.add_argument("--checkpoint", type=Path, default=None, help="回放此模型")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args(namespace=Args())


ARGS = parse_args()
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app

# ---- 以下 import 必须在仿真应用启动之后 ----
import gymnasium as gym
import isaaclab_tasks  # noqa: F401  # pyright: ignore[reportUnusedImport]  # 触发任务注册
import torch
from isaaclab_tasks.utils import parse_env_cfg
from torch import Tensor, nn
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
from typing_extensions import Self

from common import MLP

# ============================================================================
# 超参数：默认值与 Isaac Lab 自带的 CartpolePPORunnerCfg 保持一致
# ============================================================================


@dataclass(frozen=True)
class IsaacPPOConfig:
    """PPO 超参数。注意 num_steps 只有 16：环境多，所以 rollout 可以很短。"""

    num_steps: int = 16  # ↔ num_steps_per_env
    learning_rate: float = 1e-3  # 初始学习率，之后按 KL 自适应
    desired_kl: float = 0.01  # 目标 KL；实际 KL 偏离太多就调学习率
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 5  # ↔ num_learning_epochs
    num_minibatches: int = 4  # ↔ num_mini_batches
    clip_eps: float = 0.2  # ↔ clip_param
    clip_value_loss: bool = True  # ↔ use_clipped_value_loss
    ent_coef: float = 0.005  # ↔ entropy_coef
    vf_coef: float = 1.0  # ↔ value_loss_coef
    max_grad_norm: float = 1.0
    hidden_dims: tuple[int, ...] = (32, 32)  # ↔ actor_hidden_dims / critic_hidden_dims
    init_noise_std: float = 1.0  # ↔ init_noise_std
    save_path: Path = Path("my_ppo_isaac_cartpole.pt")
    log_dir: Path = Path("runs")


CFG = IsaacPPOConfig()


# ============================================================================
# 网络：对角高斯策略 + 价值网络
# ============================================================================


class PolicyOutput(NamedTuple):
    """采样/评估结果。action 形状 (B, act_dim)，其余 (B,)。"""

    action: Tensor
    log_prob: Tensor
    entropy: Tensor
    value: Tensor


class GaussianActorCritic(nn.Module):
    """策略输出高斯分布的均值；标准差是与状态无关的可学习参数。"""

    def __init__(
        self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int], init_noise_std: float
    ) -> None:
        """机器人 RL 里常用 ELU 激活。"""
        super().__init__()
        self.actor_mean: MLP = MLP(obs_dim, hidden_dims, act_dim, nn.ELU, out_gain=0.01)
        self.critic: MLP = MLP(obs_dim, hidden_dims, 1, nn.ELU, out_gain=1.0)
        # 存 log(std) 而不是 std：保证 std = exp(log_std) 永远为正
        self.log_std: nn.Parameter = nn.Parameter(torch.full((act_dim,), math.log(init_noise_std)))

    def get_value(self, obs: Tensor) -> Tensor:
        """V(s)，(B, obs_dim) → (B,)。"""
        return self.critic(obs).squeeze(-1)

    def distribution(self, obs: Tensor) -> Normal:
        """π(·|s)：每个动作维度一个独立的高斯分布。"""
        mean = self.actor_mean(obs)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def get_action_and_value(self, obs: Tensor, action: Tensor | None = None) -> PolicyOutput:
        """与第 5 章同名函数完全对应，只是 log_prob / entropy 要对动作维度求和。"""
        dist = self.distribution(obs)
        if action is None:
            action = dist.sample()
        return PolicyOutput(
            action=action,
            # 各维度独立 ⇒ 联合概率 = 各维概率之积 ⇒ log 概率 = 各维 log 概率之和
            log_prob=dist.log_prob(action).sum(-1),
            entropy=dist.entropy().sum(-1),
            value=self.get_value(obs),
        )


# ============================================================================
# 工具：观测提取、回合统计、GPU 缓冲区
# ============================================================================


def get_policy_obs(obs: VecEnvObs) -> Tensor:
    """Isaac Lab 的观测是 {组名: 张量} 字典，策略只看 "policy" 组。"""
    policy_obs = obs["policy"]
    if not isinstance(policy_obs, Tensor):
        msg = "期望 obs['policy'] 是拼接好的张量（concatenate_terms=True）"
        raise TypeError(msg)
    return policy_obs


class EpisodeTracker:
    """在 GPU 上累计每个环境的回合回报与长度，回合结束时记录下来。"""

    def __init__(self, num_envs: int, device: str, window: int = 100) -> None:
        """window：统计最近多少个结束的回合。"""
        self.returns: Tensor = torch.zeros(num_envs, device=device)
        self.lengths: Tensor = torch.zeros(num_envs, device=device)
        self.recent_returns: deque[float] = deque(maxlen=window)
        self.recent_lengths: deque[float] = deque(maxlen=window)

    def update(self, reward: Tensor, done: Tensor) -> None:
        """reward、done 形状都是 (num_envs,)。"""
        self.returns += reward
        self.lengths += 1
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self.recent_returns.extend(cast("list[float]", self.returns[done_ids].tolist()))
            self.recent_lengths.extend(cast("list[float]", self.lengths[done_ids].tolist()))
            self.returns[done_ids] = 0.0
            self.lengths[done_ids] = 0.0

    def mean_return(self) -> float:
        """最近若干回合的平均回报。"""
        return statistics.mean(self.recent_returns) if self.recent_returns else 0.0

    def mean_length(self) -> float:
        """最近若干回合的平均长度（步数）。"""
        return statistics.mean(self.recent_lengths) if self.recent_lengths else 0.0


@dataclass
class GpuRollout:
    """形状 (T, N, ...) 的采样缓冲区，全部常驻 GPU。"""

    obs: Tensor  # (T, N, obs_dim)
    actions: Tensor  # (T, N, act_dim)  float，连续动作
    log_probs: Tensor  # (T, N)
    rewards: Tensor  # (T, N)
    dones: Tensor  # (T, N)
    values: Tensor  # (T, N)

    @classmethod
    def empty(cls, num_steps: int, num_envs: int, obs_dim: int, act_dim: int, device: str) -> Self:
        """在 device 上分配全零缓冲区。"""
        shape = (num_steps, num_envs)
        return cls(
            obs=torch.zeros((*shape, obs_dim), device=device),
            actions=torch.zeros((*shape, act_dim), device=device),
            log_probs=torch.zeros(shape, device=device),
            rewards=torch.zeros(shape, device=device),
            dones=torch.zeros(shape, device=device),
            values=torch.zeros(shape, device=device),
        )


# ============================================================================
# PPO 三阶段
# ============================================================================


def collect_rollout(
    env: ManagerBasedRLEnv,
    agent: GaussianActorCritic,
    buf: GpuRollout,
    obs: Tensor,
    tracker: EpisodeTracker,
) -> Tensor:
    """采样 T 步。env.step 一次调用推进全部 N 个环境，没有任何 Python for 循环遍历环境。"""
    for t in range(buf.obs.shape[0]):
        with torch.no_grad():
            out = agent.get_action_and_value(obs)
        obs_dict, reward, terminated, truncated, _extras = env.step(out.action)
        done = terminated | truncated
        tracker.update(reward, done)

        # 截断 bootstrap：Isaac Lab 在 step 内部已经自动 reset，拿不到"最后一帧"，
        # 所以与 rsl_rl 一样用当前状态的 V(s_t) 近似 V(s_{t+1})。
        reward = reward + CFG.gamma * out.value * truncated.float()

        buf.obs[t] = obs
        buf.actions[t] = out.action
        buf.log_probs[t] = out.log_prob
        buf.values[t] = out.value
        buf.rewards[t] = reward
        buf.dones[t] = done.float()
        obs = get_policy_obs(obs_dict)
    return obs


def compute_gae(
    buf: GpuRollout, next_value: Tensor, gamma: float, gae_lambda: float
) -> tuple[Tensor, Tensor]:
    """与第 5 章的 compute_gae 一字不差，只是张量在 GPU 上。"""
    num_steps = buf.rewards.shape[0]
    advantages = torch.zeros_like(buf.rewards)
    last_gae = torch.zeros_like(next_value)
    for t in reversed(range(num_steps)):
        next_val = next_value if t == num_steps - 1 else buf.values[t + 1]
        not_done = 1.0 - buf.dones[t]
        delta = buf.rewards[t] + gamma * next_val * not_done - buf.values[t]
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        advantages[t] = last_gae
    return advantages, advantages + buf.values


class UpdateStats(NamedTuple):
    """一次更新的平均统计量。"""

    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    learning_rate: float


def ppo_update(
    agent: GaussianActorCritic,
    optimizer: torch.optim.Optimizer,
    buf: GpuRollout,
    advantages: Tensor,
    returns: Tensor,
) -> UpdateStats:
    """K 个 epoch 的 minibatch 更新，外加 KL 自适应学习率。"""
    cfg = CFG
    b_obs = buf.obs.reshape(-1, buf.obs.shape[-1])
    b_act = buf.actions.reshape(-1, buf.actions.shape[-1])
    b_logp = buf.log_probs.reshape(-1)
    b_val = buf.values.reshape(-1)
    b_ret = returns.reshape(-1)
    b_adv = advantages.reshape(-1)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)  # 在整个 batch 上标准化

    batch_size = b_obs.shape[0]
    minibatch_size = batch_size // cfg.num_minibatches
    records: dict[str, list[float]] = {name: [] for name in UpdateStats._fields}

    for _epoch in range(cfg.update_epochs):
        perm = torch.randperm(batch_size, device=b_obs.device)
        for start in range(0, batch_size, minibatch_size):
            mb = perm[start : start + minibatch_size]
            out = agent.get_action_and_value(b_obs[mb], b_act[mb])
            log_ratio = out.log_prob - b_logp[mb]
            ratio = log_ratio.exp()

            # ---- KL 自适应学习率：KL 太大就减速，太小就加速 ----
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
            lr = cast("float", optimizer.param_groups[0]["lr"])
            if approx_kl > 2.0 * cfg.desired_kl:
                lr = max(1e-5, lr / 1.5)
            elif 0.0 < approx_kl < 0.5 * cfg.desired_kl:
                lr = min(1e-2, lr * 1.5)
            for group in optimizer.param_groups:
                group["lr"] = lr

            # ---- 策略损失（与第 5 章相同）----
            adv = b_adv[mb]
            policy_loss = torch.max(
                -adv * ratio, -adv * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            ).mean()

            # ---- 价值损失：可选"裁剪"，防止 critic 一步变化太大 ----
            if cfg.clip_value_loss:
                v_clipped = b_val[mb] + (out.value - b_val[mb]).clamp(-cfg.clip_eps, cfg.clip_eps)
                value_loss = torch.max(
                    (out.value - b_ret[mb]).square(), (v_clipped - b_ret[mb]).square()
                ).mean()
            else:
                value_loss = (out.value - b_ret[mb]).square().mean()

            entropy = out.entropy.mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

            records["policy_loss"].append(policy_loss.item())
            records["value_loss"].append(value_loss.item())
            records["entropy"].append(entropy.item())
            records["approx_kl"].append(approx_kl)
            records["learning_rate"].append(lr)

    return UpdateStats(**{name: statistics.mean(vals) for name, vals in records.items()})


# ============================================================================
# 训练 / 回放
# ============================================================================


def make_env() -> ManagerBasedRLEnv:
    """按命令行参数创建 Isaac Lab 环境。"""
    env_cfg = parse_env_cfg(ARGS.task, device=ARGS.device, num_envs=ARGS.num_envs)
    env_cfg.seed = ARGS.seed
    return cast("ManagerBasedRLEnv", gym.make(ARGS.task, cfg=env_cfg).unwrapped)


def train(env: ManagerBasedRLEnv) -> None:
    """训练主循环。"""
    cfg = CFG
    torch.manual_seed(ARGS.seed)
    device = env.device
    obs = get_policy_obs(env.reset()[0])
    obs_dim = obs.shape[-1]
    act_dim = env.action_manager.total_action_dim

    agent = GaussianActorCritic(obs_dim, act_dim, cfg.hidden_dims, cfg.init_noise_std).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate)
    buf = GpuRollout.empty(cfg.num_steps, env.num_envs, obs_dim, act_dim, device)
    tracker = EpisodeTracker(env.num_envs, device)
    writer = SummaryWriter(str(cfg.log_dir / f"isaac_ppo_{int(time.time())}"))
    print(f"obs_dim={obs_dim} act_dim={act_dim} num_envs={env.num_envs} device={device}")

    start = time.perf_counter()
    for it in range(ARGS.max_iterations):
        obs = collect_rollout(env, agent, buf, obs, tracker)
        with torch.no_grad():
            next_value = agent.get_value(obs)
        advantages, returns = compute_gae(buf, next_value, cfg.gamma, cfg.gae_lambda)
        stats = ppo_update(agent, optimizer, buf, advantages, returns)

        step = (it + 1) * cfg.num_steps * env.num_envs
        writer.add_scalar("train/mean_reward", tracker.mean_return(), step)
        writer.add_scalar("train/mean_episode_length", tracker.mean_length(), step)
        writer.add_scalar("loss/policy", stats.policy_loss, step)
        writer.add_scalar("loss/value", stats.value_loss, step)
        writer.add_scalar("policy/entropy", stats.entropy, step)
        writer.add_scalar("policy/noise_std", agent.log_std.exp().mean().item(), step)
        writer.add_scalar("policy/learning_rate", stats.learning_rate, step)
        fps = int(step / (time.perf_counter() - start))
        fields = [
            f"iter {it + 1:4d}/{ARGS.max_iterations}",
            f"reward {tracker.mean_return():8.2f}",
            f"ep_len {tracker.mean_length():6.1f}",
            f"v_loss {stats.value_loss:8.4f}",
            f"kl {stats.approx_kl:.4f}",
            f"lr {stats.learning_rate:.1e}",
            f"{fps} steps/s",
        ]
        print(" | ".join(fields))

    torch.save(agent.state_dict(), cfg.save_path)
    writer.close()
    print(f"模型已保存到 {cfg.save_path}")


def play(env: ManagerBasedRLEnv, checkpoint: Path) -> None:
    """回放：用高斯分布的均值作为确定性动作。"""
    cfg = CFG
    obs = get_policy_obs(env.reset()[0])
    act_dim = env.action_manager.total_action_dim
    agent = GaussianActorCritic(obs.shape[-1], act_dim, cfg.hidden_dims, cfg.init_noise_std)
    state = cast("dict[str, Tensor]", torch.load(checkpoint, weights_only=True))
    agent.load_state_dict(state)
    agent.to(env.device).eval()
    while SIMULATION_APP.is_running():
        with torch.inference_mode():
            obs_dict = env.step(agent.actor_mean(obs))[0]
            obs = get_policy_obs(obs_dict)


def main() -> None:
    """根据是否给了 --checkpoint 决定训练还是回放。"""
    env = make_env()
    if ARGS.checkpoint is None:
        train(env)
    else:
        play(env, ARGS.checkpoint)
    env.close()


if __name__ == "__main__":
    main()
    SIMULATION_APP.close()
```

### 10.4 运行

```bash
cd /path/to/IsaacLab
# 训练（约 1–3 分钟，取决于 GPU）
./isaaclab.sh -p /path/to/rl_tutorial/ch10_ppo_isaaclab.py --headless
# 回放
./isaaclab.sh -p /path/to/rl_tutorial/ch10_ppo_isaaclab.py --num_envs 32 --checkpoint my_ppo_isaac_cartpole.pt
```

每次迭代打印一行，重点看 `ep_len`（最大 300）和 `reward` 是否上升、`lr` 是否在合理范围内自动调整。

### 10.5 常见坑

- **忘记 `.sum(-1)`**：`log_prob` 形状会变成 `(B, act_dim)`，和 `(B,)` 的优势相乘时被**静默广播**，不报错但结果完全错误。这正是类型注释和形状注释能帮你提前发现的问题。
- **设备不一致**：`RuntimeError: Expected all tensors to be on the same device`。检查网络是否 `.to(env.device)`、缓冲区是否用了 `device=`。
- **动作范围**：高斯采样的动作是无界的，Isaac Lab 的 `ActionManager` 会再乘 `scale`。Cartpole 不做裁剪也能训练（与 rsl_rl 默认行为一致）；对力矩敏感的机器人，可以在环境配置里设置动作裁剪。
- **回合自动重置**：Isaac Lab 的 `env.step` 内部会自动重置结束的环境，你**不需要**也**不应该**手动 reset。
- **原地修改环境返回的张量**：`env.step` 返回的奖励等张量可能是环境内部缓冲区的引用，下一步会被覆盖。本代码只做"拷贝进自己的缓冲区"和 `reward = reward + ...`（产生新张量），是安全的；不要写 `reward += ...`。
- **训练中不要用 `inference_mode` 包 `env.step` 再把结果存起来做反向传播**：inference tensor 不能参与自动求导。采样阶段用 `no_grad` 包网络前向即可。

### 10.6 验收标准

- [ ] 你自己的 PPO 在 `Isaac-Cartpole-v0` 上，平均回合长度达到与 rsl_rl 相近的水平（接近 300）
- [ ] 能解释为什么在 GPU 上实现的 PPO 比第 5 章快得多
- [ ] 代码通过 `ruff check` 和 `basedpyright`（指向 Isaac Lab 的 Python 解释器）
- [ ] 进阶：把 `--task` 换成 `Isaac-Velocity-Flat-Anymal-D-v0`，把 `hidden_dims` 改成 `(128, 128, 128)`、`num_steps` 改成 24，看看你的 PPO 能不能让四足机器人走起来

---

## 第 11 章 常见问题排查

### 11.1 RL 训练通用问题

| 现象 | 可能原因 | 排查方向 |
|---|---|---|
| 奖励完全不涨 | 奖励信号太稀疏 / 学习率不合适 / 优势全是噪声 | 先检查随机策略能否偶然拿到奖励；看 `explained_variance` 是否 > 0；调学习率 |
| 奖励先涨后崩 | 步长太大 / 策略熵崩塌 | 看 `approx_kl` 是否经常 > 0.05；减小学习率或 epoch 数；增大 `entropy_coef` |
| 价值损失爆炸 | 奖励尺度太大 | 缩放奖励、确认做了优势标准化、开启价值损失裁剪 |
| 学到奇怪行为 | Reward Hacking | 检查每个奖励项曲线，补充惩罚项或终止条件 |
| 结果无法复现 | 随机种子 / GPU 非确定性 | RL 本来方差就大，多跑几个 seed 看均值 |
| 训练很快就收敛到"呆站" | 惩罚项压过了任务奖励 | 降低正则项权重，或先只用主任务奖励训练 |
| 熵很快降到 0 | 探索不足 | 增大 `entropy_coef`；检查输出层初始化是否太大 |
| `explained_variance` ≤ 0 | Critic 没学到东西 | 检查 `returns` 的计算；检查 `dones` 是否错位；增大 `vf_coef` |

### 11.2 Isaac Lab 相关问题

| 现象 | 处理 |
|---|---|
| 启动卡住很久 | 首次启动要编译 shader 和缓存资源，耐心等待 |
| `CUDA out of memory` | 降低 `--num_envs`；关掉 `--video` |
| 没有窗口 / 画面黑 | 检查是否加了 `--headless`；检查显卡驱动是否满足 Isaac Sim 要求 |
| `ModuleNotFoundError: isaaclab...` | 要用 `./isaaclab.sh -p` 运行，或激活安装时创建的 conda 环境 |
| 自己脚本里 import 报错 | 必须**先** `AppLauncher(...)` 启动应用，再 import 其他 isaaclab 模块 |
| 找不到任务名 | 脚本里需要 `import isaaclab_tasks` 触发注册；用 `list_envs.py` 确认任务名 |
| 新注册的任务找不到 | 检查 `gym.register` 写在了任务目录的 `__init__.py` 里，且 `env_cfg_entry_point` 的模块路径、类名拼写正确 |
| 版本不匹配 | Isaac Sim 与 Isaac Lab 的版本必须对应，看官方兼容表 |
| 找不到训练脚本 | 不同版本脚本路径不同，用 `find scripts -name "train.py"` |
| 命令行覆盖 `env.xxx=...` 不生效 | 检查路径拼写；打开日志目录的 `params/env.yaml` 确认实际值 |

### 11.3 ruff / basedpyright 相关问题

| 现象 | 原因与处理 |
|---|---|
| `reportAny`：`model(x)` 的类型是 `Any` | `nn.Module.__call__` 返回 `Any`。用 `common.MLP`（重写了带类型的 `__call__`），或 `cast("Tensor", model(x))` |
| `reportUnknownVariableType`：`dist.log_prob(...)` | PyTorch 没给某些分布的方法写类型。用 `cast("Tensor", ...)` |
| `reportUnnecessaryCast` | 反过来：这个值已经有类型了，`cast` 多余，删掉即可 |
| `Import "torch" could not be resolved` | basedpyright 没找到你的虚拟环境。激活环境后运行，或加 `--pythonpath .venv/bin/python` |
| Isaac Lab 脚本报 `E402` | 已在 `pyproject.toml` 的 `per-file-ignores` 里对 `*isaac*.py` 关闭；文件名要包含 `isaac` |
| `RUF001/RUF003` 报中文标点 | 把字符加入 `allowed-confusables` |
| `PLR0913 Too many arguments` | 函数参数超过 5 个。把相关参数打包成 `dataclass`（例如 `PPOConfig`）传进去 |
| `FBT001` 布尔位置参数 | 改成仅限关键字参数：`def f(x: Tensor, *, normalize: bool)` |
| `TC002/TC003` 把 import 移到 `TYPE_CHECKING` | 这个 import 只在类型注释里用到。按提示移进 `if TYPE_CHECKING:` 块（需要 `from __future__ import annotations`） |

### 11.4 调试心法

1. **先让环境跑起来**（`zero_agent` / `random_agent`），再训练
2. **先小规模**（`--num_envs 64`、开 GUI 看）验证，再放大到 4096
3. **一次只改一个东西**，并记录下来
4. **看曲线，也要看回放**：数字好看不代表行为合理
5. **给核心函数写单元测试**（像 `test_gae.py` 那样），RL 的 bug 很少会让程序崩溃
6. **在注释里写清张量形状**，例如 `# (T, N, obs_dim)`，大部分 RL bug 是形状/广播错误

---

## 第 12 章 练习与作业

### 基础（必做）

1. 在 CartPole 上，不看教程自己重写 REINFORCE，画出训练曲线，并通过 `ruff check` 与 `basedpyright`
2. 完成第 5 章 PPO，并完成 5.11 中至少 2 个实验（每个实验至少 3 个种子）
3. 在 Isaac Lab 上训练 `Isaac-Cartpole-v0` 并回放
4. 完成第 8 章至少 3 个奖励实验，提交实验记录表

### 进阶（选做）

5. 在 Isaac Lab 中跑 `Isaac-Reach-Franka-v0`（机械臂到达目标），读它的奖励配置，说明每一项的作用和类别
6. 完成第 10 章：用自己的 PPO 训练 `Isaac-Cartpole-v0`
7. 在 ANYmal 任务里，修改一项奖励权重，报告对步态的影响（附回放截图或视频）
8. 为 Cartpole 设计一个新任务：让杆保持在 20° 倾斜角度。仿照 `cart_target_bonus` 写出奖励函数，按第 8 章的方法注册为 `Isaac-Cartpole-Tilt-v0` 并训练
9. 给第 3 章的 REINFORCE 加一个 Critic（价值网络）作为基线，对比加之前和之后的收敛速度（3 个种子）
10. 给 `ch5_ppo.py` 的 `VecCartPole.step` 和 `collect_rollout` 写单元测试：例如构造一个"第 3 步必定截断"的假环境，验证 bootstrap 被正确加到了奖励上

### 思考题

1. 如果你的奖励函数只有"到达终点 +1"，其他全是 0，训练会遇到什么问题？如何改进？
2. PPO 的 clip 为什么能起到"信任域"的作用？它和直接减小学习率有什么区别？
3. 为什么机器人 RL 里常用"短 rollout + 超多环境"，而不是"少量环境 + 长 rollout"？
4. 第 5 章如果把截断也当成终止（不做 bootstrap），Critic 学到的 $V(s)$ 会有什么偏差？
5. 为什么高斯策略的标准差通常设计成"与状态无关的参数"，而不是网络的另一个输出？

---

## 附录 术语表、代码清单与参考资料

### 术语表

| 术语 | 英文 | 解释 |
|---|---|---|
| 智能体 | Agent | 学习做决策的主体（这里是神经网络） |
| 马尔可夫决策过程 | MDP | 强化学习问题的数学模型 $(\mathcal{S},\mathcal{A},P,R,\gamma)$ |
| 策略 | Policy | 状态到动作（分布）的映射 |
| 回合 / 轨迹 | Episode / Trajectory | 从开始到结束的一次完整交互 / 其中的状态-动作-奖励序列 |
| 回报 | Return | 未来折扣奖励之和 |
| 价值函数 | Value Function | 某状态（或状态-动作）的期望回报 |
| 优势 | Advantage | 某动作比平均水平好多少 |
| TD 误差 | Temporal-Difference Error | $r + \gamma V(s') - V(s)$ |
| 广义优势估计 | GAE | TD 误差的指数加权和，用 $\lambda$ 平衡偏差与方差 |
| 自举 | Bootstrap | 用价值函数的估计代替尚未观察到的未来回报 |
| 终止 / 截断 | Terminated / Truncated | 任务真的结束 / 因时间限制被强行打断 |
| 同策略 | On-policy | 只用当前策略采集的数据来更新（PPO 属于此类） |
| 异策略 | Off-policy | 可复用旧策略的数据（如 SAC、DQN） |
| 重要性采样 | Importance Sampling | 用一个分布的样本估计另一个分布下的期望 |
| 熵 | Entropy | 策略的随机程度，越大越随机 |
| 探索与利用 | Exploration / Exploitation | 尝试新动作 vs 使用已知好动作 |
| 域随机化 | Domain Randomization | 随机化仿真参数以提高泛化 |
| 奖励漏洞 | Reward Hacking | 智能体钻奖励函数的空子 |
| 决策降频 | Decimation | 策略每走一步，物理仿真走多少步 |

### 代码清单

```
rl_tutorial/
├── pyproject.toml              # 第 1 章：依赖 + ruff + basedpyright 配置
├── common.py                   # 第 1 章：类型别名、带类型的 MLP
├── ch2_random.py               # 第 2 章：随机策略基线
├── ch3_reinforce.py            # 第 3 章：REINFORCE
├── ch5_ppo.py                  # 第 5 章：PPO（离散动作）
├── ch5_eval.py                 # 第 5 章：评估
├── test_gae.py                 # 第 4 章：GAE 单元测试
├── ch7_random_agent_isaac.py   # 第 7 章：用 gym 接口驱动 Isaac Lab
├── ch7_rewards_isaac.py        # 第 7、8 章：自定义奖励函数（复制进 mdp/rewards.py）
└── ch10_ppo_isaaclab.py        # 第 10 章：自己的 PPO（连续动作）× Isaac Lab
```

第 7–9 章的配置文件（`cartpole_env_cfg.py`、`cartpole_target_env_cfg.py` 等）放在 Isaac Lab 源码树里对应的任务目录下，正文中已给出路径。

**关于检查结果的说明**：第 1–5 章的全部代码在 Python 3.10、PyTorch 2.x、gymnasium 1.x 下实际运行过，并通过了 `ruff check`、`ruff format --check`、`basedpyright`（0 error / 0 warning）和 `pytest`。第 7–10 章的 Isaac Lab 代码通过了 `ruff`，并按 Isaac Lab 的 API 签名做了类型检查；由于 Isaac Lab 版本迭代较快，若你的版本中某些签名不同，请以本地源码为准微调。

### 参考资料

- **Isaac Lab 官方文档**：<https://isaac-sim.github.io/IsaacLab/>
- **Spinning Up in Deep RL（OpenAI）**：强化学习入门最佳读物之一，策略梯度推导讲得很清楚
- **Sutton & Barto, *Reinforcement Learning: An Introduction***：经典教材，作者网站可免费获取
- **PPO 原论文**：Schulman et al., *Proximal Policy Optimization Algorithms*, 2017
- **GAE 论文**：Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015
- **CleanRL**：单文件 RL 实现，非常适合对照学习（本教程第 5 章的写法受其启发）
- **The 37 Implementation Details of Proximal Policy Optimization**（ICLR Blog Track, 2022）：5.10 节那些"细节"的详细出处
- **Learning to Walk in Minutes Using Massively Parallel Deep RL**（Rudin et al., 2021）：Isaac Gym 大规模并行训练四足机器人的论文，也是 rsl_rl 的出处，思路与 Isaac Lab 一脉相承
- **ruff 文档**：<https://docs.astral.sh/ruff/rules/>（每条规则都有解释和示例）
- **basedpyright 文档**：<https://docs.basedpyright.com/>（各检查项的含义与配置）

---

*教程到此结束。记住最核心的一句话：**你不需要教机器人怎么做，你只需要告诉它什么是好的，然后给它足够多的尝试机会。***
