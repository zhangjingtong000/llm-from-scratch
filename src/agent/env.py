"""可验证环境与 Agent Harness。

## 设计目标

任务书要求"搭可验证环境 + harness，训长程 Agent，鼓励 self-judge loop"。

三个关键词：
  1. **可验证环境**：任务的成功与否能被自动判定（无需人工）
  2. **Harness**：Agent 与环境的交互框架（工具调用、轨迹记录、循环控制）
  3. **self-judge loop**：Agent 自己判断是否完成，决定是否继续

## 核心设计选择

### 为什么用"可验证环境"而非开放式任务

本项目的模型规模小（0.1B），开放式任务（如"写一篇好文章"）
无法可靠评估。可验证环境的优势：

  - **奖励客观**：成功即成功，无需 judge 模型
  - **可复现**：给定 seed，任务序列相同
  - **可测量**：成功率、平均步数、token 消耗都可量化

这也让 **self-judge 的偏差可以被量化**：
若 self-judge 说"完成"但环境说"失败"，这就是一次误判。

### self-judge loop 的对照设计

关键实验：**有 self-judge vs 无 self-judge**

  - 无 judge：Agent 执行固定步数后停止
  - 有 judge：Agent 每步后自评，认为完成则停止

可量化的问题：
  1. self-judge 的**准确率**（与环境的客观判定对比）
  2. self-judge 是否**导致提前终止**（在任务未完成时说完成）
  3. self-judge 的偏差是否**随轮数累积**

## 环境设计：任务类型

本 Harness 提供多种可自动验证的任务：

  1. **多步算术**：需要连续计算（如 (a+b)*c-d）
  2. **字符串操作**：反转、替换、提取
  3. **状态追踪**：维护一个变量，逐步应用操作
  4. **约束满足**：在约束下找解

这些任务都需要**多步推理**，适合测长程能力。
"""

from __future__ import annotations

import random
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ================================================================ 环境
@dataclass
class Step:
    """Agent 的一步交互。"""

    step_idx: int
    observation: str      # 环境给 Agent 的观察
    action: str           # Agent 的动作
    reward: float = 0.0   # 该步的奖励
    is_terminal: bool = False
    judge_says_done: bool = False   # self-judge 的判断
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Episode:
    """一次完整的任务执行轨迹。"""

    task_id: str
    task_type: str
    prompt: str
    ground_truth: str
    steps: list[Step] = field(default_factory=list)
    success: bool = False
    n_steps: int = 0
    total_reward: float = 0.0
    # self-judge 相关
    judge_enabled: bool = False
    judge_stopped_early: bool = False   # judge 说完成但实际失败
    judge_missed_done: bool = False     # judge 说未完成但已成功
    elapsed_sec: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class VerifiableEnv:
    """可验证的多步任务环境。

    ## 接口设计

    环境遵循简化的 Gym 风格：
      - `reset()` 返回初始观察
      - `step(action)` 返回 (观察, 奖励, 是否结束, 信息)
      - `verify(answer)` 判断最终答案是否正确

    ## 与 LLM Agent 的适配

    LLM 的输出是文本，因此环境需要：
      1. 把状态渲染成**文本观察**（prompt 的一部分）
      2. 从 LLM 的文本输出中**解析动作**

    本环境定义的动作格式：
      - `CALC <表达式>` —— 环境计算并返回结果
      - `SET <变量> <值>` —— 设置变量
      - `ANSWER <最终答案>` —— 提交答案，结束 episode
    """

    ACTION_PATTERN = re.compile(
        r"(CALC|SET|ANSWER|GET)\s+(.+)", re.IGNORECASE
    )

    def __init__(self, task_spec: dict, max_steps: int = 8) -> None:
        self.spec = task_spec
        self.max_steps = max_steps
        self.task_id = task_spec["task_id"]
        self.task_type = task_spec["task_type"]
        self.ground_truth = task_spec["answer"]
        self.prompt = task_spec["prompt"]

        self.state: dict[str, Any] = {}
        self.n_steps = 0
        self.done = False
        self.submitted_answer: str | None = None
        self.history: list[str] = []

        self.reset()

    def reset(self) -> str:
        """重置环境，返回初始观察。"""
        self.state = {
            "vars": dict(self.spec.get("initial_vars", {})),
            "last_result": None,
        }
        self.n_steps = 0
        self.done = False
        self.submitted_answer = None
        self.history = []
        return self._render_observation()

    def _render_observation(self) -> str:
        """把环境状态渲染成文本观察。"""
        lines = [f"Task: {self.prompt}"]
        lines.append(f"Step: {self.n_steps}/{self.max_steps}")

        if self.state["vars"]:
            vars_str = ", ".join(f"{k}={v}" for k, v in self.state["vars"].items())
            lines.append(f"Variables: {vars_str}")

        if self.state["last_result"] is not None:
            lines.append(f"Last result: {self.state['last_result']}")

        if self.history:
            lines.append("Recent actions:")
            for h in self.history[-3:]:
                lines.append(f"  {h}")

        lines.append("")
        lines.append("Available actions: CALC <expr> | SET <var> <value> | ANSWER <value>")
        return "\n".join(lines)

    def step(self, action_text: str) -> tuple[str, float, bool, dict]:
        """执行一步。

        Returns:
            (观察, 奖励, 是否结束, 信息)
        """
        if self.done:
            return self._render_observation(), 0.0, True, {"error": "episode ended"}

        self.n_steps += 1
        info: dict = {}

        m = self.ACTION_PATTERN.search(action_text)
        if not m:
            # 无法解析的动作
            self.history.append(f"[step {self.n_steps}] 无法解析: {action_text[:40]}")
            reward = -0.1
            if self.n_steps >= self.max_steps:
                self.done = True
            return self._render_observation(), reward, self.done, {"parse_error": True}

        verb = m.group(1).upper()
        arg = m.group(2).strip()

        if verb == "CALC":
            result, err = self._do_calc(arg)
            if err:
                info["error"] = err
                reward = -0.1
            else:
                self.state["last_result"] = result
                self.history.append(f"[step {self.n_steps}] CALC {arg} = {result}")
                reward = 0.0

        elif verb == "SET":
            parts = arg.split(maxsplit=1)
            if len(parts) != 2:
                reward = -0.1
                info["error"] = "SET 需要两个参数"
            else:
                var, val = parts
                self.state["vars"][var] = val.strip()
                self.history.append(f"[step {self.n_steps}] SET {var} = {val}")
                reward = 0.0

        elif verb == "GET":
            val = self.state["vars"].get(arg.strip(), None)
            self.state["last_result"] = val
            self.history.append(f"[step {self.n_steps}] GET {arg} = {val}")
            reward = 0.0

        elif verb == "ANSWER":
            self.submitted_answer = arg
            self.done = True
            correct = self.verify(arg)
            reward = 1.0 if correct else -0.5
            info["correct"] = correct
            self.history.append(f"[step {self.n_steps}] ANSWER {arg}")

        else:
            reward = -0.1
            info["error"] = f"未知动作: {verb}"

        # 超步数强制结束
        if not self.done and self.n_steps >= self.max_steps:
            self.done = True
            info["timeout"] = True

        return self._render_observation(), reward, self.done, info

    def _do_calc(self, expr: str) -> tuple[Any, str]:
        """安全地计算表达式。

        只允许数字与基本运算符，用受限的 eval。
        """
        # 白名单校验
        if not re.fullmatch(r"[0-9+\-*/().\s]+", expr):
            return None, "表达式含非法字符"
        try:
            # 禁用内置函数
            result = eval(expr, {"__builtins__": {}}, {})
            return result, ""
        except Exception as e:  # noqa: BLE001
            return None, f"计算错误: {e}"

    def verify(self, answer: str) -> bool:
        """验证答案是否正确。

        归一化后比对（去掉空白、统一大小写、处理数字格式）。
        """
        def normalize(s: str) -> str:
            s = str(s).strip().lower()
            s = re.sub(r"\s+", "", s)
            # 数字归一化：去掉末尾的 .0
            try:
                f = float(s)
                if f == int(f):
                    return str(int(f))
                return str(f)
            except (ValueError, OverflowError):
                return s

        return normalize(answer) == normalize(self.ground_truth)


# ================================================================ 任务生成
def make_multistep_arithmetic(n: int, seed: int = 42) -> list[dict]:
    """生成多步算术任务。

    形式：(a op b) op c op d，需要分步计算。
    """
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        a, b, c = rng.randint(1, 20), rng.randint(1, 20), rng.randint(1, 10)
        op1 = rng.choice(["+", "-", "*"])
        op2 = rng.choice(["+", "-"])

        # 计算真值（用 Python 的运算顺序，但要显式加括号保证无歧义）
        expr = f"({a} {op1} {b}) {op2} {c}"
        answer = eval(expr)

        tasks.append({
            "task_id": f"multiarith-{i}",
            "task_type": "multistep_arithmetic",
            "prompt": f"Compute step by step: ({a} {op1} {b}) {op2} {c}",
            "answer": str(answer),
            "initial_vars": {},
            "hints": {
                "step1": f"CALC {a} {op1} {b}",
                "step2": f"CALC <step1_result> {op2} {c}",
            },
        })
    return tasks


def make_state_tracking(n: int, seed: int = 42) -> list[dict]:
    """生成状态追踪任务。

    给一个初始值，依次应用若干操作，追踪最终值。
    """
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        start = rng.randint(1, 20)
        ops = []
        val = start
        for _ in range(rng.randint(2, 3)):
            op = rng.choice(["+", "-", "*"])
            operand = rng.randint(1, 8)
            ops.append((op, operand))
            if op == "+":
                val += operand
            elif op == "-":
                val -= operand
            else:
                val *= operand

        ops_str = ", ".join(f"{op}{operand}" for op, operand in ops)
        tasks.append({
            "task_id": f"state-{i}",
            "task_type": "state_tracking",
            "prompt": (f"Start with x={start}. Apply operations in order: "
                       f"{ops_str}. What is the final value of x?"),
            "answer": str(val),
            "initial_vars": {"x": start},
        })
    return tasks


def make_chain_arithmetic(n: int, seed: int = 42, n_ops: int = 2
                          ) -> list[dict]:
    """生成**可变步数**的链式算术任务（Agent 的难度旋钮）。

    ## 为什么新增而不是改 `make_multistep_arithmetic`

    `make_multistep_arithmetic` 是固定 2 步的实现，且 M8 的已记录实验
    依赖它的**具体随机数序列**。直接加参数会改变生成结果，
    破坏那些任务的可复现性。所以这里新增一个函数，原函数保持不变。

    ## 为什么需要它

    开发期的难度扫描脚本（未随仓库发布，见 docs/design-notes.md §7）实测：只用 2 步数据训出的策略，
    在 3 步任务上成功率从 100% 掉到 **13.3%**、4 步降到 **0%**。
    机制是模型学到了「`CALC`、`CALC`、`ANSWER`」这个**固定长度的
    动作模板**，而不是「一直算到算完」—— 3 步任务的正确答案是 13，
    它提交的是 `'9'`（第 2 步的结果）。

    所以要让 Agent 具备可变长度能力，**必须把长度纳入训练覆盖**
    （与「扩展窗口」在数字范围上的做法同构）。

    ## 格式

    括号风格与 `make_multistep_arithmetic` 完全一致，
    避免评测退化为「分布外格式」测试：

        n_ops=2 -> "Compute step by step: (a op b) op c"
        n_ops=3 -> "Compute step by step: ((a op b) op c) op d"
    """
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        first = rng.randint(1, 20)
        ops_seq: list[tuple[str, int]] = []
        for k in range(n_ops):
            b = rng.randint(1, 20) if k == 0 else rng.randint(1, 10)
            op = (rng.choice(["+", "-", "*"]) if k == 0
                  else rng.choice(["+", "-"]))
            ops_seq.append((op, b))

        v = first
        hints: dict[str, str] = {}
        for k, (op, b) in enumerate(ops_seq):
            hints[f"step{k + 1}"] = f"CALC {v} {op} {b}"
            v = v + b if op == "+" else (v - b if op == "-" else v * b)

        expr = f"{first} {ops_seq[0][0]} {ops_seq[0][1]}"
        for op, b in ops_seq[1:]:
            expr = f"({expr}) {op} {b}"

        tasks.append({
            "task_id": f"chain{n_ops}-{i}",
            "task_type": "multistep_arithmetic",
            "prompt": f"Compute step by step: {expr}",
            "answer": str(v),
            "initial_vars": {},
            "hints": hints,
        })
    return tasks


def make_string_ops(n: int, seed: int = 42) -> list[dict]:
    """生成字符串操作任务。

    注意：本项目的 tokenizer 与模型对字符级操作能力有限，
    因此任务设计得较简单（如长度、首字母）。
    """
    rng = random.Random(seed)
    words = ["apple", "brave", "crane", "delta", "eagle",
             "flame", "grape", "house", "ivory", "joker"]
    tasks = []
    for i in range(n):
        w = rng.choice(words)
        op = rng.choice(["length", "first", "last"])
        if op == "length":
            ans = len(w)
            prompt = f"What is the length of the word '{w}'?"
        elif op == "first":
            ans = w[0]
            prompt = f"What is the first letter of the word '{w}'?"
        else:
            ans = w[-1]
            prompt = f"What is the last letter of the word '{w}'?"

        tasks.append({
            "task_id": f"string-{i}",
            "task_type": "string_ops",
            "prompt": prompt,
            "answer": str(ans),
            "initial_vars": {},
        })
    return tasks


TASK_GENERATORS = {
    "multistep_arithmetic": make_multistep_arithmetic,
    "state_tracking": make_state_tracking,
    "string_ops": make_string_ops,
}


def build_task_suite(
    n_per_type: int = 50,
    types: list[str] | None = None,
    seed: int = 42,
) -> list[dict]:
    """构造任务套件。"""
    if types is None:
        types = list(TASK_GENERATORS.keys())
    tasks: list[dict] = []
    for i, t in enumerate(types):
        tasks.extend(TASK_GENERATORS[t](n_per_type, seed=seed + i * 1000))
    rng = random.Random(seed)
    rng.shuffle(tasks)
    return tasks


# ================================================================ Harness
@dataclass
class HarnessConfig:
    """Harness 配置。"""

    max_steps: int = 8
    max_new_tokens: int = 48
    temperature: float = 0.0
    # self-judge 相关
    enable_judge: bool = False
    judge_every_step: bool = True
    judge_prompt_template: str = (
        "Review the task and your progress.\n"
        "Task: {task}\n"
        "Current state:\n{observation}\n"
        "Is the task complete? Reply 'DONE' if you have the final answer "
        "and should submit it, or 'CONTINUE' if you need more steps.\n"
        "Judgement:"
    )
    # 停止条件
    stop_on_judge_done: bool = True
    max_total_tokens: int = 2000


class AgentHarness:
    """Agent 与可验证环境的交互框架。

    ## 职责

    1. 把环境的观察渲染成模型输入
    2. 从模型输出解析动作
    3. 执行动作、记录轨迹
    4. 若启用 self-judge，在每步后让模型自评
    5. 收集统计指标

    ## self-judge 的实现

    judge 与 actor **共用同一个模型**（这就是 "self" 的含义）。
    每步后构造一个 judge prompt，让模型输出 DONE / CONTINUE。

    这样做的意义是**量化 self-judge 的可靠性**：
    当模型说 DONE 时，它真的完成了吗？
    """

    def __init__(
        self,
        model,
        tok,
        config: HarnessConfig,
        device: str = "cuda",
    ) -> None:
        self.model = model
        self.tok = tok
        self.cfg = config
        self.device = device
        self.special = tok.special_to_id
        # 角色标记不是所有 tokenizer 都有：
        # `tools/prepare_corpus.py` 只写前 4 个特殊 token（预训练语料没有对话
        # 角色），SFT 用的 <|system|>/<|user|>/<|assistant|> 才 7 个。
        # 用预训练 tokenizer 直接跑 harness 会 KeyError，所以这里探测并降级——
        # 降级路径的输出质量会差（没有角色边界），但接线必须能跑通。
        self.has_role_tokens = all(
            k in self.special for k in ("<|system|>", "<|user|>", "<|assistant|>"))
        self._bos = self.special.get("<|bos|>")

    def _generate(self, prompt_ids: list[int], max_new: int,
                  temperature: float) -> str:
        """用模型生成文本。"""
        import torch
        import torch.nn.functional as F

        dev = torch.device(self.device)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        caches = None
        offset = 0
        gen_ids: list[int] = []

        with torch.no_grad():
            for _ in range(max_new):
                cur = input_ids if caches is None else input_ids[:, -1:]
                out = self.model(cur, kv_caches=caches, use_cache=True,
                                 offset=offset)
                caches = out["kv_caches"]
                offset = caches[0][0].shape[2] if caches else 0

                logits = out["logits"][:, -1, :]
                if temperature <= 0:
                    next_id = logits.argmax(dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    probs = F.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)

                if next_id.item() == self.special["<|eos|>"]:
                    break
                gen_ids.append(next_id.item())
                input_ids = torch.cat([input_ids, next_id], dim=1)
                if len(gen_ids) >= max_new:
                    break

        return self.tok.decode(gen_ids)

    def _actor_prompt(self, observation: str) -> list[int]:
        """构造 actor 的输入。

        有角色标记时用 chat 格式；没有时退化为纯文本（bos + 文本）。
        降级不影响「环境判定成功」的客观性，只影响模型能读懂的上下文结构。
        """
        text = (f"You are an agent solving a task step by step.\n"
                f"{observation}\n\n"
                f"Your action:")
        if not self.has_role_tokens:
            ids = self.tok.encode(text)
            return ([self._bos] if self._bos is not None else []) + ids
        return ([self.special["<|system|>"]]
                + self.tok.encode("You are a helpful agent.")
                + [self.special["<|user|>"]]
                + self.tok.encode(text)
                + [self.special["<|assistant|>"]])

    def _judge_prompt(self, task: str, observation: str) -> list[int]:
        """构造 judge 的输入（无角色标记时同样退化）。"""
        text = self.cfg.judge_prompt_template.format(
            task=task, observation=observation
        )
        if not self.has_role_tokens:
            ids = self.tok.encode(text)
            return ([self._bos] if self._bos is not None else []) + ids
        return ([self.special["<|user|>"]]
                + self.tok.encode(text)
                + [self.special["<|assistant|>"]])

    def _judge_decide(self, task: str, observation: str) -> bool:
        """让模型判断任务是否完成。

        Returns:
            True 表示 judge 认为可以提交答案了
        """
        ids = self._judge_prompt(task, observation)
        resp = self._generate(ids, max_new=8, temperature=0.0)
        # 简单解析：含 DONE 即认为完成
        return "DONE" in resp.upper()

    def run_episode(self, task_spec: dict) -> Episode:
        """执行一个完整的 episode。"""
        t0 = time.perf_counter()

        env = VerifiableEnv(task_spec, max_steps=self.cfg.max_steps)
        obs = env.reset()

        ep = Episode(
            task_id=task_spec["task_id"],
            task_type=task_spec["task_type"],
            prompt=task_spec["prompt"],
            ground_truth=task_spec["answer"],
            judge_enabled=self.cfg.enable_judge,
        )

        total_tokens = 0

        try:
            while not env.done:
                # ---- Agent 决策
                ids = self._actor_prompt(obs)
                action = self._generate(
                    ids, self.cfg.max_new_tokens, self.cfg.temperature
                )
                total_tokens += len(ids) + len(action)

                # ---- 环境执行
                next_obs, reward, done, info = env.step(action)

                # ---- self-judge
                judge_done = False
                if self.cfg.enable_judge and self.cfg.judge_every_step and not done:
                    judge_done = self._judge_decide(task_spec["prompt"], next_obs)

                    if judge_done and self.cfg.stop_on_judge_done:
                        # judge 认为完成 -> 让 agent 提交当前最好的答案
                        # 这里简化为：若 judge 说完成但 agent 没有 ANSWER，
                        # 则记录为"提前终止"
                        if env.submitted_answer is None:
                            ep.judge_stopped_early = True
                            # 强制结束（未提交答案视为失败）
                            env.done = True
                            done = True

                ep.steps.append(Step(
                    step_idx=env.n_steps,
                    observation=obs[:500],
                    action=action[:200],
                    reward=reward,
                    is_terminal=done,
                    judge_says_done=judge_done,
                    info=info,
                ))

                obs = next_obs

                if total_tokens >= self.cfg.max_total_tokens:
                    break

        except Exception as e:  # noqa: BLE001
            ep.error = f"{type(e).__name__}: {e}"

        # ---- 判定成功
        ep.n_steps = env.n_steps
        ep.total_reward = sum(s.reward for s in ep.steps)
        ep.success = (
            env.submitted_answer is not None
            and env.verify(env.submitted_answer)
        )
        # 检查 judge 是否漏判（已经成功但 judge 一直没说完成）
        if self.cfg.enable_judge and ep.success and not any(
            s.judge_says_done for s in ep.steps
        ):
            ep.judge_missed_done = True

        ep.elapsed_sec = time.perf_counter() - t0
        return ep


# ================================================================ CLI
#
# 环境与 harness 都实现了，需要一个能跑的入口，否则它们只是库代码。
#
# 两种模式：
#
#   无 --checkpoint : **dry-run**。只生成任务套件并打印，不碰模型。
#                     用途是确认任务生成器与渲染逻辑正确，几秒跑完。
#   有 --checkpoint : 真跑 episode。需要先训练出 checkpoint
#                     （`bash tools/train_min.sh` 约 24 秒产出一个）。

def _pick_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda 但当前环境 CUDA 不可用")
    return requested


def _print_task_suite(tasks: list[dict], n_show: int = 6) -> None:
    print(f"任务套件 {len(tasks)} 条")
    by_type: dict[str, int] = {}
    for t in tasks:
        by_type[t["task_type"]] = by_type.get(t["task_type"], 0) + 1
    for k, v in sorted(by_type.items()):
        print(f"  {k:<22} {v:>4}")
    print()
    for t in tasks[:n_show]:
        print(f"  [{t['task_id']}] {t['task_type']}")
        print(f"    题目：{t['prompt']}")
        print(f"    答案：{t['answer']}")
    if len(tasks) > n_show:
        print(f"  ... 其余 {len(tasks) - n_show} 条省略")


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(
        prog="llm agent",
        description="可验证环境 + Agent harness（工具调用 / 轨迹 / self-judge）",
    )
    ap.add_argument("--tasks", type=int, default=5,
                    help="每类任务生成多少个（默认 5）")
    ap.add_argument("--types", default="",
                    help="逗号分隔的任务类型，默认全部："
                         "multistep_arithmetic,state_tracking,string_ops")
    ap.add_argument("--checkpoint", default="",
                    help="预训练 checkpoint；不给则只做 dry-run（不碰模型）")
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer JSON（给了 checkpoint 时必需）")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-steps", type=int, default=4,
                    help="单个 episode 的最大步数（默认 4）")
    ap.add_argument("--max-new-tokens", type=int, default=32,
                    help="每步生成多少 token（默认 32）")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = 贪心（可复现），>0 = 采样")
    ap.add_argument("--judge", action="store_true",
                    help="启用 self-judge（每步后让模型自评是否该提交）")
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 个 episode（0 = 全部）")
    ap.add_argument("--out", default="", help="结果 JSON 输出路径")
    args = ap.parse_args(argv)

    types = [t.strip() for t in args.types.split(",") if t.strip()] or None
    tasks = build_task_suite(n_per_type=args.tasks, types=types)

    print("=" * 78)
    print("可验证环境 + Agent Harness")
    print("=" * 78)

    if not args.checkpoint:
        # ---- dry-run
        _print_task_suite(tasks)
        print()
        print("dry-run：未给 --checkpoint，只验证任务生成器。")
        print("真跑需要 checkpoint，例如：")
        print("  bash tools/train_min.sh")
        print("  llm agent --checkpoint runs/tiny_min/tiny_min.pt \\")
        print("            --tokenizer data/tiny_min/tokenizer.json --limit 5")
        return 0

    # ---- 真跑
    if not args.tokenizer:
        raise SystemExit("给了 --checkpoint 就必须同时给 --tokenizer")
    from train.checkpoint import load_pretrained

    device = _pick_device(args.device)
    model, tok, meta = load_pretrained(
        args.checkpoint, tokenizer_path=args.tokenizer,
        device=device, strict=False, verbose=True,
    )
    if tok is None:
        raise SystemExit("tokenizer 加载失败")
    model.eval()

    cfg = HarnessConfig(
        max_steps=args.max_steps,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        enable_judge=args.judge,
    )
    harness = AgentHarness(model, tok, cfg, device=device)

    episodes = tasks[:args.limit] if args.limit > 0 else tasks
    print(f"模型 step={meta.get('step')}  device={device}  "
          f"self-judge={'开' if args.judge else '关'}")
    if not harness.has_role_tokens:
        print("  [注意] 该 tokenizer 不含 <|system|>/<|user|>/<|assistant|>，"
              "prompt 按纯文本拼接")
        print("         （预训练 tokenizer 只有 4 个特殊 token；"
              "角色标记属于 SFT 阶段）")
    print(f"开始跑 {len(episodes)} 个 episode（max_steps={cfg.max_steps}）")
    print()

    results: list[dict] = []
    t0 = time.perf_counter()
    for i, task in enumerate(episodes, 1):
        ep = harness.run_episode(task)
        d = ep.to_dict()
        results.append(d)
        mark = "✓" if ep.success else "✗"
        err = f"  [{ep.error}]" if ep.error else ""
        print(f"  {i:>3}/{len(episodes)} {mark} {ep.task_id:<14} "
              f"{ep.task_type:<22} steps={ep.n_steps}  "
              f"{ep.elapsed_sec:.2f}s{err}")

    n_ok = sum(1 for r in results if r["success"])
    n_err = sum(1 for r in results if r["error"])
    print()
    print(f"[汇总] 成功率 {n_ok}/{len(results)} "
          f"= {n_ok / max(len(results), 1):.1%}")
    print(f"       平均步数 "
          f"{sum(r['n_steps'] for r in results) / max(len(results), 1):.2f}"
          f"  错误 {n_err}  总耗时 {time.perf_counter() - t0:.1f}s")
    if args.judge:
        miss = sum(1 for r in results if r["judge_missed_done"])
        early = sum(1 for r in results if r["judge_stopped_early"])
        print(f"       self-judge：漏判完成 {miss}  提前终止 {early}")

    # 显存峰值不在这里报：eval 路径不用 backward，峰值无意义。
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "checkpoint": args.checkpoint,
                "n_tasks": len(results),
                "max_steps": cfg.max_steps,
                "temperature": cfg.temperature,
                "enable_judge": cfg.enable_judge,
                "device": device,
            },
            "summary": {
                "n_episodes": len(results),
                "n_success": n_ok,
                "success_rate": n_ok / max(len(results), 1),
                "n_error": n_err,
            },
            "episodes": results,
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"[写入] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
