"""变异测试脚本**自身**的失效模式。

## 这个文件为什么存在

`mutation_test_new_tests.py` 的作用是「故意注入 bug，看测试能不能抓到」。
它守的是**别人的测试有没有辨别力**。

但 2026-10-04 发现：**这个守卫者自己出过一次事，而且没人守它。**

## 出的事

原实现用 `git checkout <file>` 恢复注入的变异。两个致命问题：

  ① **它会抹掉该文件的未提交改动** —— 恢复的是「上次提交」，
     不是「注入前的状态」。有人正在改这个文件时，改动会凭空消失。

  ② **在「注入后、恢复前」被打断，变异就永久留下**。而更糟的是：
     残留之后脚本**再也无法自愈**——它的恢复依赖「锚点是原文」，
     而残留文件里锚点已被替换，于是每次都报「找不到锚点」跳过。

实测后果：三处 `if False:` 在工作区留了许久，直到 CI 的单元测试层
变红才被发现——**6 项测试失败，横跨 3 个测试文件**，
而失败信息（`AssertionError: 声称两者等价必须被拦下`）看起来像是
「测试写错了」，完全看不出「源码被人动过」。

这与本项目反复记录的那类失效同形：

    一个用来检测问题的工具，自己的失败模式没有任何东西在检测。

## 修好的判据

  - 恢复必须**从内存写回原文**，不能借 `git checkout`
    （后者会破坏它不该碰的东西）
  - 注入与恢复必须在 `try/finally` 里，异常/中断也会恢复
  - 启动时必须**先扫残留**，发现就中止，不叠加更多
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "mutation_test_new_tests.py"


def _src() -> str:
    return _SCRIPT.read_text(encoding="utf-8")


def _code_lines(text: str) -> list[str]:
    """去掉注释与文档字符串后的代码行。

    ## 为什么必须这样过滤

    这个脚本的注释里**故意**多次提到 `git checkout`（解释为什么
    不再用它）。直接扫字符串会把注释也算成「还在用」，
    于是这条测试要么恒失败、要么只能写成宽松匹配而失去意义。

    只看真实代码行，判据才有区分度。

    ## 三种要滤掉的行

      1. 单行完整 docstring：`\"\"\"...\"\"\"`（引号计数为 2）
      2. 多行 docstring 的首行 / 中间行 / 尾行（引号计数为 1）
      3. 以 `#` 开头的注释行

    首版把「引号计数为 1」当成进入 docstring 的唯一条件，
    于是**单行 docstring（计数为 2）被漏掉**——那行里的
    `git checkout` 会被当成真实代码。
    """
    out: list[str] = []
    in_doc = False
    for ln in text.splitlines():
        stripped = ln.strip()
        n_quotes = stripped.count('"""')
        if n_quotes:
            if n_quotes >= 2:
                # 单行完整 docstring（开闭在同一行）：整行跳过
                continue
            # 引号计数为 1：进入或退出多行 docstring
            in_doc = not in_doc
            continue
        if in_doc or stripped.startswith("#"):
            continue
        code = ln.split("#")[0] if "#" in ln else ln
        if code.strip():
            out.append(code)
    return out


class TestRecoveryDoesNotUseGitCheckout:
    """恢复必须从内存写回，不能借 `git checkout`。"""

    def test_no_git_checkout_call_in_code(self):
        """**核心断言**：不得把 `git checkout` 当恢复手段调用。

        它看起来是「恢复原状」，实际是「恢复到某个提交」——
        两者在有未提交改动时完全不同。

        ## 为什么判据是「有没有 subprocess 调用」而不是「有没有这个词」

        脚本的**残留提示**里刻意写了一句
        `git checkout -- <files>`——那是**给用户的恢复指引**
        （人在终端里敲的命令），不是脚本自己的恢复逻辑。

        按「不许出现这个词」来判会把这条正当提示也算成违规，
        逼着人删掉一句有用的提示。所以只查真实调用。
        """
        code = "\n".join(_code_lines(_src()))
        assert not re.search(
            r"""subprocess\.\w+\(\s*\[[^\]]*["']checkout["']""", code), (
            "恢复逻辑又调用了 git checkout —— 它会抹掉该文件的"
            "未提交改动。应当用内存里的原文写回。")

    def test_restore_happens_inside_the_loop(self):
        """反向确认：恢复确实在注入的同一个循环里发生。

        光「不用 checkout」不够——万一有人把恢复整段删掉，
        上面几条都会通过，而变异反而更容易残留。
        """
        code = "\n".join(_code_lines(_src()))
        assert "finally:" in code
        # finally 块里必须有写回
        m = re.search(r"finally:(.*?)(?=\n\S|\Z)", code, re.S)
        assert m, "找不到 finally 块"
        assert "write_text" in m.group(1), (
            "finally 块里没有写回原文——恢复不会被保证执行")

    def test_scanner_is_not_vacuous(self):
        """**元测试**：证明扫描与正则真有判别力。

        若 `_code_lines` 把什么都过滤掉、或正则写错，
        上一条测试就恒真——那是橡皮图章。
        这里喂一段含**真实调用**的代码，断言它会被抓到。
        """
        sample = (
            'def f():\n'
            '    """doc with git checkout inside"""\n'
            '    # git checkout in a comment\n'
            '    subprocess.run(["git", "checkout", "x"])\n'
        )
        code = "\n".join(_code_lines(sample))
        assert re.search(
            r"""subprocess\.\w+\(\s*\[[^\]]*["']checkout["']""", code), (
            "扫描器抓不到真实调用——那么上一条测试是橡皮图章")

    def test_scanner_distinguishes_mention_from_call(self):
        """扫描器必须区分「调用」与「提及」。

        脚本的残留提示里有一句给用户看的 `git checkout -- ...`
        （在 print 的字符串里）。它**不该**被判为恢复逻辑。
        判据要能分开这两者，否则会逼人删掉有用的提示。
        """
        sample = (
            'def f():\n'
            '    print("请执行 git checkout -- file")\n'
        )
        code = "\n".join(_code_lines(sample))
        assert not re.search(
            r"""subprocess\.\w+\(\s*\[[^\]]*["']checkout["']""", code), (
            "把提示字符串误判成了调用")

    def test_scanner_does_drop_comments_and_docstrings(self):
        """反向：注释与文档字符串里的提及必须被丢掉。

        本脚本的 docstring 正是靠解释「为什么不用 git checkout」
        才有价值。若扫描把 docstring 也算上，这条测试无法通过。
        """
        sample = (
            '"""说明：不再用 git checkout。"""\n'
            '# 也不要 git checkout\n'
            'x = 1\n'
        )
        code = "\n".join(_code_lines(sample))
        assert "checkout" not in code
        assert "x = 1" in code


class TestRecoveryIsGuaranteed:
    """恢复必须在异常/中断时也执行。"""

    def test_inject_and_restore_wrapped_in_try_finally(self):
        code = "\n".join(_code_lines(_src()))
        assert "try:" in code and "finally:" in code, (
            "注入与恢复没有包在 try/finally 里——"
            "pytest 抛异常或 Ctrl-C 时变异会留在工作区")

    def test_restore_writes_original_text_back(self):
        """恢复必须把**注入前读到的原文**写回。

        这是「恢复原状」与「恢复到某提交」的分界：
        前者用内存变量 `src`，后者调用外部命令。
        """
        code = "\n".join(_code_lines(_src()))
        assert re.search(r"write_text\(\s*src\s*,", code), (
            "恢复没有把原文写回——应当 write_text(src, ...)")

    def test_verifies_restoration_by_comparing_content(self):
        """恢复后要比对内容确认，不能假定成功。"""
        code = "\n".join(_code_lines(_src()))
        assert "restored" in code, "没有校验恢复是否成功"


class TestLeakDetection:
    """启动时必须先扫残留，否则会叠加更多变异。"""

    def test_detects_leaked_mutations_at_startup(self):
        code = "\n".join(_code_lines(_src()))
        assert "_leaked" in code, "没有残留检测"

    def test_exits_nonzero_when_leaked(self):
        """发现残留必须**中止**，不能继续注入。

        继续注入会让工作区累积多个变异，排查成本指数上升。
        """
        code = "\n".join(_code_lines(_src()))
        assert re.search(r"if\s+_leaked:", code), "残留分支不存在"
        assert "sys.exit(1)" in code, "发现残留没有以非零码退出"

    def test_leak_message_tells_user_how_to_recover(self):
        """报错必须给出恢复命令，否则用户只能猜。"""
        src = _src()
        assert "git checkout -- " in src, (
            "残留提示里没有给出恢复命令")

    def test_live_repo_has_no_leaked_mutations(self):
        """**现状检查**：当前仓库里不应有任何 `if False:` 变异残留。

        这三处曾真实残留很久。这条测试让「又发生了」立刻可见，
        而不用等 CI 的单元测试层变红——那时失败信息看起来
        像是测试写错了，完全指不出「源码被人动过」。
        """
        leaked: list[str] = []
        for d in ("src", "scripts"):
            for p in (_ROOT / d).rglob("*.py"):
                for i, ln in enumerate(
                        p.read_text(encoding="utf-8").splitlines(), 1):
                    if re.match(r"^\s*if False:", ln):
                        leaked.append(
                            f"{p.relative_to(_ROOT)}:{i}  {ln.strip()}")
        assert not leaked, (
            "这些文件里有看起来像变异注入的 `if False:`：\n  "
            + "\n  ".join(leaked)
            + "\n若确实是刻意的常量分支，请改用注释说明；"
              "否则用 `git checkout -- <file>` 恢复。")


class TestScriptStillWorks:
    """修完之后脚本必须仍能完成它的本职工作。"""

    def test_script_runs_and_reports_full_recovery(self):
        """真跑一遍：3/3 抓到、全部恢复。

        只改恢复逻辑而不验证脚本还能用，等于把守卫关掉。
        """
        r = subprocess.run(
            [sys.executable, str(_SCRIPT)],
            capture_output=True, text=True, cwd=str(_ROOT),
            encoding="utf-8", errors="replace", timeout=900,
        )
        out = (r.stdout or "") + (r.stderr or "")
        assert r.returncode == 0, f"脚本返回非零：\n{out[-1200:]}"
        assert "全部恢复：✓" in out, f"没有全部恢复：\n{out[-1200:]}"
        assert "3/3" in out, f"没有全部抓到：\n{out[-1200:]}"
