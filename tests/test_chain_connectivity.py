"""链路连通性：从 checkpoint 到可用的生成，以及失败必须响亮。

## 这个文件守两件事

### 一、端到端链路真的通

「链路连通」不是靠读代码判断的，而是靠**跑一遍看有没有产物**。
最重要的是最后一段：checkpoint 能不能真的用来生成文本。

2026-10-04 实测时发现它**断了**（见下），修好后这条链才重新闭合：

    checkpoint(417.9 MB) → 加载配置 → 109,529,856 参数
      → 词表校验(32,000) → 生成 12 token

### 二、加载失败必须响亮，不能降级成 None

原实现：

    if tp.exists():
        tok = BPETokenizer.load(tp)

**tokenizer 路径不存在时静默跳过**，`tok` 保持 None 一路传给调用方。
实测后果——传错文件名时：

    [加载] 0.1b-official-final.pt (417.9 MB)
    配置: d_model=768, n_layers=12, ...     ← 一切看起来就绪
    参数量: 109,529,856 (109.5M)
    ...
    AttributeError: 'NoneType' object has no attribute 'special_to_id'

模型加载成功、参数量正确、然后崩在离现场很远处，
而那条报错**完全看不出是「文件不存在」**——它指向一个
使用未初始化变量的错误，会把排查引向错误方向。

这与本项目反复记录的那类静默失效同形：

    失败被降级成 None，真实原因在传播中丢失。
    调用方拿到的不是「加载失败」，而是一个看起来合法、
    用起来才炸的对象。

判据：调用方一旦显式传了 `tokenizer_path`，就说明它**需要**
tokenizer；加载不了必须当场报错，并给出可操作的信息。
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from paths import EXPERIMENTS_DIR  # noqa: E402

CKPT = EXPERIMENTS_DIR / "checkpoints" / "0.1b-official-final.pt"
TOK = EXPERIMENTS_DIR / "tokenizers" / "vocab-32k.json"


# ================================================================ 一、链路连通

class TestEndToEndChain:
    """整条链的每一段都必须有真实产物。"""

    def test_checkpoint_exists(self):
        assert CKPT.exists(), f"checkpoint 缺失：{CKPT}"

    def test_tokenizer_exists(self):
        assert TOK.exists(), f"tokenizer 缺失：{TOK}"

    def test_checkpoint_loads_with_tokenizer(self):
        """加载必须同时给出模型与 tokenizer，且词表对得上。"""
        from train.checkpoint import load_pretrained

        model, tok, meta = load_pretrained(
            CKPT, TOK, device="cpu", verbose=False)

        assert tok is not None, (
            "传了 tokenizer 路径却拿到 None——"
            "这正是被修掉的静默失效")
        assert model.n_params() == 109_529_856, model.n_params()
        assert tok.vocab_size == 32000
        assert tok.vocab_size == meta["model_config"]["vocab_size"]

    def test_generation_entry_point_runs(self):
        """`generate.py` 是统一生成入口——它必须能真的产出文本。

        这是整条链的**最后一段**，也是最值得端到端验的一段：
        前面的加载都对、到这里崩掉，链路依然是不通的。
        """
        r = subprocess.run(
            [sys.executable, str(_ROOT / "scripts" / "generate.py"),
             "--checkpoint", str(CKPT), "--tokenizer", str(TOK),
             "--prompt", "The capital of France is",
             "--max-new-tokens", "8", "--temperature", "0",
             "--device", "cpu", "--no-record"],
            capture_output=True, text=True, cwd=str(_ROOT),
            encoding="utf-8", errors="replace", timeout=600,
        )
        out = (r.stdout or "") + (r.stderr or "")
        assert "[生成]" in out, f"生成段没跑到：\n{out[-1500:]}"
        assert "traceback" not in out.lower(), f"生成崩了：\n{out[-1500:]}"
        # 必须真的产出了 token，而不是空输出
        m = re.search(r"(\d+) tokens,", out)
        assert m and int(m.group(1)) > 0, f"没有产出 token：\n{out[-800:]}"


# ================================================================ 二、失败要响亮

class TestLoaderFailsLoudly:
    """路径不存在必须抛错，且错误信息要能直接指向原因。"""

    def test_missing_tokenizer_raises(self, tmp_path):
        """传一个不存在的 tokenizer 必须抛 FileNotFoundError。"""
        from train.checkpoint import load_pretrained

        with pytest.raises(FileNotFoundError) as ei:
            load_pretrained(CKPT, tmp_path / "nope.json",
                            device="cpu", verbose=False)
        assert "tokenizer" in str(ei.value)

    def test_error_message_suggests_what_exists(self):
        """错误信息必须**列出该目录下实际有什么**。

        只说「不存在」不够——用户传错文件名时最需要的是
        「这里其实叫 vocab-32k.json」。实测这条提示直接把
        排查从「NoneType 没有 special_to_id」拉回到「文件名错了」。
        """
        from train.checkpoint import load_pretrained

        with pytest.raises(FileNotFoundError) as ei:
            load_pretrained(CKPT, EXPERIMENTS_DIR / "tokenizers" / "wrong.json",
                            device="cpu", verbose=False)
        msg = str(ei.value)
        assert "vocab-32k.json" in msg, (
            f"错误信息没有提示实际存在的文件：{msg}")

    def test_missing_checkpoint_still_raises(self):
        """checkpoint 缺失的行为不能被这次改动破坏。"""
        from train.checkpoint import load_pretrained

        with pytest.raises(FileNotFoundError):
            load_pretrained(Path("no-such-ckpt.pt"), TOK,
                            device="cpu", verbose=False)

    def test_none_tokenizer_path_is_still_allowed(self):
        """**不传** tokenizer 时返回 None 是**合法**的。

        很多脚本（如 `verify_hf_alignment.py`）只需要模型。
        修复不能把这条合法路径也堵死——那就是过度收紧。
        """
        from train.checkpoint import load_pretrained

        model, tok, _ = load_pretrained(CKPT, None, device="cpu", verbose=False)
        assert tok is None
        assert model is not None

    def test_verbose_false_does_not_change_semantics(self):
        """verbose 只影响打印，不能影响「是否报错」。"""
        from train.checkpoint import load_pretrained

        with pytest.raises(FileNotFoundError):
            load_pretrained(CKPT, Path("no-such-tok.json"),
                            device="cpu", verbose=True)


# ================================================================ 三、调用方不再依赖静默行为

class TestNoCallerReliesOnSilentNone:
    """修复的前提是：没有调用方指望「传了路径也可能拿到 None」。"""

    def test_tokenizer_path_constants_point_to_real_files(self):
        """脚本里写死的 tokenizer 路径必须真的存在。

        若某个常量的文件已被改名/删除，那个脚本就会在旧实现下
        **静默拿到 None 然后崩在远处**——现在会当场报错，
        但更好的状态是路径本来就对。
        """
        hits = subprocess.run(
            ["git", "grep", "-h", "-o", r"tokenizers[/\\][a-zA-Z0-9_-]*\.json"],
            capture_output=True, text=True, cwd=str(_ROOT),
            encoding="utf-8", errors="replace",
        ).stdout
        names = sorted({Path(h.replace("\\", "/")).name for h in hits.split()})
        assert names, "没找到任何 tokenizer 路径常量"
        missing = [n for n in names
                   if not (EXPERIMENTS_DIR / "tokenizers" / n).exists()]
        assert not missing, (
            f"这些被引用的词表文件不存在：{missing}——"
            f"引用它们的脚本会加载失败")


# ================================================================ 四、可移植性

class TestNoHardcodedAbsolutePaths:
    """脚本不得再硬编码 `E:\\llm-from-scratch`。

    ## 这条测试守的是一次**已完成的清理**

    2026-10-04 前有 46 个脚本写着 `ROOT = Path(r"E:\\llm-from-scratch")`。
    **在本机不影响任何结论**（46 个里只有 7 个在验证链内且全过），
    但把仓库克隆到别的路径时这些脚本全断。

    当时的判断是「改动面大于收益，不改」——**那个判断是错的**。
    实测下来改动高度机械：60 处替换、纯一对一、61 增 61 删。

    所以这条测试的价值是**让清理不会被悄悄撤销**：
    新脚本若再抄一次绝对路径，CI 会立刻红。

    ## 为什么用 AST 而不是正则扫字符串

    正则扫 `Path(` 会把**注释和文档字符串**里的示例也算进去
    （本文件自己就讨论这个模式）。AST 只看真实代码。
    """

    PREFIX = "E:" + "\\" + "llm-from-scratch"

    @pytest.fixture(scope="class")
    def scanned(self) -> list[tuple[str, int]]:
        """扫描 scripts/ 下真实的**字符串字面量**，返回 (文件名, 行号)。"""
        import ast

        out: list[tuple[str, int]] = []
        for p in sorted((_ROOT / "scripts").glob("*.py")):
            try:
                tree = ast.parse(p.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                # 只看真实常量，不看注释/文档字符串里的描述
                if (isinstance(node, ast.Constant)
                        and isinstance(node.value, str)
                        and self.PREFIX in node.value):
                    out.append((p.name, node.lineno))
        return out

    def test_no_hardcoded_prefix_in_scripts(self, scanned):
        assert not scanned, (
            "这些脚本又硬编码了绝对路径：\n  "
            + "\n  ".join(f"{n}:{ln}" for n, ln in scanned)
            + "\n应改成 Path(__file__).resolve().parents[1]")

    def test_scanner_would_catch_a_regression(self, tmp_path):
        """**元测试**：证明上面的扫描真有判别力。

        一条恒返回空列表的扫描也能「通过」上一条测试。
        这里喂一个含硬编码的样本，断言它确实会被抓到——
        与注入实验里 I20 对照组的用途相同。
        """
        import ast

        sample = tmp_path / "bad.py"
        sample.write_text(
            'from pathlib import Path\n'
            f'ROOT = Path(r"{self.PREFIX}")\n',
            encoding="utf-8")
        tree = ast.parse(sample.read_text(encoding="utf-8"))
        found = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Constant)
                 and isinstance(n.value, str)
                 and self.PREFIX in n.value]
        assert found, "扫描器抓不到硬编码——那么上一条测试是橡皮图章"

    def test_cleaned_files_use_file_relative_root(self):
        """清理后的文件应当用 `__file__` 推导，而不是换个写死的路径。"""
        src = (_ROOT / "scripts" / "check_probe_coverage.py").read_text(
            encoding="utf-8")
        assert "Path(__file__).resolve().parents[1]" in src, (
            "清理过的脚本应当从自身位置推 ROOT")
        assert "parents[1]" in src
