"""盲测第二轮补的 7 条 gate 的回归测试。

## 每条 gate 都要两个方向的用例

只有「注入侧被捕获」是不够的：一条恒返回 ``False`` 的 gate 也能
「抓住」所有注入，同时把所有正常实现都误报成失效。

所以每条 gate 至少要有：

  - **正例**：正确的实现必须通过
  - **反例**：对应的失效必须被捕获

第二类用例才是区分「有判别力」与「恒报警」的唯一手段。
`ci_local.py` 里的假警报率只看注入自带的参照侧，覆盖面比这里窄——
这里的正例是本文件独立构造的，**不依赖注入数据**。

## 七条共同属于同一族

    两个量分开看都对，放在一起才矛盾。

这条族特征决定了它们的测试写法：每条反例都必须**只改动一个量**，
让另一个量保持完全合法。若反例里两个量都坏了，测的就不是
「能不能发现不一致」，而是「能不能发现坏值」——那是另一回事。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from audit.gates import (  # noqa: E402
    gate_g0_position_ids_skip_padding,
    gate_g1_eval_determinism,
    gate_g4_config_fields_effective,
    gate_g4_effective_lr,
    gate_g4_lr_schedule_not_restarted,
    gate_g4_weight_decay_membership,
    gate_g5_decoding_params_honored,
)


# ================================================================ I15 有效学习率

class TestEffectiveLr:
    """有效 lr = base_lr × loss_scale ÷ grad_accum。"""

    def test_correct_scaling_passes(self):
        """声明 1/8、实际 1/8、累积 8 步 —— 有效 lr 未被放大。"""
        r = gate_g4_effective_lr(
            declared_grad_accum=8, declared_loss_scale=0.125,
            observed_loss_scale=0.125, base_lr=2.4e-3)
        assert r.passed, r.detail

    def test_missing_loss_scale_is_caught(self):
        """漏掉缩放：loss_scale 1.0 而声明 0.125 ⇒ 有效 lr ×8。"""
        r = gate_g4_effective_lr(
            declared_grad_accum=8, declared_loss_scale=0.125,
            observed_loss_scale=1.0, base_lr=2.4e-3)
        assert not r.passed
        assert "8" in r.detail or "×8" in r.detail

    def test_detail_reports_the_effective_lr_gap(self):
        """报错信息必须给出**有效 lr** 的两个值，而不只是缩放比。"""
        r = gate_g4_effective_lr(
            declared_grad_accum=8, declared_loss_scale=0.125,
            observed_loss_scale=1.0, base_lr=2.4e-3)
        assert "有效 lr" in r.detail

    def test_nonzero_accum_alone_is_not_a_failure(self):
        """累积步数本身不是问题——只要缩放与之匹配就通过。"""
        r = gate_g4_effective_lr(
            declared_grad_accum=16, declared_loss_scale=1 / 16,
            observed_loss_scale=1 / 16, base_lr=6e-4)
        assert r.passed, r.detail

    def test_independent_measurement_mismatch_is_caught(self):
        """独立测得的有效 lr 与推算值不符时也要报警。"""
        r = gate_g4_effective_lr(
            declared_grad_accum=8, declared_loss_scale=0.125,
            observed_loss_scale=0.125, base_lr=2.4e-3,
            observed_effective_lr=1e-3)      # 推算值是 3.75e-5
        assert not r.passed
        assert "独立测得" in r.detail

    def test_zero_accum_is_rejected(self):
        """累积步数为 0 是非法配置，不能静默通过。"""
        r = gate_g4_effective_lr(
            declared_grad_accum=0, declared_loss_scale=0.125,
            observed_loss_scale=0.125, base_lr=2.4e-3)
        assert not r.passed
        assert "非法" in r.detail


# ================================================================ I16 weight decay 成员

class TestWeightDecayMembership:
    """判据是「no-decay 组必须存在，且装着该排除的 norm/bias」。"""

    GROUPS_OK = [
        {"weight_decay": 0.1, "param_names": ["attn.q_proj.weight",
                                              "mlp.up_proj.weight"]},
        {"weight_decay": 0.0, "param_names": ["norm.weight",
                                              "attn.q_proj.bias"]},
    ]

    def test_excluded_members_present_passes(self):
        """norm/bias 确实在 no-decay 组里 —— 这是**正确**的样子。

        注意方向：判据**不是**「no-decay 组里出现 norm/bias 就报警」——
        它们本来就该在那里。写反方向会让 gate 对正确实现恒报警。
        """
        r = gate_g4_weight_decay_membership(self.GROUPS_OK)
        assert r.passed, r.detail

    def test_no_exclusion_group_is_caught(self):
        """全部 group 都带 wd>0 ⇒ 没有任何参数被排除。"""
        r = gate_g4_weight_decay_membership([
            {"weight_decay": 0.1,
             "param_names": ["attn.q_proj.weight", "norm.weight",
                             "attn.q_proj.bias"]},
        ])
        assert not r.passed
        assert "没有任何参数被排除" in r.detail

    def test_empty_no_decay_group_is_caught(self):
        """存在 no-decay 组但里面一个该排除的参数都没有 ⇒ 组是空壳。"""
        r = gate_g4_weight_decay_membership([
            {"weight_decay": 0.1, "param_names": ["attn.q_proj.weight"]},
            {"weight_decay": 0.0, "param_names": ["attn.q_proj.weight"]},
        ])
        assert not r.passed
        assert "一个 norm/bias 参数都没有" in r.detail

    def test_explicit_name_lists(self):
        """显式给名字列表时走另一分支，方向一致：查「该排除的漏没漏」。"""
        # 全部 norm/bias 都在 no-decay 组 ⇒ 通过
        ok = gate_g4_weight_decay_membership(
            self.GROUPS_OK,
            decay_param_names=["attn.q_proj.weight"],
            no_decay_param_names=["norm.weight", "attn.q_proj.bias"])
        assert ok.passed, ok.detail

        # 有一个 norm/bias 没被列进 no-decay，仍留在 decay 组 ⇒ 报警
        bad = gate_g4_weight_decay_membership(
            self.GROUPS_OK,
            decay_param_names=["attn.q_proj.weight", "norm.weight"],
            no_decay_param_names=["attn.q_proj.bias"])
        assert not bad.passed
        assert "norm.weight" in bad.detail

    def test_empty_groups_rejected(self):
        r = gate_g4_weight_decay_membership([])
        assert not r.passed


# ================================================================ I17 评估确定性

class TestEvalDeterminism:
    """容差默认 0（逐位相同）——放宽容差就会放过 dropout。"""

    def test_identical_repeats_pass(self):
        r = gate_g1_eval_determinism([3.2160, 3.2160, 3.2160])
        assert r.passed, r.detail

    def test_dropout_variance_is_caught(self):
        """重复评估出现差异 ⇒ 未切 eval()。"""
        r = gate_g1_eval_determinism([3.3300, 3.3512, 3.3724])
        assert not r.passed
        assert "eval()" in r.detail or "随机性" in r.detail

    def test_tiny_difference_still_caught(self):
        """**关键用例**：极小差异也必须捕获。

        dropout 带来的差异本身就在 1e-2 量级，任何「工程上够小」的
        容差都会放它过去。所以这里用 1e-7 验证容差确实是 0。
        """
        r = gate_g1_eval_determinism([3.2160, 3.2160 + 1e-7])
        assert not r.passed, "容差被放大了：1e-7 的差异不该通过"

    def test_single_run_is_rejected(self):
        """只跑一次无法判定确定性——必须显式报警，不能默认通过。"""
        r = gate_g1_eval_determinism([3.2160])
        assert not r.passed
        assert "至少重复 2 次" in r.detail

    def test_tolerance_can_be_widened_explicitly(self):
        """容差可显式放宽，但默认必须是 0。"""
        assert gate_g1_eval_determinism(
            [3.2160, 3.2165], tolerance=0.01).passed


# ================================================================ I18 lr 分段重启

def _cosine_warmup(n: int = 200, warmup: int = 20, base: float = 6e-4) -> list[float]:
    import math
    out = []
    for s in range(0, n, 10):
        if s < warmup:
            out.append(base * (s + 1) / warmup)
        else:
            p = min((s - warmup) / max(n - warmup, 1), 1.0)
            out.append(base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))))
    return out


class TestLrScheduleNotRestarted:
    """重启用「峰值之后又升回高位」判定，不是「跌得低」。"""

    def test_normal_cosine_passes(self):
        """**关键正例**：正常 cosine 会一路衰减到很低（末尾 6.4e-5）。

        若判据写成「跌回接近初值就算重启」，这条会误报——
        gate 会对完全正常的实现恒报警，而恒报警比漏检更糟：
        告警会被无视。
        """
        vals = _cosine_warmup()
        r = gate_g4_lr_schedule_not_restarted(list(range(0, 200, 10)), vals)
        assert r.passed, r.detail

    def test_midway_restart_is_caught(self):
        """第 100 步重启 ⇒ 峰值之后出现「低 → 高」。"""
        vals = _cosine_warmup()
        restarted = vals[:10] + vals[:10]      # 后半段从 warmup 重来
        r = gate_g4_lr_schedule_not_restarted(list(range(0, 200, 10)), restarted)
        assert not r.passed
        assert "step" in r.detail or "重启" in r.detail

    def test_initial_warmup_is_not_a_restart(self):
        """**关键正例**：开头的 warmup 本身就是「低 → 高」，不是重启。

        若不先定位峰值再统计，这条会被误算成一次重启。
        """
        only_warmup_then_flat = [1e-5, 2e-4, 4e-4, 6e-4, 6e-4, 6e-4]
        r = gate_g4_lr_schedule_not_restarted(
            list(range(6)), only_warmup_then_flat)
        assert r.passed, r.detail

    def test_expected_restarts_can_be_declared(self):
        """分段续训时重启是**预期**的——声明后应当通过。"""
        vals = _cosine_warmup()
        restarted = vals[:10] + vals[:10]
        ok = gate_g4_lr_schedule_not_restarted(
            list(range(0, 200, 10)), restarted, expected_restarts=1)
        assert ok.passed, ok.detail

        # 声明了 2 次但只发生 1 次 ⇒ 也要报警（记录点可能太稀）
        bad = gate_g4_lr_schedule_not_restarted(
            list(range(0, 200, 10)), restarted, expected_restarts=2)
        assert not bad.passed

    def test_short_series_rejected(self):
        r = gate_g4_lr_schedule_not_restarted([0, 1], [1e-4, 2e-4])
        assert not r.passed


# ================================================================ I19 配置字段生效

class TestConfigFieldsEffective:
    """逐字段比，而不是整体比——报错必须指出**是哪个**字段。"""

    def test_all_fields_effective_passes(self):
        r = gate_g4_config_fields_effective(
            {"rope_theta": 500000.0, "vocab_size": 32000},
            {"rope_theta": 500000.0, "vocab_size": 32000})
        assert r.passed, r.detail

    def test_rope_theta_fallback_is_caught(self):
        """重建时退回默认 10000 ⇒ 必须捕获。"""
        r = gate_g4_config_fields_effective(
            {"rope_theta": 500000.0, "vocab_size": 32000},
            {"rope_theta": 10000.0, "vocab_size": 32000})
        assert not r.passed
        assert "rope_theta" in r.detail

    def test_error_names_the_offending_field(self):
        """**关键**：只说「有不一致」不够——修复需要知道是哪一个。"""
        r = gate_g4_config_fields_effective(
            {"a": 1.0, "b": 2.0, "c": 3.0},
            {"a": 1.0, "b": 99.0, "c": 3.0})
        assert "b" in r.detail
        assert "a" not in r.detail.split("未生效")[1]

    def test_missing_field_in_effective_is_caught(self):
        """配置声明了但生效对象里没有 ⇒ 字段被丢弃。"""
        r = gate_g4_config_fields_effective(
            {"rope_theta": 500000.0, "n_layers": 12},
            {"rope_theta": 500000.0})
        assert not r.passed
        assert "n_layers" in r.detail

    def test_completely_disjoint_keys_are_rejected(self):
        """配置的键在生效对象里**一个都没有** ⇒ 全部字段被丢弃，报警。

        （这条与上一条的差别：上一条只丢一个字段、还剩一个可比；
        这里一个都不剩。两者都必须报警，但报的原因不同。）
        """
        r = gate_g4_config_fields_effective(
            {"a": 1.0}, {"b": 2.0})
        assert not r.passed
        assert "被丢弃" in r.detail and "a" in r.detail

    def test_explicitly_empty_field_list_is_rejected(self):
        """显式传空字段列表 ⇒ 没有可比对的字段，不能默认通过。"""
        r = gate_g4_config_fields_effective(
            {"a": 1.0}, {"a": 1.0}, fields=[])
        assert not r.passed
        assert "没有可比对的字段" in r.detail

    def test_integer_fields_compare_exactly(self):
        r = gate_g4_config_fields_effective(
            {"n_layers": 12}, {"n_layers": 13})
        assert not r.passed


# ================================================================ I21 position_ids

class TestPositionIdsSkipPadding:
    """mask 正确但编号错了——与 padding_mask 守同一批 pad 位的另一面。"""

    def test_left_padding_skips_pad_positions(self):
        """左 padding 2 位、3 个真实 token ⇒ 有效位编号 0,1,2。"""
        r = gate_g0_position_ids_skip_padding(
            [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]],
            [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        assert r.passed, r.detail

    def test_pad_positions_counted_is_caught(self):
        """pad 占了号，真实 token 从 2 开始 ⇒ 捕获。"""
        r = gate_g0_position_ids_skip_padding(
            [[0, 0, 2, 3, 4], [0, 1, 2, 3, 4]],
            [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        assert not r.passed
        assert "pad 位占用" in r.detail or "连续编号" in r.detail

    def test_no_padding_is_indistinguishable(self):
        """**关键正例**：无 padding 时两种编号完全一致。

        这正是这条失效难被发现的原因——单条输入上根本看不出来。
        """
        r = gate_g0_position_ids_skip_padding(
            [[0, 1, 2, 3, 4]], [[1, 1, 1, 1, 1]])
        assert r.passed, r.detail

    def test_right_padding_also_must_skip(self):
        """右 padding 同理：有效位在前，编号仍是 0..k-1。"""
        r = gate_g0_position_ids_skip_padding(
            [[0, 1, 2, 0, 0]], [[1, 1, 1, 0, 0]])
        assert r.passed, r.detail

    def test_ragged_batches_are_supported(self):
        """批量变长天然是 ragged 的，不能要求规整矩阵。"""
        r = gate_g0_position_ids_skip_padding(
            [[0, 1, 2], [0, 1, 2, 3]],
            [[1, 1, 1], [1, 1, 1, 1]])
        assert r.passed, r.detail

    def test_batch_size_mismatch_is_rejected(self):
        r = gate_g0_position_ids_skip_padding(
            [[0, 1, 2]], [[1, 1, 1], [1, 1, 1]])
        assert not r.passed

    def test_row_length_mismatch_is_caught(self):
        """position_ids 与 mask 同一行长度不等 ⇒ 必须报警，不能截断放过。"""
        r = gate_g0_position_ids_skip_padding(
            [[0, 1, 2], [0, 1]], [[1, 1, 1], [1, 1, 1]])
        assert not r.passed
        assert "长度不一致" in r.detail


# ================================================================ I22 解码参数

class TestDecodingParamsHonored:
    """两层判据：参数层 + 行为层。只看参数层等于用配置的自洽冒充行为一致。"""

    def test_greedy_declared_and_observed_passes(self):
        r = gate_g5_decoding_params_honored(
            {"mode": "greedy", "temperature": 0.0},
            {"mode": "greedy", "temperature": 0.0},
            output_hashes=["h0"] * 32)
        assert r.passed, r.detail

    def test_temperature_mismatch_is_caught(self):
        """声明 greedy、实际 temperature=1.0 ⇒ 参数层立刻捕获。"""
        r = gate_g5_decoding_params_honored(
            {"mode": "greedy", "temperature": 0.0},
            {"mode": "greedy", "temperature": 1.0},
            output_hashes=["h0"] * 32)
        assert not r.passed
        assert "temperature" in r.detail

    def test_behavior_layer_catches_params_that_look_right(self):
        """**关键用例**：参数层全对而行为层随机。

        种子未固定、或 temperature=0 没真正传给采样器时，
        声明的键值可以完全正确而输出仍然发散。只看参数层会漏检。
        """
        r = gate_g5_decoding_params_honored(
            {"mode": "greedy", "temperature": 0.0},
            {"mode": "greedy", "temperature": 0.0},
            output_hashes=[f"h{i}" for i in range(27)])
        assert not r.passed, "行为层没生效：参数全对却放过了随机输出"
        assert "确定性" in r.detail

    def test_declared_but_missing_key_is_caught(self):
        r = gate_g5_decoding_params_honored(
            {"mode": "greedy", "temperature": 0.0},
            {"mode": "greedy"},
        )
        assert not r.passed
        assert "缺失" in r.detail

    def test_no_declaration_is_rejected(self):
        """不声明解码参数 ⇒ 报告里的数字不知在什么协议下得到，不能通过。"""
        r = gate_g5_decoding_params_honored({}, {"temperature": 0.0})
        assert not r.passed

    def test_single_output_cannot_verify_determinism(self):
        """声明确定性但只生成 1 条 ⇒ 必须报警，不能默认通过。"""
        r = gate_g5_decoding_params_honored(
            {"mode": "greedy", "temperature": 0.0},
            {"mode": "greedy", "temperature": 0.0},
            output_hashes=["h0"])
        assert not r.passed
        assert "至少重复 2 次" in r.detail

    def test_sampling_mode_skips_behavior_layer(self):
        """非确定性解码时行为层不适用——但不能因此漏掉参数层。"""
        ok = gate_g5_decoding_params_honored(
            {"mode": "sample", "temperature": 1.0},
            {"mode": "sample", "temperature": 1.0},
            output_hashes=[f"h{i}" for i in range(10)])
        assert ok.passed, ok.detail

        bad = gate_g5_decoding_params_honored(
            {"mode": "sample", "temperature": 0.7},
            {"mode": "sample", "temperature": 1.0},
            output_hashes=[f"h{i}" for i in range(10)])
        assert not bad.passed


# ================================================================ 元层面：这批 gate 的纪律

class TestBackfillDiscipline:
    """补 gate 之后，这批变异**不再算盲测**。"""

    def test_backfilled_ids_are_recorded(self):
        from audit.injections import BACKFILLED_IDS
        assert len(BACKFILLED_IDS) == 10, sorted(BACKFILLED_IDS)

    def test_control_group_id_is_not_backfilled(self):
        """I20 是对照组，本来就是**现有 gate** 抓的，不算补。"""
        from audit.injections import BACKFILLED_IDS
        assert "I20" not in BACKFILLED_IDS

    def test_i11_is_not_backfilled(self):
        """I11 当初就被现有 gate（tokenizer_pair）抓住了，没有空白可补。"""
        from audit.injections import BACKFILLED_IDS
        assert "I11" not in BACKFILLED_IDS

    def test_round2_recheck_covers_exactly_the_new_gaps(self):
        """复检表必须**恰好**覆盖第二轮暴露的 7 个空白。"""
        from audit.injections import (
            BLIND_IDS_ROUND2, RECHECK_CHECKS_ROUND2,
        )
        gaps = BLIND_IDS_ROUND2 - {"I20"}      # I20 是对照组，本来就被抓住
        assert set(RECHECK_CHECKS_ROUND2) == gaps, (
            f"复检表 {sorted(RECHECK_CHECKS_ROUND2)} vs 空白 {sorted(gaps)}")

    def test_recheck_tables_are_disjoint(self):
        """两轮的复检表不能重叠——重叠会让同一个变异被算两次。"""
        from audit.injections import RECHECK_CHECKS, RECHECK_CHECKS_ROUND2
        assert not (set(RECHECK_CHECKS) & set(RECHECK_CHECKS_ROUND2))

    @pytest.mark.parametrize("iid", sorted(
        ["I15", "I16", "I17", "I18", "I19", "I21", "I22"]))
    def test_each_backfilled_variant_is_actually_caught(self, iid):
        """**这条是补 gate 的全部意义**：补了就得有效。

        参照侧必须通过、注入侧必须被捕获——两个方向都要验。
        """
        from audit.injections import RECHECK_CHECKS_ROUND2, build_all
        inj = {i.id: i for i in build_all()}[iid]
        checks = RECHECK_CHECKS_ROUND2[iid]
        assert checks, f"{iid} 的复检表为空"

        caught = False
        for name, fn in checks:
            ref = fn(inj.reference, inj.reference)
            assert ref.passed, f"{iid} / {name} 参照侧误报：{ref.detail}"
            if not fn(inj.reference, inj.injected).passed:
                caught = True
        assert caught, f"{iid} 补的 gate 没抓住它"
