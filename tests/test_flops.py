import pytest

from teachclm.metrics.flops import CallRecord, episode_flops, to_atif

N_BODY_9B = 6.9196e9
N_LAYERS_9B, HIDDEN_9B = 8, 4096


def ids(start, n):
    return list(range(start, start + n))


def test_append_only_matches_hand_computation():
    # call 1: 32-token prompt (2 blocks of 16), call 2: same prompt + 16 new tokens
    p1 = ids(0, 32)
    p2 = p1 + ids(1000, 16)
    out = episode_flops([CallRecord(p1, 8), CallRecord(p2, 8)], model_key="9b")

    assert out["naive_prefill_tokens"] == 32 + 48
    assert out["cache_aware_prefill_tokens"] == 32 + 16  # second call only pays for its new block
    assert out["completion_tokens"] == 16
    assert out["n_reprefill_turns"] == 0

    attn_pairs = 32 ** 2 / 2 + (48 ** 2 - 32 ** 2) / 2
    decode_pairs = (16 / 2) * 80 + 16 ** 2 / (2 * 2)
    expected = 2 * N_BODY_9B * (48 + 16) + 4 * N_LAYERS_9B * HIDDEN_9B * (attn_pairs + decode_pairs)
    assert out["cache_aware_flops"] == pytest.approx(expected)


def test_edit_reprefills_and_cuts_a_segment():
    p1 = ids(0, 32)
    p2 = ids(500, 16) + p1[16:]  # first block rewritten: nothing after it is reusable
    traj = to_atif([CallRecord(p1, 4), CallRecord(p2, 4)])
    assert len(traj.segments) == 2

    out = episode_flops([CallRecord(p1, 4), CallRecord(p2, 4)], model_key="9b")
    assert out["cache_aware_prefill_tokens"] == out["naive_prefill_tokens"] == 64
    assert out["n_reprefill_turns"] == 1


def test_shorter_context_after_edit_costs_less_later():
    # after deleting old material, later appends are cheaper than with the full context kept
    long_ctx = ids(0, 320)
    kept = ids(0, 32)
    full = [CallRecord(long_ctx, 8), CallRecord(long_ctx + ids(9000, 16), 8)]
    edited = [CallRecord(long_ctx, 8), CallRecord(kept + ids(9000, 16), 8)]
    assert episode_flops(edited)["naive_prefill_tokens"] < episode_flops(full)["naive_prefill_tokens"]


def test_aux_tokens_are_billed():
    calls = [CallRecord(ids(0, 32), 8)]
    base = episode_flops(calls)
    with_aux = episode_flops(calls, aux_prefill_tokens=100, aux_gen_tokens=20, n_aux_calls=1)
    assert with_aux["naive_prefill_tokens"] == base["naive_prefill_tokens"] + 100
    assert with_aux["cache_aware_prefill_tokens"] == base["cache_aware_prefill_tokens"] + 100
    assert with_aux["completion_tokens"] == base["completion_tokens"] + 20
    assert with_aux["cache_aware_flops"] > base["cache_aware_flops"]


def test_unknown_size_uses_explicit_n_body_linear_only():
    out = episode_flops([CallRecord(ids(0, 32), 8)], model_key=None, n_body=1.5e9)
    assert out["includes_attention"] is False
    assert out["cache_aware_flops"] == pytest.approx(2 * 1.5e9 * (32 + 8))


def test_rejects_missing_token_ids():
    with pytest.raises(ValueError):
        episode_flops([CallRecord([], 3)])
    with pytest.raises(ValueError):
        episode_flops([])
