"""Model geometry shared by the offline launcher and the vLLM worker."""

from collections.abc import Mapping


# 当前 Prefill 使用 Flash SDPA；FDM 要求一个 FP16 向量整除 4 KiB 页。
SUPPORTED_HEAD_SIZES = tuple(dim for dim in range(8, 257, 8) if 4096 % (dim * 2) == 0)


def model_geometry(config):
    get = config.get if isinstance(config, Mapping) else (
        lambda name, default=None: getattr(config, name, default))
    kind = get("model_type")
    if kind not in ("llama", "opt"):
        raise ValueError("CEMU supports Llama and OPT models only")
    layers, heads, hidden = (get(name) for name in (
        "num_hidden_layers", "num_attention_heads", "hidden_size"))
    if any(type(value) is not int or value <= 0 for value in (layers, heads, hidden)):
        raise ValueError("invalid model layer/head geometry")
    # OPTAttention uses MHA and hidden_size // num_attention_heads. Its config
    # does not define num_key_value_heads, and it does not use Llama's RoPE.
    dim = get("head_dim") if kind == "llama" else None
    if dim is None:
        if hidden % heads:
            raise ValueError("hidden size must be divisible by the query head count to infer head_dim")
        dim = hidden // heads
    kv_heads = heads if kind == "opt" else get("num_key_value_heads", heads)
    if type(kv_heads) is not int or kv_heads <= 0 or heads % kv_heads:
        raise ValueError("invalid KV head grouping")
    if type(dim) is not int or dim not in SUPPORTED_HEAD_SIZES:
        raise ValueError(f"head_dim={dim} incompatible with Flash Prefill / FP16 FDM pages; "
                         f"supported sizes: {SUPPORTED_HEAD_SIZES}")
    # Both local vLLM model implementations pass unscaled Q to Attention.
    # Old FlexGen's scale=1 default must not be used for vLLM OPT.
    return layers, heads, kv_heads, dim, dim**-0.5
