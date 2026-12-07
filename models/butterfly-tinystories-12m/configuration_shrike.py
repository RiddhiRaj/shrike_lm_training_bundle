"""Transformers configuration for ShrikeLM Butterfly models."""

try:
    from transformers import PreTrainedConfig
except ImportError:  # Transformers 4.x spelling
    from transformers import PretrainedConfig as PreTrainedConfig


class ShrikeConfig(PreTrainedConfig):
    model_type = "shrike_lm"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=12_288,
        d_model=192,
        n_layers=6,
        n_q_heads=6,
        n_kv_heads=2,
        ffn_hidden=384,
        ple_dim=96,
        max_position_embeddings=128,
        rope_theta=10_000.0,
        norm_eps=1e-6,
        int4_group_size=128,
        qat_enabled=True,
        use_cache=False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.hidden_size = d_model
        self.n_layers = n_layers
        self.num_hidden_layers = n_layers
        self.n_q_heads = n_q_heads
        self.num_attention_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.num_key_value_heads = n_kv_heads
        self.ffn_hidden = ffn_hidden
        self.intermediate_size = ffn_hidden
        self.ple_dim = ple_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.norm_eps = norm_eps
        self.int4_group_size = int4_group_size
        self.qat_enabled = qat_enabled
        self.use_cache = False
        kwargs.pop("use_cache", None)
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(use_cache=False, tie_word_embeddings=True, **kwargs)

        if d_model % n_q_heads:
            raise ValueError("d_model must be divisible by n_q_heads")
        if n_q_heads % n_kv_heads:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if (d_model // n_q_heads) % 2:
            raise ValueError("The attention head dimension must be even")
