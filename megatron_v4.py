"""Single-layer Megatron Core 0.21.0 GDN training adapter (dense DP only)."""
import torch
import torch.nn.functional as F
from megatron.core import parallel_state as ps
from megatron.core.ops.norm.torch_norm import WrappedTorchNorm
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import GatedDeltaNet, GatedDeltaNetSubmodules, HAVE_FLA
from megatron.core.ssm.gated_delta_net.common import l2norm
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.transformer_config import TransformerConfig

from v4_ops import compact_qkv, gated_norm


class V4GatedDeltaNet(GatedDeltaNet):
    """Inherit projections, causal conv, recurrence and checkpoint naming.

    Keep Q/K compact through FLA's grouped-value forward and backward, and
    pass the strided Z view directly to a BF16 gated RMSNorm autograd kernel.
    """

    def _setup_variant_attrs(self):
        super()._setup_variant_attrs()
        if (self.tp_size != 1 or self.cp_size != 1 or self.config.pipeline_model_parallel_size != 1
                or self.config.sequence_parallel or self.gdn_backend != "fla"
                or self.config.params_dtype != torch.bfloat16 or not self.use_qk_l2norm
                or self.activation != "silu" or self.config.normalization != "RMSNorm"
                or self.key_head_dim != 128 or self.value_head_dim != 128
                or self.config.layernorm_zero_centered_gamma or self.config.deterministic_mode
                or self.gdn_pre_gated_delta_rule_fusion or self.config.gdn_gated_output_norm_fusion):
            raise ValueError("Unsupported V4 configuration. Use build_layer() for this experiment.")
        self.compact_calls = self.norm_calls = 0

    def forward(self, hidden_states, attention_mask=None, inference_context=None,
                packed_seq_params=None, sequence_len_offset=None, **kwargs):
        if (inference_context is not None or kwargs.get("inference_params") is not None
                or packed_seq_params is not None or attention_mask is not None
                or sequence_len_offset is not None):
            raise ValueError("V4 targets dense unpadded training without KV cache")
        return super().forward(hidden_states, attention_mask=None, **kwargs)

    def _prepare_input_for_gated_delta_rule(self, qkv, gate, A_log_local_cp,
                                            dt_bias_local_cp, batch, seq_len,
                                            *gate_feats, cp_size_headwise=None):
        if cp_size_headwise not in (None, 1):
            raise ValueError("This V4 benchmark is DP only")
        q, k, v = compact_qkv(qkv, self.num_key_heads, self.num_value_heads, l2norm)
        g, gates = self._compute_gates(A_log_local_cp, dt_bias_local_cp,
                                       batch, seq_len, *gate_feats)
        self.compact_calls += 1
        return dict(q=q, k=k, v=v, gate=gate, g=g.contiguous(), **gates)

    def _apply_gated_norm(self, x, gate):
        self.norm_calls += 1
        return gated_norm(x, gate, self.out_norm.weight, self.out_norm.eps)


def build_layer(mode, groups):
    if mode not in ("native", "v4", "native_post"):
        raise ValueError(mode)
    if not HAVE_FLA:
        raise RuntimeError("Megatron could not load FLA. Run check_env.py")
    cfg = TransformerConfig(
        num_layers=1, hidden_size=2048, num_attention_heads=16, ffn_hidden_size=4096,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        sequence_parallel=False, bf16=True, params_dtype=torch.bfloat16,
        hidden_dropout=0., attention_dropout=0., add_bias_linear=False,
        normalization="RMSNorm", layernorm_epsilon=1e-6,
        layernorm_zero_centered_gamma=False, persist_layer_norm=False,
        activation_func=F.silu, gradient_accumulation_fusion=False,
        experimental_attention_variant="gdn", linear_attention_freq=[1],
        linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        gdn_kernel_backend="fla", gdn_pre_gated_delta_rule_fusion=False,
        gdn_gated_output_norm_fusion=(mode == "native_post"),
    )
    modules = GatedDeltaNetSubmodules(
        in_proj=ColumnParallelLinear, out_norm=WrappedTorchNorm, out_proj=RowParallelLinear
    )
    cls = V4GatedDeltaNet if mode == "v4" else GatedDeltaNet
    layer = cls(config=cfg, submodules=modules, layer_number=1, pg_collection=groups,
                bias=False, conv_bias=False, use_qk_l2norm=True, A_init_range=(0.01,16.))
    layer.to(device=torch.device("cuda", torch.cuda.current_device()), dtype=torch.bfloat16)
    # WrappedTorchNorm creates torch.nn.RMSNorm. The optional upstream post
    # fusion reads this attribute, normally supplied by Transformer Engine.
    layer.out_norm.zero_centered_gamma = False
    return layer.train()


def get_groups():
    return ProcessGroupCollection(tp=ps.get_tensor_model_parallel_group(),
                                  cp=ps.get_context_parallel_group(),
                                  dp=ps.get_data_parallel_group())
