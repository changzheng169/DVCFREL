import copy
import math
from torch import nn
import torch
import torch.nn.functional as fn


class GatedFusion(nn.Module):
    def __init__(self, hidden_size):
        super(GatedFusion, self).__init__()
        self.gate_linear = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, hidden_states, user_emb):
        gate_input = torch.cat([hidden_states, user_emb], dim=-1)
        gate = torch.sigmoid(self.gate_linear(gate_input))
        output = hidden_states + gate * user_emb
        return output


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_size, hidden_dropout_prob, layer_norm_eps, hidden_act="gelu"):
        super(PointWiseFeedForward, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, hidden_size * 4)
        self.intermediate_act_fn = self.get_hidden_act(hidden_act)

        self.dense_2 = nn.Linear(hidden_size * 4, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def get_hidden_act(self, act):
        ACT2FN = {
            "gelu": self.gelu,
            "relu": fn.relu,
            "swish": self.swish,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def gelu(self, x):
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob):
        super(MultiHeadAttention, self).__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, n_heads)
            )
        self.num_attention_heads = n_heads
        self.attention_head_size = int(hidden_size / n_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.attn_dropout = nn.Dropout(attn_dropout_prob)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, x):
        pass


class MultiHeadSelfAttention(MultiHeadAttention):
    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps):
        super(MultiHeadSelfAttention, self).__init__(n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob)
        self.info_value = nn.Linear(hidden_size, self.all_head_size)
        self.info_query = nn.Linear(hidden_size, self.all_head_size)
        self.info_key = nn.Linear(hidden_size, self.all_head_size)

        self.info_dense = nn.Linear(self.all_head_size, hidden_size)
        self.info_LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, x):
        info_input_tensor, attention_mask = x
        info_value_layer = self.transpose_for_scores(self.info_value(info_input_tensor))
        info_query_layer = self.transpose_for_scores(self.info_query(info_input_tensor))
        info_key_layer = self.transpose_for_scores(self.info_key(info_input_tensor))

        info_attention_scores = torch.matmul(info_query_layer, info_key_layer.transpose(-1, -2))
        attention_scores_by_fusion = info_attention_scores / math.sqrt(
            self.attention_head_size)
        attention_scores_by_fusion = attention_scores_by_fusion + attention_mask
        attention_probs = self.attn_dropout(nn.Softmax(dim=-1)(attention_scores_by_fusion))

        info_context_layer = torch.matmul(attention_probs, info_value_layer)
        info_context_layer = info_context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = info_context_layer.size()[:-2] + (self.all_head_size,)

        info_context_layer = info_context_layer.view(*new_context_layer_shape)
        info_hidden_states = self.info_dense(info_context_layer)
        info_hidden_states = self.out_dropout(info_hidden_states)
        info_hidden_states = self.info_LayerNorm(info_hidden_states + info_input_tensor)
        return info_hidden_states, nn.Softmax(dim=-1)(attention_scores_by_fusion)


class MultiHeadCrossAttention(MultiHeadAttention):
    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps):
        super(MultiHeadCrossAttention, self).__init__(n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, )
        self.id_value = nn.Linear(hidden_size, self.all_head_size)
        self.id_query = nn.Linear(hidden_size, self.all_head_size)
        self.id_key = nn.Linear(hidden_size, self.all_head_size)

        self.language_value = nn.Linear(hidden_size, self.all_head_size)
        self.language_query = nn.Linear(hidden_size, self.all_head_size)
        self.language_key = nn.Linear(hidden_size, self.all_head_size)

        self.id_dense = nn.Linear(self.all_head_size, hidden_size)
        self.id_LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

        self.language_dense = nn.Linear(self.all_head_size, hidden_size)
        self.language_LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, x):
        id_input_tensor, language_input_tensor, attention_mask = x

        id_query_layer = self.transpose_for_scores(self.id_query(id_input_tensor))
        id_key_layer = self.transpose_for_scores(self.id_key(id_input_tensor))
        id_value_layer = self.transpose_for_scores(self.id_value(id_input_tensor))

        language_query_layer = self.transpose_for_scores(self.language_query(language_input_tensor))
        language_key_layer = self.transpose_for_scores(self.language_key(language_input_tensor))
        language_value_layer = self.transpose_for_scores(self.language_value(language_input_tensor))

        id_attention_scores = torch.matmul(id_query_layer, language_key_layer.transpose(-1, -2))
        language_attention_scores = torch.matmul(language_query_layer, id_key_layer.transpose(-1, -2))

        id_scores_by_fusion = id_attention_scores / math.sqrt(
            self.attention_head_size) + attention_mask

        language_scores_by_fusion = language_attention_scores / math.sqrt(
            self.attention_head_size) + attention_mask

        id_attention_probs = self.attn_dropout(nn.Softmax(dim=-1)(id_scores_by_fusion))
        language_attention_probs = self.attn_dropout(nn.Softmax(dim=-1)(language_scores_by_fusion))

        id_context_layer = torch.matmul(id_attention_probs, language_value_layer)
        id_context_layer = id_context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = id_context_layer.size()[:-2] + (self.all_head_size,)

        id_context_layer = id_context_layer.view(*new_context_layer_shape)
        id_hidden_states = self.id_dense(id_context_layer)
        id_hidden_states = self.out_dropout(id_hidden_states)
        id_hidden_states = self.id_LayerNorm(id_hidden_states + id_input_tensor)

        language_context_layer = torch.matmul(language_attention_probs, id_value_layer)
        language_context_layer = language_context_layer.permute(0, 2, 1, 3).contiguous()
        language_context_layer = language_context_layer.view(*new_context_layer_shape)

        language_hidden_states = self.language_dense(language_context_layer)
        language_hidden_states = self.out_dropout(language_hidden_states)
        language_hidden_states = self.language_LayerNorm(language_hidden_states + language_input_tensor)

        return id_hidden_states, language_hidden_states


class SelfFrequencyLayer(nn.Module):
    def __init__(self,
                 hidden_size=256,
                 hidden_dropout_prob=0.5,
                 layer_norm_eps=1e-8,
                 p=4
                 ):
        super(SelfFrequencyLayer, self).__init__()
        self.p = p
        self.out_dropout = nn.Dropout(hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.weight = nn.Parameter(torch.randn(1, 1, hidden_size))

    def forward(self, input_tensor):
        B, L, D = input_tensor.shape
        x_fft = torch.fft.rfft(input_tensor, dim=1, norm='ortho')
        low_fft = x_fft.clone()
        low_fft[:, self.p:, :] = 0
        low_pass = torch.fft.irfft(low_fft, n=L, dim=1, norm='ortho')
        high_pass = input_tensor - low_pass
        sequence_emb_out = low_pass + (self.weight ** 2) * high_pass
        hidden_states = self.out_dropout(sequence_emb_out)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class SelfBlock(nn.Module):
    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps, p):
        super(SelfBlock, self).__init__()
        self.id_multi_head_self_attention = MultiHeadSelfAttention(n_heads, hidden_size, hidden_dropout_prob,
                                                                   attn_dropout_prob, layer_norm_eps)
        self.language_multi_head_self_attention = MultiHeadSelfAttention(n_heads, hidden_size, hidden_dropout_prob,
                                                                         attn_dropout_prob, layer_norm_eps)
        self.id_feed_forward = PointWiseFeedForward(hidden_size, hidden_dropout_prob, layer_norm_eps)
        self.language_feed_forward = PointWiseFeedForward(hidden_size, hidden_dropout_prob, layer_norm_eps)
        self.id_frequency_layer = SelfFrequencyLayer(hidden_size, hidden_dropout_prob, layer_norm_eps, p)
        self.language_frequency_layer = SelfFrequencyLayer(hidden_size, hidden_dropout_prob, layer_norm_eps, p)
        self.fusion_gate_id = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Sigmoid())
        self.fusion_gate_text = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Sigmoid())

    def forward(self, id_hidden_states, language_hidden_states, attention_mask):
        id_attention_output = self.id_multi_head_self_attention((id_hidden_states, attention_mask))
        language_attention_output = self.language_multi_head_self_attention((language_hidden_states, attention_mask))

        id_freq_output = self.id_frequency_layer(id_hidden_states)
        language_freq_output = self.language_frequency_layer(language_hidden_states)

        concat_id = torch.cat([id_attention_output, id_freq_output], dim=-1)
        alpha_id = self.fusion_gate_id(concat_id)
        id_fusion_output = alpha_id * id_attention_output + (1 - alpha_id) * id_freq_output

        concat_language = torch.cat([language_attention_output, language_freq_output], dim=-1)
        alpha_text = self.fusion_gate_text(concat_language)
        language_fusion_output = alpha_text * language_attention_output + (1 - alpha_text) * language_freq_output

        id_output = self.id_feed_forward(id_fusion_output)
        language_output = self.language_feed_forward(language_fusion_output)

        return id_output, language_output


class DynamicCrossFreqLayer(nn.Module):
    def __init__(self,
                 hidden_size=256,
                 hidden_dropout_prob=0.5,
                 layer_norm_eps=1e-8,
                 seq_len=20
                 ):
        super(DynamicCrossFreqLayer, self).__init__()
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.down = nn.Linear(hidden_size, hidden_size // 4)
        self.up = nn.Linear(hidden_size // 4, hidden_size * 2)
        self.freq_learner = nn.Parameter(torch.randn(1, seq_len // 2 + 1, hidden_size) * 0.02 + 1.0)
        self.phase_learner = nn.Parameter(torch.randn(1, seq_len // 2 + 1, hidden_size) * 0.02)

    def gelu(self, x):
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def param_generator(self, ctrl_context):
        raw_params = self.up(self.gelu(self.down(ctrl_context)))
        mag_base, phase_base = raw_params.chunk(2, dim=-1)
        mag_gate = mag_base.unsqueeze(1) * self.freq_learner
        phase_gate = phase_base.unsqueeze(1) + self.phase_learner
        mag_scale = torch.sigmoid(mag_gate) * 2.0

        phase_shift = torch.tanh(phase_gate) * math.pi

        filter_real = mag_scale * torch.cos(phase_shift)
        filter_imag = mag_scale * torch.sin(phase_shift)

        return filter_real, filter_imag, mag_scale, phase_shift

    def forward(self, x_controller, x_signal):
        B, L, D = x_controller.shape
        f_signal = torch.fft.rfft(x_signal, dim=1, norm='ortho')
        ctrl_global = torch.mean(x_controller, dim=1)
        filter_real, filter_imag, mag, phase = self.param_generator(ctrl_global)
        sig_real = f_signal.real
        sig_imag = f_signal.imag
        out_real = sig_real * filter_real - sig_imag * filter_imag
        out_imag = sig_real * filter_imag + sig_imag * filter_real
        f_out = torch.complex(out_real, out_imag)
        x_extracted = torch.fft.irfft(f_out, n=L, dim=1, norm='ortho')
        output = self.LayerNorm(x_controller + self.dropout(x_extracted))
        return output


class CrossBlock(nn.Module):
    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps):
        super(CrossBlock, self).__init__()

        self.multi_head_cross_attention = MultiHeadCrossAttention(n_heads, hidden_size, hidden_dropout_prob,
                                                                  attn_dropout_prob, layer_norm_eps)
        self.hybrid_feed_forward = PointWiseFeedForward(hidden_size, hidden_dropout_prob, layer_norm_eps)
        self.dynamic_freq_id_learns_text = DynamicCrossFreqLayer(hidden_size, hidden_dropout_prob, layer_norm_eps)
        self.dynamic_freq_text_learns_id = DynamicCrossFreqLayer(hidden_size, hidden_dropout_prob, layer_norm_eps)
        self.fusion_gate_id = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Sigmoid())
        self.fusion_gate_text = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Sigmoid())

    def forward(self, id_hidden_states, language_hidden_states, attention_mask):
        id_attention_output, language_attention_output = self.multi_head_cross_attention(
            (id_hidden_states, language_hidden_states, attention_mask))

        id_freq_output = self.dynamic_freq_id_learns_text(id_hidden_states, language_hidden_states)
        language_freq_output = self.dynamic_freq_text_learns_id(language_hidden_states, id_hidden_states)

        concat_id = torch.cat([id_attention_output, id_freq_output], dim=-1)
        alpha_id = self.fusion_gate_id(concat_id)
        id_fusion_output = alpha_id * id_attention_output + (1 - alpha_id) * id_freq_output

        concat_language = torch.cat([language_attention_output, language_freq_output], dim=-1)
        alpha_text = self.fusion_gate_text(concat_language)
        language_fusion_output = alpha_text * language_attention_output + (1 - alpha_text) * language_freq_output

        id_output = self.hybrid_feed_forward(id_fusion_output)
        language_output = self.hybrid_feed_forward(language_fusion_output)
        return id_output, language_output


class TransformerEncoder(nn.Module):
    def __init__(self,
                 n_layers=2,
                 n_heads=1,
                 hidden_size=256,
                 hidden_dropout_prob=0.5,
                 attn_dropout_prob=0.5,
                 layer_norm_eps=1e-12,
                 p=4
                 ):
        super(TransformerEncoder, self).__init__()
        self.n_layers = n_layers
        self_layer = SelfBlock(n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps, p)
        cross_layer = CrossBlock(n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps)
        self.self_layers = nn.ModuleList([copy.deepcopy(self_layer) for _ in range(n_layers)])
        self.cross_layers = nn.ModuleList([copy.deepcopy(cross_layer) for _ in range(n_layers)])

    def forward(self, id_hidden_states, language_hidden_states, attention_mask, padding_mask):
        for layer_index in range(self.n_layers):
            id_hidden_states, language_hidden_states = self.cross_layers[layer_index](id_hidden_states,
                                                                                      language_hidden_states,
                                                                                      attention_mask)

            id_hidden_states = id_hidden_states * padding_mask.unsqueeze(-1)
            language_hidden_states = language_hidden_states * padding_mask.unsqueeze(-1)
            id_hidden_states, language_hidden_states = self.self_layers[layer_index](id_hidden_states,
                                                                                     language_hidden_states,
                                                                                     attention_mask)
            id_hidden_states = id_hidden_states * padding_mask.unsqueeze(-1)
            language_hidden_states = language_hidden_states * padding_mask.unsqueeze(-1)

            return id_hidden_states, language_hidden_states
