from torch import nn
import torch
import json
import os
import re
import numpy as np
from layers import TransformerEncoder, GatedFusion


class DVCFREL(nn.Module):
    def __init__(self, user_num, item_num, args):
        super(DVCFREL, self).__init__()
        self.kwargs = {'user_num': user_num, 'item_num': item_num, 'args': args}
        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.args = args
        self.hidden_size = args.hidden_size
        self.fusion_type = args.fusion_type
        self.id_emb = nn.Embedding(self.item_num + 1, args.hidden_size, padding_idx=0)

        self.id_pos_emb = torch.nn.Embedding(args.maxlen + 1, args.hidden_size, padding_idx=0)
        self.language_pos_emb = torch.nn.Embedding(args.maxlen + 1, args.hidden_size, padding_idx=0)

        self.hierarchical_item_emb = nn.Embedding(args.semantic_id_nums + 1, args.hidden_size, padding_idx=0)
        self.hierarchical_item_id_path = os.path.join(args.data_root_dir, args.dataset,
                                                      args.dataset + "_item" + args.file_suffix)
        self.item_mapping = torch.LongTensor(self.init_mapping(self.hierarchical_item_id_path)).to(self.dev)

        self.language_emb_path = os.path.join(args.data_root_dir, args.dataset, args.embedding_model + "_item_emb.npy")
        self.language_emb = nn.Embedding.from_pretrained(self.init_language_embedding(self.language_emb_path),
                                                         freeze=True)

        self.hierarchical_user_emb = nn.Embedding(args.semantic_id_nums + 1, args.hidden_size, padding_idx=0)
        self.hierarchical_user_id_path = os.path.join(args.data_root_dir, args.dataset,
                                                      args.dataset + "_user" + args.file_suffix)
        self.user_mapping = torch.LongTensor(self.init_mapping(self.hierarchical_user_id_path)).to(self.dev)

        if args.hidden_size < 256:
            adapter_dim = 256
        else:
            adapter_dim = args.hidden_size
        self.adapter = nn.Sequential(
            nn.Linear(adapter_dim, adapter_dim * 4),
            nn.LeakyReLU(),
            nn.Linear(adapter_dim * 4, args.hidden_size)
        )

        self.trm_encoder = TransformerEncoder(
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            hidden_size=args.hidden_size,
            hidden_dropout_prob=args.hidden_dropout_prob,
            attn_dropout_prob=args.attn_dropout_prob,
            layer_norm_eps=args.layer_norm_eps,
            p=args.p
        )
        self.fusion_type = args.fusion_type
        if self.fusion_type == 'gate':
            self.gate_id_fusion = GatedFusion(args.hidden_size)

        self.id_LayerNorm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.language_LayerNorm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.rec_lambda = args.rec_lambda
        self.ce_loss = nn.CrossEntropyLoss()
        self.apply(self._init_weights)

    def init_mapping(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            offsets = {'a': 0, 'b': 256, 'c': 512, 'd': 768}
            rows = [
                [offsets[m.group(1)] + int(m.group(2)) + 1
                 for m in map(lambda x: re.match(r'<([a-d])_(\d+)>', x), row)]
                for key, row in sorted(data.items(), key=lambda x: int(x[0]))
            ]
            return np.vstack([[0] * len(rows[0])] + rows)

    def init_language_embedding(self, path):
        language_embedding = np.load(path)
        language_mean = np.mean(language_embedding, axis=0)
        cov = np.cov(language_embedding - language_mean, rowvar=False)
        U, S, _ = np.linalg.svd(cov, full_matrices=False)
        if self.hidden_size < 256:
            clipped_dim = 256
        else:
            clipped_dim = self.hidden_size
        Projection_matrix = U[..., :clipped_dim]
        Diagnals = np.sqrt(1 / S)[:clipped_dim]
        Projection_matrix = Projection_matrix.dot(np.diag(Diagnals))
        language_embs = torch.tensor((language_embedding - language_mean).dot(Projection_matrix),
                                     dtype=torch.float32)
        padding_vector = torch.zeros(1, language_embs.shape[1], dtype=language_embs.dtype)
        weights = torch.cat([padding_vector, language_embs], dim=0)
        return weights

    def user_emb_fusion(self, uids, id_hidden_states, language_hidden_states):
        if self.fusion_type == "gate":
            user_emb = self.hierarchical_user_emb(self.user_mapping[uids]).sum(dim=-2)
            id_hidden_states = self.gate_id_fusion(id_hidden_states[:, -1, :], user_emb)
            language_hidden_states = language_hidden_states[:, -1, :]
        elif self.fusion_type == "sum":
            id_hidden_states = id_hidden_states[:, -1, :] + self.hierarchical_user_emb(self.user_mapping[uids]).sum(
                dim=-2)
            language_hidden_states = language_hidden_states[:, -1, :]
        else:
            id_hidden_states = id_hidden_states[:, -1, :]
            language_hidden_states = language_hidden_states[:, -1, :]

        return id_hidden_states, language_hidden_states

    def _init_weights(self, module):
        if module is self.language_emb:
            return
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight.data[module.padding_idx].fill_(0)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_item_emb(self, x):
        id_emb = self.id_emb(x)
        hierarchical_emb = self.hierarchical_item_emb(self.item_mapping[x]).sum(dim=-2)
        language_emb = self.adapter(self.language_emb(x))
        return id_emb, hierarchical_emb, language_emb

    def get_all_item_emb(self):
        x = torch.arange(1, self.item_num + 1, dtype=torch.long).to(self.dev)
        id_emb = self.id_emb(x)
        hierarchical_emb = self.hierarchical_item_emb(self.item_mapping[x]).sum(dim=-2)
        language_emb = self.adapter(self.language_emb(x))
        return id_emb, hierarchical_emb, language_emb

    def get_attention_mask(self, log_seqs):
        attention_mask = (log_seqs > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long().to(self.dev)
        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask_0_1 = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask_0_1) * -10000.0
        return extended_attention_mask

    def forward(self, uids, sequences):
        mask = (sequences != 0).long()
        seqs_id_emb, seqs_hierarchical_emb, seqs_language_emb = self.get_item_emb(sequences)
        seqs_id_emb = seqs_id_emb * mask.unsqueeze(-1)
        seqs_hierarchical_emb = seqs_hierarchical_emb * mask.unsqueeze(-1)
        seqs_language_emb = seqs_language_emb * mask.unsqueeze(-1)

        positions = mask.cumsum(dim=1) * mask

        id_pos_emb = self.id_pos_emb(positions)
        language_pos_emb = self.language_pos_emb(positions)

        id_input_tensor = self.dropout(self.id_LayerNorm(seqs_id_emb + seqs_hierarchical_emb + id_pos_emb))
        language_input_tensor = self.dropout(self.language_LayerNorm(seqs_language_emb + language_pos_emb))

        extended_attention_mask = self.get_attention_mask(sequences)

        outputs = self.trm_encoder(
            id_input_tensor,
            language_input_tensor,
            extended_attention_mask,
            mask)

        id_hidden_states, language_hidden_states = outputs
        id_hidden_states, language_hidden_states = self.user_emb_fusion(uids, id_hidden_states,
                                                                        language_hidden_states)
        return id_hidden_states, language_hidden_states

    def calculate_loss(self, uids, sequences, targets):
        id_hidden_states, language_hidden_states = self.forward(uids, sequences)
        id_emb, hierarchical_emb, language_emb = self.get_all_item_emb()
        id_logits = torch.matmul(id_hidden_states, (id_emb + hierarchical_emb).transpose(0, 1))
        language_logits = torch.matmul(language_hidden_states, language_emb.transpose(0, 1))
        fusion_logits = self.rec_lambda * id_logits + (1 - self.rec_lambda) * language_logits
        id_cross_logits = torch.matmul(id_hidden_states, language_emb.transpose(0, 1))
        language_cross_logits = torch.matmul(language_hidden_states, (id_emb + hierarchical_emb).transpose(0, 1))
        rec_loss = self.ce_loss(fusion_logits, targets)
        id_cross_loss = self.ce_loss(id_cross_logits, targets)
        language_cross_loss = self.ce_loss(language_cross_logits, targets)

        return rec_loss, id_cross_loss, language_cross_loss

    def predict(self, uids, sequences):
        id_hidden_states, language_hidden_states = self.forward(uids, sequences)
        id_emb, hierarchical_emb, language_emb = self.get_all_item_emb()
        scores = self.rec_lambda * torch.matmul(id_hidden_states, (id_emb + hierarchical_emb).transpose(0, 1)) + (
                1 - self.rec_lambda) * torch.matmul(
            language_hidden_states, language_emb.transpose(0, 1))
        return scores
