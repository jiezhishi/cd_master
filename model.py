import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error
from EduCDM import CDM


def weighted_bce_loss(pred, target, instance_weight=None):
    pred = torch.clamp(pred, 1e-7, 1.0 - 1e-7)
    loss = F.binary_cross_entropy(pred, target, reduction="none")
    if instance_weight is None:
        return loss.mean()
    weight = instance_weight.to(dtype=loss.dtype, device=loss.device)
    return (loss * weight).sum() / weight.sum().clamp_min(1e-8)


def pairwise_rank_loss(logits, target):
    """Within-batch pairwise logistic loss for positive-vs-negative ranking."""
    pos = logits[target >= 0.5]
    neg = logits[target < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_zeros(())
    # Use all pairs only for moderate batches; random subsampling avoids O(B^2) memory.
    max_pairs = 8192
    if pos.numel() * neg.numel() > max_pairs:
        pos = pos[torch.randint(pos.numel(), (max_pairs,), device=logits.device)]
        neg = neg[torch.randint(neg.numel(), (max_pairs,), device=logits.device)]
    return F.softplus(-(pos[:, None] - neg[None, :])).mean()


def safe_auc(y_true, y_pred):
    y_true_bin = np.asarray(y_true) >= 0.5
    if len(np.unique(y_true_bin)) < 2:
        return 0.5
    return roc_auc_score(y_true_bin, y_pred)


class PosLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)


class NCDCore(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n, dropout=0.5):
        super().__init__()
        self.knowledge_dim = int(knowledge_n)
        self.exer_n = int(exer_n)
        self.emb_num = int(student_n)
        self.student_emb = nn.Embedding(self.emb_num, self.knowledge_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)
        self.prednet_full1 = PosLinear(self.knowledge_dim, 512)
        self.drop_1 = nn.Dropout(p=dropout)
        self.prednet_full2 = PosLinear(512, 256)
        self.drop_2 = nn.Dropout(p=dropout)
        self.prednet_full3 = PosLinear(256, 1)
        self.reset_parameters()

    def reset_parameters(self):
        for name, param in self.named_parameters():
            if param.dim() > 1 and "weight" in name:
                nn.init.xavier_normal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def ncd_logit(self, stu_id, input_exercise, input_knowledge_point):
        stat_emb = torch.sigmoid(self.student_emb(stu_id))
        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        e_difficulty = torch.sigmoid(self.e_difficulty(input_exercise))
        input_x = input_knowledge_point * (stat_emb - k_difficulty) * e_difficulty
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        return self.prednet_full3(input_x).view(-1)

    def forward(self, stu_id, input_exercise, input_knowledge_point):
        return torch.sigmoid(self.ncd_logit(stu_id, input_exercise, input_knowledge_point))


class NCDNetSem(nn.Module):
    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        usr_emb,
        itm_emb,
        semantic_hidden_dim=256,
        semantic_scale=0.02,
        semantic_dropout=0.2,
        use_semantic_gate=True,
        prior_feature_dim=0,
        prior_scale=1.0,
        semantic_aux_logit_scale=3.0,
        item_struct_features=None,
        item_struct_scale=0.05,
        user_struct_features=None,
        user_struct_scale=0.05,
        history_length=20,
        sequence_scale=0.05,
    ):
        super().__init__()
        self.core = NCDCore(knowledge_n, exer_n, student_n)
        self.knowledge_dim = self.core.knowledge_dim
        self.semantic_scale = float(semantic_scale)
        self.use_semantic_gate = bool(use_semantic_gate)
        self.prior_feature_dim = int(prior_feature_dim)
        self.prior_scale = float(prior_scale)
        self.semantic_aux_logit_scale = float(semantic_aux_logit_scale)
        self.item_struct_scale = float(item_struct_scale)
        self.user_struct_scale = float(user_struct_scale)
        self.sequence_scale = float(sequence_scale)
        self.item_n_with_padding = int(exer_n)

        self.register_buffer("usrprf_embeds", torch.tensor(usr_emb, dtype=torch.float32))
        self.register_buffer("itmprf_embeds", torch.tensor(itm_emb, dtype=torch.float32))
        if item_struct_features is not None:
            self.register_buffer("item_struct_features", torch.tensor(item_struct_features, dtype=torch.float32))
            item_struct_dim = self.item_struct_features.shape[1]
        else:
            self.item_struct_features = None
            item_struct_dim = 0
        if user_struct_features is not None:
            self.register_buffer("user_struct_features", torch.tensor(user_struct_features, dtype=torch.float32))
            user_struct_dim = self.user_struct_features.shape[1]
        else:
            self.user_struct_features = None
            user_struct_dim = 0
        user_sem_dim = self.usrprf_embeds.shape[1]
        item_sem_dim = self.itmprf_embeds.shape[1]
        h = int(semantic_hidden_dim)

        self.history_item_emb = nn.Embedding(int(exer_n) + 1, 32)
        self.history_score_proj = nn.Linear(1, 32)
        self.history_gru = nn.GRU(64, 64, batch_first=True)
        self.sequence_head = nn.Sequential(
            nn.Linear(64 + self.knowledge_dim, max(64, h // 2)),
            nn.ReLU(),
            nn.Dropout(semantic_dropout),
            nn.Linear(max(64, h // 2), 1),
        )

        self.user_sem_proj = nn.Sequential(
            nn.Linear(user_sem_dim, h),
            nn.ReLU(),
            nn.Dropout(semantic_dropout),
            nn.Linear(h, self.knowledge_dim),
        )
        self.item_sem_proj = nn.Sequential(
            nn.Linear(item_sem_dim, h),
            nn.ReLU(),
            nn.Dropout(semantic_dropout),
            nn.Linear(h, self.knowledge_dim),
        )

        sem_in_dim = self.knowledge_dim * 3
        self.sem_pred = nn.Sequential(
            nn.Linear(sem_in_dim, max(32, h // 2)),
            nn.ReLU(),
            nn.Dropout(semantic_dropout),
            nn.Linear(max(32, h // 2), 1),
        )
        self.sem_gate = nn.Sequential(
            nn.Linear(sem_in_dim, max(32, h // 2)),
            nn.ReLU(),
            nn.Linear(max(32, h // 2), 1),
            nn.Sigmoid(),
        )

        if self.prior_feature_dim > 0:
            self.prior_head = nn.Sequential(
                nn.Linear(self.prior_feature_dim, max(64, h // 2)),
                nn.ReLU(),
                nn.Dropout(semantic_dropout),
                nn.Linear(max(64, h // 2), 32),
                nn.ReLU(),
                nn.Dropout(semantic_dropout),
                nn.Linear(32, 1),
            )
        else:
            self.prior_head = None

        if item_struct_dim > 0:
            self.item_struct_proj = nn.Sequential(
                nn.Linear(item_struct_dim + self.knowledge_dim, max(64, h // 2)),
                nn.ReLU(),
                nn.Dropout(semantic_dropout),
                nn.Linear(max(64, h // 2), 32),
                nn.ReLU(),
                nn.Dropout(semantic_dropout),
                nn.Linear(32, 1),
            )
        else:
            self.item_struct_proj = None
        if user_struct_dim > 0:
            self.user_struct_proj = nn.Sequential(
                nn.Linear(user_struct_dim + self.knowledge_dim, max(64, h // 2)),
                nn.ReLU(),
                nn.Dropout(semantic_dropout),
                nn.Linear(max(64, h // 2), 32),
                nn.ReLU(),
                nn.Dropout(semantic_dropout),
                nn.Linear(32, 1),
            )
        else:
            self.user_struct_proj = None

        self.reset_semantic_parameters()

    def reset_semantic_parameters(self):
        for module in [self.user_sem_proj, self.item_sem_proj, self.sem_gate, self.sem_pred]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

        # Start from the NCD/prior backbone; semantic residual learns only if useful.
        last = self.sem_pred[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

        if self.prior_head is not None:
            for m in self.prior_head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
            last = self.prior_head[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

        for struct_module in [self.item_struct_proj, self.user_struct_proj]:
            if struct_module is None:
                continue
            for m in struct_module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
            last = struct_module[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        nn.init.xavier_uniform_(self.history_item_emb.weight)
        nn.init.xavier_uniform_(self.history_score_proj.weight)
        nn.init.zeros_(self.history_score_proj.bias)
        for m in self.sequence_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.sequence_head[-1].weight)
        nn.init.zeros_(self.sequence_head[-1].bias)

    def forward_all(self, stu_id, input_exercise, input_knowledge_point, prior_features=None, history_sequence=None):
        ncd_logit = self.core.ncd_logit(stu_id, input_exercise, input_knowledge_point)

        user_sem = self.user_sem_proj(self.usrprf_embeds[stu_id])
        item_sem = self.item_sem_proj(self.itmprf_embeds[input_exercise])
        sem_feat = torch.cat([user_sem, item_sem, input_knowledge_point], dim=1)
        sem_logit = self.sem_pred(sem_feat).view(-1)
        sem_gate = self.sem_gate(sem_feat).view(-1) if self.use_semantic_gate else 1.0

        match_logit = ncd_logit + self.semantic_scale * sem_gate * sem_logit
        prior_logit = torch.zeros_like(match_logit)
        item_struct_logit = torch.zeros_like(match_logit)
        user_struct_logit = torch.zeros_like(match_logit)
        sequence_logit = torch.zeros_like(match_logit)
        final_logit = match_logit

        if self.prior_head is not None and prior_features is not None:
            prior_logit = self.prior_head(prior_features).view(-1)
            final_logit = match_logit + self.prior_scale * prior_logit

        if self.item_struct_proj is not None and self.item_struct_features is not None:
            item_struct = self.item_struct_features[input_exercise]
            item_struct_input = torch.cat([item_struct, input_knowledge_point], dim=1)
            item_struct_logit = self.item_struct_proj(item_struct_input).view(-1)
            final_logit = final_logit + self.item_struct_scale * item_struct_logit

        if self.user_struct_proj is not None and self.user_struct_features is not None:
            user_struct = self.user_struct_features[stu_id]
            user_struct_input = torch.cat([user_struct, input_knowledge_point], dim=1)
            user_struct_logit = self.user_struct_proj(user_struct_input).view(-1)
            final_logit = final_logit + self.user_struct_scale * user_struct_logit

        if history_sequence is not None:
            history_items = history_sequence[:, :, 0].long().clamp_min(0).clamp_max(self.item_n_with_padding)
            history_scores = history_sequence[:, :, 1:2]
            history_input = torch.cat(
                [self.history_item_emb(history_items), self.history_score_proj(history_scores)], dim=2
            )
            history_output, _ = self.history_gru(history_input)
            valid = (history_items != self.item_n_with_padding).long()
            lengths = valid.sum(dim=1).clamp_min(1) - 1
            batch_index = torch.arange(history_items.shape[0], device=history_items.device)
            sequence_state = history_output[batch_index, lengths]
            sequence_feat = torch.cat([sequence_state, input_knowledge_point], dim=1)
            sequence_logit = self.sequence_head(sequence_feat).view(-1)
            final_logit = final_logit + self.sequence_scale * sequence_logit

        sem_aux_logit = (
            F.cosine_similarity(F.normalize(user_sem, dim=1), F.normalize(item_sem, dim=1), dim=1)
            * self.semantic_aux_logit_scale
        )

        return {
            "match_logit": match_logit,
            "prior_logit": prior_logit,
            "item_struct_logit": item_struct_logit,
            "user_struct_logit": user_struct_logit,
            "sequence_logit": sequence_logit,
            "sem_aux_logit": sem_aux_logit,
            "final_logit": final_logit,
            "match_pred": torch.sigmoid(match_logit),
            "prior_pred": torch.sigmoid(prior_logit),
            "item_struct_pred": torch.sigmoid(item_struct_logit),
            "user_struct_pred": torch.sigmoid(user_struct_logit),
            "sequence_pred": torch.sigmoid(sequence_logit),
            "sem_aux_pred": torch.sigmoid(sem_aux_logit),
            "final_pred": torch.sigmoid(final_logit),
        }

    def forward(self, stu_id, input_exercise, input_knowledge_point, pred_mode="final", prior_features=None, history_sequence=None):
        out = self.forward_all(
            stu_id,
            input_exercise,
            input_knowledge_point,
            prior_features=prior_features,
            history_sequence=history_sequence,
        )
        if pred_mode == "match":
            return out["match_pred"]
        if pred_mode == "prior":
            return out["prior_pred"]
        return out["final_pred"]

    def get_embeddings(self):
        return self.core.student_emb


class BaseNCDTrainer(CDM):
    def __init__(self, log_name, best_model):
        super().__init__()
        self.log_name = log_name
        self.best_model = best_model
        self.best_eval_mode = "final"

    def _write_log(self, msg):
        print(msg)
        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def train(
        self,
        train_data,
        test_data=None,
        epoch=10,
        device="cpu",
        lr=0.002,
        eval_threshold=0.5,
        weight_decay=0.0,
        grad_clip=0.0,
        pred_mode="final",
        aux_sem_weight=0.0,
        aux_prior_weight=0.2,
        aux_item_struct_weight=0.0,
        aux_user_struct_weight=0.0,
        rank_weight=0.0,
    ):
        last_time = time.time()
        best_auc = -1.0
        self.best_eval_mode = pred_mode
        self.ncdm_net = self.ncdm_net.to(device)
        optimizer = optim.Adam(self.ncdm_net.parameters(), lr=lr, weight_decay=weight_decay)

        for epoch_i in range(epoch):
            self.ncdm_net.train()
            epoch_losses = []
            epoch_sem_aux_losses = []
            epoch_prior_aux_losses = []
            epoch_item_struct_aux_losses = []
            epoch_user_struct_aux_losses = []
            epoch_weight_means = []

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i):
                if len(batch_data) not in {4, 5, 6, 7}:
                    raise ValueError(f"Unsupported batch format with {len(batch_data)} tensors")
                user_id, item_id, knowledge_emb, y = batch_data[:4]
                prior_features = None
                sample_weight = None
                history_sequence = None
                for extra in batch_data[4:]:
                    if extra.dim() == 2:
                        prior_features = extra
                    elif extra.dim() == 3:
                        history_sequence = extra
                    else:
                        sample_weight = extra

                user_id = user_id.to(device, non_blocking=True)
                item_id = item_id.to(device, non_blocking=True)
                knowledge_emb = knowledge_emb.to(device, non_blocking=True)
                y = y.float().to(device, non_blocking=True)
                if prior_features is not None:
                    prior_features = prior_features.to(device, non_blocking=True)
                if sample_weight is not None:
                    sample_weight = sample_weight.to(device, non_blocking=True)
                if history_sequence is not None:
                    history_sequence = history_sequence.to(device, non_blocking=True)

                out = self.ncdm_net.forward_all(
                    user_id,
                    item_id,
                    knowledge_emb,
                    prior_features=prior_features,
                    history_sequence=history_sequence,
                )
                loss = weighted_bce_loss(out["final_pred"], y, instance_weight=sample_weight)

                if rank_weight and rank_weight > 0:
                    rank_loss = pairwise_rank_loss(out["final_logit"], y)
                    loss = loss + float(rank_weight) * rank_loss

                if aux_sem_weight and aux_sem_weight > 0:
                    sem_aux = weighted_bce_loss(out["sem_aux_pred"], y, instance_weight=sample_weight)
                    loss = loss + float(aux_sem_weight) * sem_aux
                    epoch_sem_aux_losses.append(float(sem_aux.detach().cpu()))

                if aux_prior_weight and aux_prior_weight > 0 and prior_features is not None:
                    prior_aux = weighted_bce_loss(out["prior_pred"], y, instance_weight=sample_weight)
                    loss = loss + float(aux_prior_weight) * prior_aux
                    epoch_prior_aux_losses.append(float(prior_aux.detach().cpu()))

                if aux_item_struct_weight and aux_item_struct_weight > 0 and "item_struct_pred" in out:
                    item_struct_aux = weighted_bce_loss(out["item_struct_pred"], y, instance_weight=sample_weight)
                    loss = loss + float(aux_item_struct_weight) * item_struct_aux
                    epoch_item_struct_aux_losses.append(float(item_struct_aux.detach().cpu()))

                if aux_user_struct_weight and aux_user_struct_weight > 0 and "user_struct_pred" in out:
                    user_struct_aux = weighted_bce_loss(out["user_struct_pred"], y, instance_weight=sample_weight)
                    loss = loss + float(aux_user_struct_weight) * user_struct_aux
                    epoch_user_struct_aux_losses.append(float(user_struct_aux.detach().cpu()))

                optimizer.zero_grad()
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.ncdm_net.parameters(), grad_clip)
                optimizer.step()

                epoch_losses.append(float(loss.detach().cpu()))
                if sample_weight is not None:
                    epoch_weight_means.append(float(sample_weight.detach().mean().cpu()))

            now = time.time()
            extra_msg = ""
            if epoch_weight_means:
                extra_msg += f"sample_weight_mean: {np.mean(epoch_weight_means):.6f}, "
            if epoch_sem_aux_losses:
                extra_msg += f"sem_aux: {np.mean(epoch_sem_aux_losses):.6f}, "
            if epoch_prior_aux_losses:
                extra_msg += f"prior_aux: {np.mean(epoch_prior_aux_losses):.6f}, "
            if epoch_item_struct_aux_losses:
                extra_msg += f"item_struct_aux: {np.mean(epoch_item_struct_aux_losses):.6f}, "
            if epoch_user_struct_aux_losses:
                extra_msg += f"user_struct_aux: {np.mean(epoch_user_struct_aux_losses):.6f}, "
            self._write_log(
                f"[Epoch {epoch_i}] loss: {np.mean(epoch_losses):.6f}, "
                f"{extra_msg}time cost: {(now - last_time):.6f}"
            )
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(
                    test_data, device=device, threshold=eval_threshold, pred_mode=pred_mode, write_log=False
                )
                self._write_log(
                    "[Epoch %d] mode=%s auc: %.6f, accuracy: %.6f, rmse: %.6f"
                    % (epoch_i, pred_mode, auc, accuracy, rmse)
                )
                if auc > best_auc:
                    best_auc = auc
                    self.best_eval_mode = pred_mode
                    self._write_log(f"Update best auc! best_eval_mode={self.best_eval_mode}")
                    self.save(self.best_model)

    def eval(self, test_data, device="cpu", threshold=0.5, save=False, pred_mode="final", write_log=True):
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.eval()
        y_true, y_pred = [], []
        uid, iid = [], []

        with torch.no_grad():
            for batch_data in tqdm(test_data, f"Evaluating[{pred_mode}]"):
                user_id, item_id, knowledge_emb, y = batch_data[:4]
                prior_features = None
                history_sequence = None
                for extra in batch_data[4:]:
                    if extra.dim() == 2:
                        prior_features = extra
                    elif extra.dim() == 3:
                        history_sequence = extra
                uid.extend(user_id.tolist())
                iid.extend(item_id.tolist())

                user_id = user_id.to(device, non_blocking=True)
                item_id = item_id.to(device, non_blocking=True)
                knowledge_emb = knowledge_emb.to(device, non_blocking=True)
                if prior_features is not None:
                    prior_features = prior_features.to(device, non_blocking=True)
                if history_sequence is not None:
                    history_sequence = history_sequence.to(device, non_blocking=True)

                pred = self.ncdm_net(
                    user_id,
                    item_id,
                    knowledge_emb,
                    pred_mode=pred_mode,
                    prior_features=prior_features,
                    history_sequence=history_sequence,
                )
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        threshold = float(threshold)
        y_true_arr = np.asarray(y_true) >= 0.5
        y_pred_arr = np.asarray(y_pred, dtype=np.float64)
        y_hat = y_pred_arr >= threshold

        auc = safe_auc(y_true, y_pred)
        acc = float((y_hat == y_true_arr).mean()) if len(y_true_arr) else 0.0
        rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))) if len(y_true_arr) else 0.0

        if write_log:
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write("Test mode=%s auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (pred_mode, auc, acc, rmse))

        if save:
            self._save_predictions(uid, iid, y_true, y_pred)
        return auc, acc, rmse

    def _save_predictions(self, uid, iid, y_true, y_pred):
        out_path = os.path.splitext(self.best_model)[0] + "_pred.csv"
        import pandas as pd

        pd.DataFrame({"user_id": uid, "item_id": iid, "label": y_true, "pred": y_pred}).to_csv(out_path, index=False)
        self._write_log(f"Saved predictions to: {out_path}")

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.ncdm_net.state_dict(), filepath)

    def load(self, filepath, map_location=None):
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location=map_location or "cpu"))

    def get_embeddings(self):
        return self.ncdm_net.get_embeddings()


class NCDSem(BaseNCDTrainer):
    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        log_name,
        best_model,
        usr_emb,
        itm_emb,
        semantic_hidden_dim=256,
        semantic_scale=0.02,
        semantic_dropout=0.2,
        use_semantic_gate=True,
        prior_feature_dim=0,
        prior_scale=1.0,
        semantic_aux_logit_scale=3.0,
        item_struct_features=None,
        item_struct_scale=0.05,
        user_struct_features=None,
        user_struct_scale=0.05,
        history_length=20,
        sequence_scale=0.05,
    ):
        super().__init__(log_name, best_model)
        self.ncdm_net = NCDNetSem(
            knowledge_n,
            exer_n,
            student_n,
            usr_emb,
            itm_emb,
            semantic_hidden_dim=semantic_hidden_dim,
            semantic_scale=semantic_scale,
            semantic_dropout=semantic_dropout,
            use_semantic_gate=use_semantic_gate,
            prior_feature_dim=prior_feature_dim,
            prior_scale=prior_scale,
            semantic_aux_logit_scale=semantic_aux_logit_scale,
            item_struct_features=item_struct_features,
            item_struct_scale=item_struct_scale,
            user_struct_features=user_struct_features,
            user_struct_scale=user_struct_scale,
            history_length=history_length,
            sequence_scale=sequence_scale,
        )


# Backward-compatible import name for older scripts.
NCD_sem = NCDSem
