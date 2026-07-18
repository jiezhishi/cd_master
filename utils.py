from typing import Dict
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


class Logger:
    """简单日志器：把日志追加写入指定文件。"""

    def __init__(self):
        self.log_file = None

    def log(self, text: str):
        if self.log_file is not None:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(text)

    def set_filename(self, filename: str):
        self.log_file = filename


def transform(
    user,
    item,
    item2knowledge: Dict[int, list],
    score,
    batch_size: int,
    knowledge_n: int,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    sample_weight=None,
    extra_features=None,
    history_sequence=None,
):
    """
    把交互表转换成 PyTorch DataLoader。

    输入的每一行是：user_id, item_id, score。
    这里会根据 item2knowledge 把 item_id 转成知识点 one-hot 向量。

    如果 sample_weight 不为空，会额外返回每条样本权重，
    用于反事实增强数据或不均衡样本加权。
    """
    user = list(user)
    item = list(item)
    score = list(score)

    knowledge_emb = torch.zeros((len(item), knowledge_n), dtype=torch.float32)

    missing_items = []
    for idx, item_id in enumerate(item):
        item_id_int = int(item_id)
        if item_id_int not in item2knowledge:
            missing_items.append(item_id_int)
            continue

        knowledge_codes = item2knowledge[item_id_int]
        if len(knowledge_codes) == 0:
            continue

        knowledge_emb[idx][np.array(knowledge_codes, dtype=np.int64)] = 1.0

    if missing_items:
        uniq = sorted(set(missing_items))[:10]
        raise KeyError(
            f"{len(missing_items)} interaction rows contain item_id missing from item.csv, examples={uniq}"
        )

    tensors = [
        torch.tensor(user, dtype=torch.int64),
        torch.tensor(item, dtype=torch.int64),
        knowledge_emb,
        torch.tensor(score, dtype=torch.float32),
    ]

    if extra_features is not None:
        extra_features = np.asarray(extra_features, dtype=np.float32)
        if extra_features.ndim != 2 or extra_features.shape[0] != len(item):
            raise ValueError("extra_features must be a 2D matrix matching interaction row count")
        tensors.append(torch.tensor(extra_features, dtype=torch.float32))

    if history_sequence is not None:
        history_sequence = np.asarray(history_sequence, dtype=np.float32)
        if history_sequence.ndim != 3 or history_sequence.shape[0] != len(item) or history_sequence.shape[2] != 2:
            raise ValueError("history_sequence must have shape (rows, length, 2)")
        tensors.append(torch.tensor(history_sequence, dtype=torch.float32))

    if sample_weight is not None:
        sample_weight = list(sample_weight)
        if len(sample_weight) != len(item):
            raise ValueError("sample_weight must match interaction row count")
        tensors.append(torch.tensor(sample_weight, dtype=torch.float32))

    data_set = TensorDataset(*tensors)

    return DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def build_history_sequence(data, max_len: int, item_padding: int, initial_history=None):
    """Build fixed-length previous-item/score sequences without using the target row."""
    history = deepcopy(initial_history) if initial_history is not None else {}
    result = np.full((len(data), max_len, 2), 0.0, dtype=np.float32)
    result[:, :, 0] = float(item_padding)
    for row_idx, row in enumerate(data.itertuples(index=False)):
        user_id = int(row.user_id)
        previous = history.get(user_id, [])[-max_len:]
        start = max_len - len(previous)
        for offset, (item_id, score) in enumerate(previous):
            result[row_idx, start + offset, 0] = float(item_id)
            result[row_idx, start + offset, 1] = float(score)
        is_cf = float(getattr(row, "is_cf", 0.0) or 0.0)
        if is_cf < 0.5:
            history.setdefault(user_id, []).append((int(row.item_id), float(row.score)))
            if len(history[user_id]) > max_len:
                del history[user_id][:-max_len]
    return result, history
