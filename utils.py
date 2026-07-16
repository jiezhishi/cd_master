from typing import Dict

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
