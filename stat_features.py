import copy
from collections import defaultdict
from typing import Dict

import numpy as np
import pandas as pd


DAY_MS = 86400000.0


def _logit(x):
    x = np.clip(np.asarray(x, dtype=np.float32), 1e-5, 1.0 - 1e-5)
    return np.log(x / (1.0 - x)).astype(np.float32)


def _time_gap(ts: float, last_ts: float) -> float:
    if ts < 0 or last_ts < 0:
        return 20.0
    return float(np.log1p(max(0.0, ts - last_ts) / DAY_MS))


def build_train_stat_context(train_data: pd.DataFrame, item2knowledge: Dict[int, list], knowledge_n: int, smoothing: float = 5.0):
    """Build train-only statistical priors for user/item/concept features."""
    if "is_cf" in train_data.columns:
        real_train = train_data.loc[train_data["is_cf"].fillna(0).astype(float) < 0.5].copy()
    else:
        real_train = train_data.copy()

    y = (real_train["score"].astype(float) >= 0.5).astype(np.float32)
    prior = float(y.mean()) if len(y) else 0.5
    alpha = float(smoothing)

    user_df = pd.DataFrame({"user_id": real_train["user_id"].astype(int), "y": y})
    item_df = pd.DataFrame({"item_id": real_train["item_id"].astype(int), "y": y})
    if "timestamp" in real_train.columns:
        ts_arr = real_train["timestamp"].astype(float).to_numpy()
        user_df["timestamp"] = ts_arr
        item_df["timestamp"] = ts_arr
        user_stat = user_df.groupby("user_id").agg(
            sum=("y", "sum"),
            count=("y", "count"),
            first_ts=("timestamp", "min"),
            last_ts=("timestamp", "max"),
        )
        item_stat = item_df.groupby("item_id").agg(
            sum=("y", "sum"),
            count=("y", "count"),
            first_ts=("timestamp", "min"),
            last_ts=("timestamp", "max"),
        )
    else:
        ts_arr = np.full(len(real_train), -1.0, dtype=np.float32)
        user_stat = user_df.groupby("user_id")["y"].agg(["sum", "count"])
        item_stat = item_df.groupby("item_id")["y"].agg(["sum", "count"])

    user_rate = ((user_stat["sum"] + alpha * prior) / (user_stat["count"] + alpha)).to_dict()
    item_rate = ((item_stat["sum"] + alpha * prior) / (item_stat["count"] + alpha)).to_dict()
    user_count = user_stat["count"].astype(int).to_dict()
    item_count = item_stat["count"].astype(int).to_dict()

    kc_sum = np.zeros(int(knowledge_n), dtype=np.float32)
    kc_count = np.zeros(int(knowledge_n), dtype=np.float32)
    user_kc_sum = {}
    user_kc_count = {}
    user_kc_last_ts = {}
    user_recent_scores = defaultdict(list)
    for user_id, item_id, yy, ts in zip(
        real_train["user_id"].astype(int),
        real_train["item_id"].astype(int),
        y,
        ts_arr,
    ):
        for kc in item2knowledge.get(int(item_id), []):
            kc = int(kc)
            kc_sum[kc] += float(yy)
            kc_count[kc] += 1.0
            key = (int(user_id), kc)
            user_kc_sum[key] = user_kc_sum.get(key, 0.0) + float(yy)
            user_kc_count[key] = user_kc_count.get(key, 0) + 1
            if float(ts) >= 0:
                user_kc_last_ts[key] = max(user_kc_last_ts.get(key, -1.0), float(ts))
        history = user_recent_scores[int(user_id)]
        history.append(float(yy))
        if len(history) > 50:
            del history[:-50]
    kc_rate = (kc_sum + alpha * prior) / (kc_count + alpha)

    return {
        "prior": prior,
        "smoothing": alpha,
        "user_rate": {int(k): float(v) for k, v in user_rate.items()},
        "item_rate": {int(k): float(v) for k, v in item_rate.items()},
        "user_count": {int(k): int(v) for k, v in user_count.items()},
        "item_count": {int(k): int(v) for k, v in item_count.items()},
        "user_sum": {int(k): float(v) for k, v in user_stat["sum"].astype(float).to_dict().items()},
        "item_sum": {int(k): float(v) for k, v in item_stat["sum"].astype(float).to_dict().items()},
        "user_first_ts": {int(k): float(v) for k, v in user_stat.get("first_ts", pd.Series(dtype=float)).to_dict().items()},
        "user_last_ts": {int(k): float(v) for k, v in user_stat.get("last_ts", pd.Series(dtype=float)).to_dict().items()},
        "item_first_ts": {int(k): float(v) for k, v in item_stat.get("first_ts", pd.Series(dtype=float)).to_dict().items()},
        "item_last_ts": {int(k): float(v) for k, v in item_stat.get("last_ts", pd.Series(dtype=float)).to_dict().items()},
        "kc_rate": kc_rate.astype(np.float32),
        "kc_count": kc_count.astype(np.float32),
        "kc_sum": kc_sum.astype(np.float32),
        "user_kc_sum": user_kc_sum,
        "user_kc_count": user_kc_count,
        "user_kc_last_ts": user_kc_last_ts,
        "user_recent_scores": dict(user_recent_scores),
    }


def build_empty_stat_context(prior: float, knowledge_n: int, smoothing: float = 5.0):
    alpha = float(smoothing)
    return {
        "prior": float(prior),
        "smoothing": alpha,
        "user_rate": {},
        "item_rate": {},
        "user_count": {},
        "item_count": {},
        "user_sum": {},
        "item_sum": {},
        "user_first_ts": {},
        "user_last_ts": {},
        "item_first_ts": {},
        "item_last_ts": {},
        "kc_rate": np.full(int(knowledge_n), float(prior), dtype=np.float32),
        "kc_count": np.zeros(int(knowledge_n), dtype=np.float32),
        "kc_sum": np.zeros(int(knowledge_n), dtype=np.float32),
        "user_kc_sum": {},
        "user_kc_count": {},
        "user_kc_last_ts": {},
        "user_recent_scores": {},
    }


def update_stat_context(ctx, user_id: int, item_id: int, score: float, item2knowledge: Dict[int, list], timestamp=-1.0):
    y = 1.0 if float(score) >= 0.5 else 0.0
    user_id = int(user_id)
    item_id = int(item_id)
    alpha = float(ctx["smoothing"])
    prior = float(ctx["prior"])

    ctx["user_count"][user_id] = int(ctx["user_count"].get(user_id, 0)) + 1
    ctx["item_count"][item_id] = int(ctx["item_count"].get(item_id, 0)) + 1
    ctx["user_sum"][user_id] = float(ctx["user_sum"].get(user_id, 0.0)) + y
    ctx["item_sum"][item_id] = float(ctx["item_sum"].get(item_id, 0.0)) + y
    ctx["user_rate"][user_id] = float((ctx["user_sum"][user_id] + alpha * prior) / (ctx["user_count"][user_id] + alpha))
    ctx["item_rate"][item_id] = float((ctx["item_sum"][item_id] + alpha * prior) / (ctx["item_count"][item_id] + alpha))

    ts = -1.0 if timestamp is None or pd.isna(timestamp) else float(timestamp)
    if ts >= 0:
        ctx["user_first_ts"][user_id] = min(float(ctx["user_first_ts"].get(user_id, ts)), ts)
        ctx["user_last_ts"][user_id] = max(float(ctx["user_last_ts"].get(user_id, ts)), ts)
        ctx["item_first_ts"][item_id] = min(float(ctx["item_first_ts"].get(item_id, ts)), ts)
        ctx["item_last_ts"][item_id] = max(float(ctx["item_last_ts"].get(item_id, ts)), ts)

    for kc in item2knowledge.get(item_id, []):
        kc = int(kc)
        ctx["kc_sum"][kc] += y
        ctx["kc_count"][kc] += 1.0
        ctx["kc_rate"][kc] = float((ctx["kc_sum"][kc] + alpha * prior) / (ctx["kc_count"][kc] + alpha))
        key = (user_id, kc)
        ctx["user_kc_sum"][key] = float(ctx["user_kc_sum"].get(key, 0.0)) + y
        ctx["user_kc_count"][key] = int(ctx["user_kc_count"].get(key, 0)) + 1
        if ts >= 0:
            ctx["user_kc_last_ts"][key] = max(float(ctx["user_kc_last_ts"].get(key, -1.0)), ts)
    history = ctx["user_recent_scores"].setdefault(user_id, [])
    history.append(y)
    if len(history) > 50:
        del history[:-50]


def make_online_stat_features(
    data: pd.DataFrame,
    item2knowledge: Dict[int, list],
    ctx,
    score_col: str = "score",
    timestamp_col: str = "timestamp",
    update: bool = True,
    update_mask=None,
) -> np.ndarray:
    """Build prequential features: feature first, then update history with the current row."""
    work_ctx = copy.deepcopy(ctx)
    if timestamp_col in data.columns:
        ordered = data.reset_index().sort_values([timestamp_col, "index"], kind="mergesort")
    else:
        ordered = data.reset_index()

    n_features = make_stat_features(
        data["user_id"].head(1),
        data["item_id"].head(1),
        item2knowledge,
        work_ctx,
        timestamps=data[timestamp_col].head(1) if timestamp_col in data.columns else None,
    ).shape[1]
    features = np.zeros((len(data), n_features), dtype=np.float32)
    for row in ordered.itertuples(index=False):
        idx = int(row.index)
        ts = getattr(row, timestamp_col) if timestamp_col in data.columns else -1.0
        features[idx] = make_stat_features(
            [int(row.user_id)],
            [int(row.item_id)],
            item2knowledge,
            work_ctx,
            timestamps=[ts],
        )[0]
        should_update = update and (
            update_mask is None or bool(update_mask[idx])
        )
        if should_update:
            update_stat_context(
                work_ctx,
                user_id=int(row.user_id),
                item_id=int(row.item_id),
                score=float(getattr(row, score_col)),
                item2knowledge=item2knowledge,
                timestamp=ts,
            )
    return features


def make_stat_features(
    users,
    items,
    item2knowledge: Dict[int, list],
    ctx,
    scores=None,
    timestamps=None,
    leave_one_out: bool = False,
    loo_mask=None,
) -> np.ndarray:
    """Return compact train-only prior features for each (user, item)."""
    users = [int(u) for u in users]
    items = [int(i) for i in items]
    if scores is None:
        scores = [None] * len(users)
    else:
        scores = list(scores)
    if timestamps is None:
        timestamps = [-1.0] * len(users)
    else:
        timestamps = list(timestamps)
    if leave_one_out and len(scores) != len(users):
        raise ValueError("scores must match rows when leave_one_out=True")
    if len(timestamps) != len(users):
        raise ValueError("timestamps must match rows")
    if loo_mask is None:
        loo_mask = [True] * len(users)
    else:
        loo_mask = list(loo_mask)
    if leave_one_out and len(loo_mask) != len(users):
        raise ValueError("loo_mask must match rows when leave_one_out=True")
    prior = float(ctx["prior"])
    alpha = float(ctx["smoothing"])
    user_rate = ctx["user_rate"]
    item_rate = ctx["item_rate"]
    user_count = ctx["user_count"]
    item_count = ctx["item_count"]
    kc_rate = ctx["kc_rate"]
    kc_count = ctx["kc_count"]
    user_kc_sum = ctx["user_kc_sum"]
    user_kc_count = ctx["user_kc_count"]
    user_sum = ctx["user_sum"]
    item_sum = ctx["item_sum"]
    kc_sum = ctx["kc_sum"]
    user_first_ts = ctx.get("user_first_ts", {})
    user_last_ts = ctx.get("user_last_ts", {})
    item_first_ts = ctx.get("item_first_ts", {})
    item_last_ts = ctx.get("item_last_ts", {})
    user_kc_last_ts = ctx.get("user_kc_last_ts", {})
    user_recent_scores = ctx.get("user_recent_scores", {})

    rows = []
    for user_id, item_id, score, ts, can_loo in zip(users, items, scores, timestamps, loo_mask):
        ts = -1.0 if ts is None or pd.isna(ts) else float(ts)
        y = None if score is None else (1.0 if float(score) >= 0.5 else 0.0)
        uc_raw = int(user_count.get(user_id, 0))
        ic_raw = int(item_count.get(item_id, 0))
        us_raw = float(user_sum.get(user_id, 0.0))
        is_raw = float(item_sum.get(item_id, 0.0))
        do_loo = bool(leave_one_out and can_loo and y is not None)
        if do_loo:
            uc_eff = max(0, uc_raw - 1)
            ic_eff = max(0, ic_raw - 1)
            us_eff = max(0.0, us_raw - y)
            is_eff = max(0.0, is_raw - y)
        else:
            uc_eff = uc_raw
            ic_eff = ic_raw
            us_eff = us_raw
            is_eff = is_raw

        ur = float((us_eff + alpha * prior) / (uc_eff + alpha))
        ir = float((is_eff + alpha * prior) / (ic_eff + alpha))
        uc = float(uc_eff)
        ic = float(ic_eff)
        kcs = item2knowledge.get(item_id, [])

        if kcs:
            kr_vals = []
            kc_cnt_vals = []
            uk_vals = []
            uk_last_vals = []
            uk_cov = 0
            for k in kcs:
                kk = int(k)
                kc_cnt_raw = float(kc_count[kk])
                kc_sum_raw = float(kc_sum[kk])
                key = (user_id, kk)
                cnt_raw = int(user_kc_count.get(key, 0))
                sum_raw = float(user_kc_sum.get(key, 0.0))
                if do_loo:
                    kc_cnt_eff = max(0.0, kc_cnt_raw - 1.0)
                    kc_sum_eff = max(0.0, kc_sum_raw - y)
                    cnt = max(0, cnt_raw - 1)
                    sum_eff = max(0.0, sum_raw - y)
                else:
                    kc_cnt_eff = kc_cnt_raw
                    kc_sum_eff = kc_sum_raw
                    cnt = cnt_raw
                    sum_eff = sum_raw
                kr_vals.append((kc_sum_eff + alpha * prior) / (kc_cnt_eff + alpha))
                kc_cnt_vals.append(kc_cnt_eff)
                uk_cov += cnt
                uk_vals.append((sum_eff + 3.0 * ur) / (cnt + 3.0))
                uk_last_vals.append(float(user_kc_last_ts.get(key, -1.0)))
            kr = np.asarray(kr_vals, dtype=np.float32)
            kc_cnt = np.asarray(kc_cnt_vals, dtype=np.float32)
            uk = np.asarray(uk_vals, dtype=np.float32)
            kc_avg = float(kr.mean())
            kc_min = float(kr.min())
            kc_count_avg = float(np.log1p(kc_cnt).mean())
            uk_avg = float(uk.mean())
            uk_min = float(uk.min())
            kc_num = float(len(kcs))
            user_kc_gap = _time_gap(ts, max(uk_last_vals) if uk_last_vals else -1.0)
        else:
            kc_avg = prior
            kc_min = prior
            kc_count_avg = 0.0
            uk_avg = ur
            uk_min = ur
            uk_cov = 0
            kc_num = 0.0
            user_kc_gap = 20.0

        last_u = float(user_last_ts.get(user_id, -1.0))
        first_u = float(user_first_ts.get(user_id, last_u))
        last_i = float(item_last_ts.get(item_id, -1.0))
        first_i = float(item_first_ts.get(item_id, last_i))
        user_gap = _time_gap(ts, last_u)
        item_gap = _time_gap(ts, last_i)
        user_duration = float(np.log1p(max(0.0, last_u - first_u) / DAY_MS)) if last_u >= 0 else 0.0
        item_duration = float(np.log1p(max(0.0, last_i - first_i) / DAY_MS)) if last_i >= 0 else 0.0
        kc_density = float(np.log1p(kc_num) / max(1.0, np.log1p(float(uc) + 1.0)))

        recent = list(user_recent_scores.get(user_id, []))
        recent_5 = float(np.mean(recent[-5:])) if recent else prior
        recent_20 = float(np.mean(recent[-20:])) if recent else prior
        recent_50 = float(np.mean(recent[-50:])) if recent else prior
        last_score = float(recent[-1]) if recent else prior
        streak = 0.0
        if recent:
            last = recent[-1]
            for value in reversed(recent):
                if value != last:
                    break
                streak += 1.0
            if last < 0.5:
                streak = -streak

        rows.append(
            [
                _logit([ur])[0],
                _logit([ir])[0],
                _logit([kc_avg])[0],
                _logit([kc_min])[0],
                _logit([uk_avg])[0],
                _logit([uk_min])[0],
                np.log1p(uc),
                np.log1p(ic),
                np.log1p(float(uk_cov)),
                kc_count_avg,
                kc_num,
                _logit([ur])[0] - _logit([ir])[0],
                _logit([uk_avg])[0] - _logit([ir])[0],
                user_gap,
                item_gap,
                user_kc_gap,
                user_duration,
                item_duration,
                kc_density,
                recent_5,
                recent_20,
                recent_50,
                last_score,
                streak,
            ]
        )
    return np.asarray(rows, dtype=np.float32)
