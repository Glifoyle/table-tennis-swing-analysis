# target_selector.py

def select_stable_target_fast(results, frame, pose_estimator, candidate_counter, TARGET_ID, stable_threshold):
    # 只用 ByteTrack 的 ID 连续性来“稳定选人”，不在这里跑 pose
    if results.boxes is None or results.boxes.id is None:
        return TARGET_ID

    ids = results.boxes.id.int().tolist()

    # 出现的 id 计数 +1
    for id_ in ids:
        candidate_counter[id_] = candidate_counter.get(id_, 0) + 1

    # 没出现的 id 清零（防止旧 id 累积误判）
    for k in list(candidate_counter.keys()):
        if k not in ids:
            candidate_counter[k] = 0

    # 尚未锁定目标：选计数最高的那个
    if TARGET_ID is None and ids:
        best_id = max(ids, key=lambda i: candidate_counter.get(i, 0))
        if candidate_counter.get(best_id, 0) >= stable_threshold:
            TARGET_ID = best_id

    return TARGET_ID
