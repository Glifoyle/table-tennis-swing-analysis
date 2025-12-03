def select_stable_target(results, frame, pose_estimator, candidate_counter, TARGET_ID, stable_threshold):
    ids = results.boxes.id.int().tolist()
    boxes = results.boxes.xyxy.cpu().numpy()

    for box, id in zip(boxes, ids):
        x1, y1, x2, y2 = box.astype(int)
        roi = frame[y1:y2, x1:x2]
        result = pose_estimator.estimate(roi)
        if result.pose_landmarks:
            candidate_counter[id] = candidate_counter.get(id, 0) + 1
            if candidate_counter[id] >= stable_threshold and TARGET_ID is None:
                TARGET_ID = id
    return TARGET_ID
