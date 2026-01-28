#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train PCA on an *instances CSV* and run anomaly detection.

This is the easiest path for custom logs if you can produce a CSV like:
    SessionId,EventSequence
    abc123,"['E1','E7','E7']"

You can generate such a file by:
- parsing raw logs into EventIds (e.g., Drain)
- grouping into sessions/windows (by request id, trace id, container id, etc.)
"""

import sys
import numpy as np

sys.path.append('../')
from loglizer.models import PCA
from loglizer import dataloader, preprocessing


INSTANCES_CSV = './data_instances.csv'  # produced by load_HDFS(..., save_csv=True) or your own pipeline
ID_COL = 'BlockId'  # change to your SessionId column name if different
SEQ_COL = 'EventSequence'


if __name__ == '__main__':
    (x_train, _), (x_test, _), instances_df = dataloader.load_instances_csv(
        INSTANCES_CSV,
        id_col=ID_COL,
        seq_col=SEQ_COL,
        split_type='sequential',
        train_ratio=0.5,
    )

    feature_extractor = preprocessing.FeatureExtractor()
    X_train = feature_extractor.fit_transform(np.array(x_train), term_weighting='tf-idf', normalization='zero-mean')
    X_test = feature_extractor.transform(np.array(x_test))

    print('Train phase:')
    model = PCA()
    model.fit(X_train)

    # Score test instances and show the most anomalous ones
    scores = model.decision_function(X_test)
    y_pred = (scores > model.threshold).astype(int)

    n_anom = int(y_pred.sum())
    print(f"Predicted anomalies in test: {n_anom}/{len(y_pred)}")

    top_k = min(10, len(scores))
    top_idx = np.argsort(-scores)[:top_k]

    # Map test indices back to instance identifiers (sequential split => second half)
    split_at = int(0.5 * instances_df.shape[0])
    test_ids = instances_df[ID_COL].iloc[split_at:].reset_index(drop=True)

    print("\nTop anomalous instances (by SPE score):")
    for rank, i in enumerate(top_idx, start=1):
        print(f"{rank:02d}. id={test_ids.iloc[i]}  score={scores[i]:.4f}  pred={int(y_pred[i])}")

