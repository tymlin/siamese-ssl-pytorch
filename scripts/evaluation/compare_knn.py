"""Compare weighted kNN class rankings with Lightly (requires the lightly package)"""

import torch
import torch.nn.functional as F
from lightly.utils.benchmarking.knn import knn_predict as lightly_knn_predict

from siamese_ssl.evaluation import knn_predict
from siamese_ssl.loggers import logger
from siamese_ssl.utils.torch_utils import seed_everything

SEED: int = 42
BATCH_SIZE: int = 32
FEATURE_DIM: int = 128
BANK_SIZE: int = 1024
NUM_CLASSES: int = 10
K: int = 200
TEMPERATURE: float = 0.1
DTYPE: torch.dtype = torch.float32

if __name__ == "__main__":
    seed_everything(SEED)
    features = F.normalize(torch.randn(BATCH_SIZE, FEATURE_DIM, dtype=DTYPE), dim=1)
    bank_features = F.normalize(torch.randn(BANK_SIZE, FEATURE_DIM, dtype=DTYPE), dim=1)
    feature_bank = bank_features.T.contiguous()
    bank_labels = torch.randint(NUM_CLASSES, (BANK_SIZE,))

    predictions = knn_predict(
        features, feature_bank, bank_labels, num_classes=NUM_CLASSES, k=K, temperature=TEMPERATURE
    )
    reference_predictions = lightly_knn_predict(
        features, feature_bank, bank_labels, num_classes=NUM_CLASSES, knn_k=K, knn_t=TEMPERATURE
    )

    logger.info(
        f"Batch size: {BATCH_SIZE}, feature dim: {FEATURE_DIM}, bank size: {BANK_SIZE}, "
        f"classes: {NUM_CLASSES}, k: {K}, temperature: {TEMPERATURE}, dtype: {DTYPE}"
    )
    logger.info(f"Class rankings match: {torch.equal(predictions, reference_predictions)}")
    logger.info(f"Top-1 predictions match: {torch.equal(predictions[:, 0], reference_predictions[:, 0])}")
    torch.testing.assert_close(predictions, reference_predictions, rtol=0, atol=0)
