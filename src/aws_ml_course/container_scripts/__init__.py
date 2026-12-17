"""Scripts that run INSIDE SageMaker framework containers (kept compatible with Python 3.8+ and scikit-learn 1.2).

Why: a model pickled with your local scikit-learn (for example 1.10) cannot be unpickled by the scikit-learn
1.2 serving container. The AWS steps therefore train inside the same container family they serve from
("train where you serve"), using sklearn_train.py, and deploy that artifact.
"""
from pathlib import Path

DIRECTORY = Path(__file__).parent
SKLEARN_FRAMEWORK_VERSION = "1.2-1"
