"""Pre-snap play predictor — production-ready inference interface.

Entry point:
    from src.predict import Predictor
    predictor = Predictor.build(val_df)
    result = predictor.predict(situation)
"""

from .predictor import GameSituation, PlayProbabilities, Predictor

__all__ = ["GameSituation", "PlayProbabilities", "Predictor"]
