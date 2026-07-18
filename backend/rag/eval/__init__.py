"""Retrieval eval harness — measures 'meaningful' so every D1–D4 choice is decided by numbers."""

from app.services.rag.eval.harness import Metrics, evaluate
from app.services.rag.eval.goldset import GoldPair, load_goldset, save_goldset

__all__ = ["Metrics", "evaluate", "GoldPair", "load_goldset", "save_goldset"]
