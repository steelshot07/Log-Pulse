"""
pipeline.py - LogPulse LangGraph pipeline: parser -> anomaly -> correlation -> prediction.

    from logpulse.pipeline import build_pipeline
    result = build_pipeline().invoke({"log_path": "data/BGL_2k.log", "output_dir": "out"})
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from logpulse.anomaly.node import anomaly_node
from logpulse.correlation.node import correlation_node
from logpulse.parser.parser_agent import parser_node
from logpulse.prediction.node import prediction_node
from logpulse.state import LogPulseState


def build_pipeline(parser_fn=parser_node, anomaly_fn=anomaly_node, correlation_fn=correlation_node,
                   prediction_fn=prediction_node) -> Any:
    graph = StateGraph(LogPulseState)
    graph.add_node("parser", parser_fn)
    graph.add_node("anomaly", anomaly_fn)
    graph.add_node("correlation", correlation_fn)
    graph.add_node("prediction", prediction_fn)
    graph.add_edge(START, "parser")
    graph.add_edge("parser", "anomaly")
    graph.add_edge("anomaly", "correlation")
    graph.add_edge("correlation", "prediction")
    graph.add_edge("prediction", END)
    return graph.compile()
