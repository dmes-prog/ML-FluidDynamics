"""mlfluiddynamics - assign measured velocity profiles to analytical PDE solutions."""

from .cases import CASES, FlowCase, get_case, list_cases
from .decision import Decision, Suggestion, decide, suggest_positions
from .evaluation import Evaluation, Quantity, evaluate
from .diagnostics import ResidualDiagnostics, diagnose
from .fitting import FitResult, fit_case, format_ranking, identify, prepare, rank_cases
from .io import load_csv, save_csv
from .nn import FlowNet
from .synthetic import simulate
from .unknown import CandidateAssessment, UnknownFlowReport, Verdict, detect_unknown
from .validation import DataQualityReport, validate_measurements

__version__ = "0.1.0"

__all__ = [
    "CandidateAssessment",
    "DataQualityReport",
    "UnknownFlowReport",
    "Verdict",
    "detect_unknown",
    "validate_measurements",
    "CASES",
    "Decision",
    "Suggestion",
    "decide",
    "suggest_positions",
    "Evaluation",
    "FlowCase",
    "FlowNet",
    "FitResult",
    "Quantity",
    "ResidualDiagnostics",
    "diagnose",
    "evaluate",
    "fit_case",
    "format_ranking",
    "get_case",
    "identify",
    "list_cases",
    "load_csv",
    "prepare",
    "rank_cases",
    "save_csv",
    "simulate",
]
