"""Inference modules for state and parameter learning."""

from learningpomdp.inference.bethe_fe_learning import BetheFEBeliefs, BetheFELearner
from learningpomdp.inference.gated_learning import GatedBeliefs, GatedDirichletLearner
from learningpomdp.inference.parameter_learning import (
    DirichletLearner,
    DirichletParameters,
    FixedLearner,
    FixedParameterBeliefs,
    ParameterLearner,
    create_T_prior_self_transition,
    create_uniform_prior,
    get_expected_T,
    get_expected_B,
)
from learningpomdp.inference.state_inference import bayesian_state_update

__all__ = [
    # Bethe FE learning
    "BetheFEBeliefs",
    "BetheFELearner",
    # Gated learning
    "GatedBeliefs",
    "GatedDirichletLearner",
    # Dirichlet learning
    "DirichletLearner",
    "DirichletParameters",
    "FixedLearner",
    "FixedParameterBeliefs",
    "ParameterLearner",
    "create_T_prior_self_transition",
    "create_uniform_prior",
    "get_expected_T",
    "get_expected_B",
    # State inference
    "bayesian_state_update",
]
