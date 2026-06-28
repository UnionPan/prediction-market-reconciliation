"""Semantic quote-reconciliation layer built on the MarketCLIP data pipeline.

Discovers logical relations between prediction markets, encodes them as linear
payoff constraints, and projects incoherent quote vectors onto the feasible
polytope (weighted least squares via CVXPY). See notes/ARCHITECTURE.md.
"""
__all__: list[str] = []
