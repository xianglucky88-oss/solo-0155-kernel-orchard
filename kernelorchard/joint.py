from .linear_gp import JointPrediction, posterior_queries


def joint_prediction(model, locations):
    """Posterior means and covariance for points and/or weighted combinations.

    A plain coordinate tuple denotes a single point.  :class:`WeightedCombination`
    and :class:`Receipt` inputs denote signed linear combinations of the latent
    field.  The returned object is a ``(means, covariance)`` tuple and also
    exposes ``means`` and ``covariance`` attributes.
    """
    means, covariance = posterior_queries(model, locations)
    return JointPrediction(means, covariance)
