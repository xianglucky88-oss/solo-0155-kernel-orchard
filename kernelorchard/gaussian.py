from math import erfc, exp, pi, sqrt


def normal_cdf(z):
    return 0.5 * erfc(-z / sqrt(2))


def normal_pdf(z):
    return exp(-0.5 * z * z) / sqrt(2 * pi)
