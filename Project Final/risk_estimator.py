import numpy as np

def estimate_risk_measures(r1, r2, alpha, beta):
    #VaR: the alpha quantile of r1
    var = np.quantile(r1, alpha, method="inverted_cdf")

    #We keep r2 only in the moments when r1 is in crisis
    crisis = r1 <= var
    r2_crisis = r2[crisis]

    #CoVaR: the beta quantile of r2 in crisis, MES: the mean of r2 in crisis
    covar = np.quantile(r2_crisis, beta, method="inverted_cdf")
    mes = np.mean(r2_crisis)
    return var, covar, mes