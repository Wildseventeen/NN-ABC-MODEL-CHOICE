## abc_utils.py
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import pdist, cdist
from enum import Enum

# ========================
# Distance Enum
# ========================
class Distance(Enum):
    WASS = 0
    WASS_LOG = 1
    STAT = 2

DISTANCE_LABELS = {
    Distance.WASS: 'Wass',
    Distance.WASS_LOG: 'Wass_log',
    Distance.STAT: 'Stat'
}

# ========================
# Distance Functions
# ========================
def stat_distance(observed_data, simulated_data):
    log_observed = np.log(observed_data)
    observed_stats = np.array([np.sum(observed_data),
                               np.sum(log_observed),
                               np.sum(log_observed**2)])
    log_simulated = np.log(simulated_data)
    simulated_stats = np.array([np.sum(simulated_data),
                                np.sum(log_simulated),
                                np.sum(log_simulated**2)])
    return np.linalg.norm(observed_stats - simulated_stats)

def cramer_von_mises_distance(obs, sim):
    n, m = len(obs), len(sim)
    combined = np.concatenate((obs, sim))
    ranks = rankdata(combined)
    obs_ranks, sim_ranks = np.sort(ranks[:n]), np.sort(ranks[n:])
    i, j = np.arange(1, n+1), np.arange(1, m+1)
    term1 = n * np.sum((obs_ranks - i)**2)
    term2 = m * np.sum((sim_ranks - j)**2)
    denom = n*m*(n+m)
    return (term1 + term2)/denom - (4*n*m - 1)/(6*(n+m))

def wasserstein_distance(obs, sim):
    if len(obs) == len(sim):
        return np.mean(np.abs(np.sort(obs) - np.sort(sim)))
    from scipy.stats import wasserstein_distance as ws
    return ws(obs, sim)

def wasserstein_log_distance(obs, sim):
    obs = np.log(obs)
    sim = np.log(sim)
    if len(obs) == len(sim):
        return np.mean(np.abs(np.sort(obs) - np.sort(sim)))
    from scipy.stats import wasserstein_distance as ws
    return ws(obs, sim)

def gaussian_kernel(sq_distances, sigma):
    return np.exp(-sq_distances / (2 * sigma))

def maximum_mean_discrepancy(obs, sim, obs_sq_dist=None, sigma=None):
    if obs_sq_dist is None:
        obs_sq_dist = pdist(obs.reshape(-1,1), 'sqeuclidean')
    if sigma is None:
        sigma = np.median(obs_sq_dist)**0.5
    sim_sq_dist = pdist(sim.reshape(-1,1), 'sqeuclidean')
    mixed_sq_dist = cdist(obs.reshape(-1,1), sim.reshape(-1,1), 'sqeuclidean')
    k_xx = np.mean(gaussian_kernel(obs_sq_dist, sigma))
    k_yy = np.mean(gaussian_kernel(sim_sq_dist, sigma))
    k_xy = np.mean(gaussian_kernel(mixed_sq_dist, sigma))
    return k_xx + k_yy - 2 * k_xy

# ========================
# ABC Utility Functions
# ========================
def compute_distances(observed_sample, sims):
    n_sim = sims.shape[0]
    #obs_sq_dist = pdist(observed_sample.reshape(-1, 1), 'sqeuclidean')
    #sigma = np.median(obs_sq_dist) ** 0.5
    distances = {name: np.zeros(n_sim) for name in DISTANCE_LABELS.values()}
    for i in range(n_sim):
        sim_sample = sims[i]
        distances['Wass'][i] = wasserstein_distance(observed_sample, sim_sample)
        distances['Wass_log'][i] = wasserstein_log_distance(observed_sample, sim_sample)
        distances['Stat'][i] = stat_distance(observed_sample, sim_sample)
    return distances


def summarize_percentile(theta, models, distances, percentile):
    """
    Compute posterior model probabilities and mean parameter estimates
    for each model given the ABC tolerance percentile.
    Works automatically for any number of models.
    """
    n = len(distances)
    k = max(1, round(n * percentile / 100))
    idx = np.argsort(distances)[:k]
    selected_models = models[idx]
    selected_theta = theta[idx]

    model_probs, theta_means = {}, {}
    unique_models = np.unique(models)
    for m in unique_models:
        mask = selected_models == m
        model_probs[m] = np.mean(mask)
        theta_means[m] = np.mean(selected_theta[mask], axis=0) if np.any(mask) else np.nan
    return model_probs, theta_means


def run_abc_for_one_observed(args):
    """
    General-purpose ABC runner that supports any number of models.
    Returns nested dictionaries with posterior model probabilities
    and mean parameter estimates for each distance and percentile.
    """
    observed_sample, sims, theta, models, percentiles = args
    distances = compute_distances(observed_sample, sims)
    results = {}

    for dist_enum in Distance:
        dist_name = DISTANCE_LABELS[dist_enum]
        results[dist_name] = {'model_probs': [], 'theta_means': []}
        for perc in percentiles:
            model_probs, theta_means = summarize_percentile(theta, models, distances[dist_name], perc)
            results[dist_name]['model_probs'].append(model_probs)
            results[dist_name]['theta_means'].append(theta_means)
    return results
