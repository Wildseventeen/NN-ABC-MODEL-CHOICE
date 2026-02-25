import os, sys, random, datetime, numpy as np
from multiprocessing import Pool, cpu_count

# Import from parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from abc_utils_normal import run_abc_for_one_observed, Distance, DISTANCE_LABELS

def main():
    print(datetime.datetime.now())
    n_observed, sample_size, n_sim = 100, 100, 1000000
    percentiles = [0.1]
    simulated_datasets = np.load('data/simulated_datasets.npz')
    sims = simulated_datasets['sims']
    thetas = simulated_datasets['thetas']
    models = simulated_datasets['models']
    n_params = 1
    for j,k in enumerate(['0', '0.1', '0.2', '0.3', '0.4', '0.5']):
        observed_datasets = np.load(f'data/observed_datasets_{k}.npz')['observed_datasets']
        args_list = [(obs, sims, thetas, models, percentiles) for obs in observed_datasets]
    
        with Pool(cpu_count()) as pool:
            all_results = pool.map(run_abc_for_one_observed, args_list)
    
        distance_names = list(DISTANCE_LABELS.values())
        n_dist, n_perc, n_models = len(distance_names), len(percentiles), 2
        model_probs_summary = np.zeros((n_observed, n_dist, n_perc, n_models))
        
        theta_means_summary = np.zeros((n_observed, n_dist, n_perc, n_models, n_params))
    
        for i, res in enumerate(all_results):
            for d_idx, dist_name in enumerate(distance_names):
                for p_idx in range(n_perc):
                    model_probs = res[dist_name]['model_probs'][p_idx]
                    theta_means = res[dist_name]['theta_means'][p_idx]
                    for m in range(n_models):
                        model_probs_summary[i, d_idx, p_idx, m] = model_probs.get(m, 0.0)
                        theta_means_summary[i, d_idx, p_idx, m, :] = theta_means.get(m, np.nan)
    
        np.savez(f'distanceABC_results_{k}.npz',
                 model_probs=model_probs_summary,
                 theta_means=theta_means_summary,
                 percentiles=percentiles,
                 distance_names=distance_names,
                 model_labels=['0', '0.1', '0.2', '0.3', '0.4', '0.5'])
        print(datetime.datetime.now())
        print(f'{k} saved')
if __name__ == "__main__":
    main()

