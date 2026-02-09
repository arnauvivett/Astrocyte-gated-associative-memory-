

import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm.notebook import tqdm
from scipy.ndimage import gaussian_filter1d
from matplotlib.patches import Patch
import math



def discrete_pattern_generator(N,K,noise):

    if 1 <=noise*N <=20:
        n_flips = int(noise*N) 
    elif 1 > noise*N :
        n_flips = 0
    elif noise*N > 20:
        n_flips = 20

    # Generate random binary memories
    patterns = 2 * torch.randint(2, (K, N)).float() - 1

    x0 = patterns[0].clone()
    # Flip n_flips random entries for each memory vector
    idx = torch.randperm(N)[:n_flips]
    x0[idx] = -x0[idx]

    return(patterns,x0)



def create_smooth_density_bands(x, data, sigma=0):
    """
    Create smooth probability bands using KDE and Gaussian smoothing.
    
    Parameters:
    -----------
    x : array of x-axis values
    data : array of shape (n_points, n_reps)
    sigma : smoothing parameter for Gaussian filter
    
    Returns:
    --------
    median, q25, q75, q5, q95 : smoothed quantile curves
    """
    median = np.median(data, axis=1)
    q25 = np.percentile(data, 25, axis=1)
    q75 = np.percentile(data, 75, axis=1)
    q5 = np.percentile(data, 5, axis=1)
    q95 = np.percentile(data, 95, axis=1)
     
    # Apply Gaussian smoothing for nicer curves
    median_smooth = gaussian_filter1d(median, sigma=sigma)
    q25_smooth = gaussian_filter1d(q25, sigma=sigma)
    q75_smooth = gaussian_filter1d(q75, sigma=sigma)
    q5_smooth = gaussian_filter1d(q5, sigma=sigma)
    q95_smooth = gaussian_filter1d(q95, sigma=sigma)
    
    return median_smooth, q25_smooth, q75_smooth, q5_smooth, q95_smooth 

def plot_parameter_sweep(param_values, data_dict, param_label, colors):
    """
    Generic function to plot smooth density bands for multiple metrics.
    
    Parameters:
    -----------
    param_values : array of parameter values (x-axis)
    data_dict : dict with keys like 'distances', 'perplexities', etc.
                each value is array of shape (len(param_values), reps)
    param_label : str, label for x-axis (e.g., r'$\tau_x$')
    colors : list of colors for each subplot
    """

    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes = axes.flatten()
    
    for idx, ((metric_name, data), color) in enumerate(zip(data_dict.items(), colors)):
        ax = axes[idx]
        med, q25, q75, q5, q95 = create_smooth_density_bands(param_values, data, sigma=1)
        q10 = np.percentile(data, 10, axis=1)
        q90 = np.percentile(data, 90, axis=1)
        q20 = np.percentile(data, 20, axis=1)
        q80 = np.percentile(data, 80, axis=1)
        
        q10_smooth = gaussian_filter1d(q10, sigma=1.5)
        q90_smooth = gaussian_filter1d(q90, sigma=1.5)
        q20_smooth = gaussian_filter1d(q20, sigma=1.5)
        q80_smooth = gaussian_filter1d(q80, sigma=1.5)
        
        ax.fill_between(param_values, q5, q95, alpha=0.08, color=color, zorder=1)
        ax.fill_between(param_values, q10_smooth, q90_smooth, alpha=0.15, color=color, zorder=2)
        ax.fill_between(param_values, q20_smooth, q80_smooth, alpha=0.25, color=color, zorder=3)
        ax.fill_between(param_values, q25, q75, alpha=0.4, color=color, zorder=4)
        ax.plot(param_values, med, color=color, linewidth=2.5, zorder=5)
        
        ax.set_xscale('log')
        ax.set_xlabel(param_label, fontsize=12)
        ax.set_ylabel(metric_name.replace('_', ' ').title(), fontsize=12)
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Add legend
    legend_elements = [
        Patch(facecolor='gray', alpha=0.08, label='5th–95th percentile'),
        Patch(facecolor='gray', alpha=0.15, label='10th–90th percentile'),
        Patch(facecolor='gray', alpha=0.25, label='20th–80th percentile'),
        Patch(facecolor='gray', alpha=0.4, label='25th–75th percentile'),
        plt.Line2D([0], [0], color='black', linewidth=2.5, label='Median')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=5, fontsize=11,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fancybox=False, 
               edgecolor='black', framealpha=1.0)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    plt.show()



def Astrocyte_dynamics(Time,dt, x0,patterns, taup,taux,T):
    k = 10
    K = patterns.size(0) # num patterns
    N = patterns.size(1) # num neurons

    p = torch.ones(len(patterns))/K #initial condition for the astrocyte variable
    x = x0.clone() 

    t = torch.linspace(0, Time, int(Time/dt))

    distances=[]
    perplexities = []
    confidences = []
    energies=[]

    for _ in (range(len(t))):

        z = torch.tanh(k*x)
        f = (patterns @ z)**2/(2*N)  
        
        p = p.clamp_min(1e-10)
        logp = torch.log(p+1e-10)
        F = f-T*logp # fitness

        P = torch.diag(p) 
        b = K*(patterns.T @ P @ patterns).T @ z/N

        dxdt = (-x + b )/taux 

        dpdt = (torch.mul(p,F) - p*torch.dot(F,p))/taup      

        x = x+dxdt*dt
        p = p+dpdt*dt

        ####### OBSERVABLES:
        p = p / torch.sum(p)
        logp = torch.log(p+1e-10)
        entropy = -torch.dot(p,logp)
        perplexity = torch.exp(entropy) 

        distance = 0.5*(patterns[0].T@patterns[0]-((z).T@patterns[0]))
        confidence = torch.mean(torch.abs(b))
        logcosh = torch.logaddexp(k * x, -k * x) - torch.log(torch.tensor(2.0)) 
        Lx = (1 / k) * torch.sum(logcosh)
        energy = -K*T*entropy - K*torch.dot(p,f)+torch.dot(x,z)-Lx

        confidences.append(confidence)
        energies.append(energy)

        if distance > 0.01:
            distances.append(distance)
        if perplexity > 1.1:
            perplexities.append(perplexity)
        if distance <=0.001 and perplexity <=1.1:
            break

    return(distances,perplexities,confidences,energies)



def run_parameter_sweep(
    sweep_name, sweep_values, 
    N=30, K=100, noise=0.2, Time=10, dt=0.001, reps=50, 
    taup=1, taux=1, T=0.01,
):
    
    time_taken_dist = []
    time_taken_perp = []
    distances_final = []
    perp_final = []
    conf_final = []
    energy_final = []

    for i in tqdm(sweep_values):
        # adjust dt if needed
        dt_eff = dt
        if i < 0.01:
            dt_eff = i * 0.05

        for _ in range(reps):
            patterns, x0 = discrete_pattern_generator(N, K, noise)

            # set swept parameter
            if sweep_name == "taup":
                taup_eff, taux_eff, T_eff = i, taux, T
            elif sweep_name == "taux":
                taup_eff, taux_eff, T_eff = taup, i, T
            elif sweep_name == "T":
                taup_eff, taux_eff, T_eff = taup, taux, i

            distances, perplexities, confidences, energies = Astrocyte_dynamics(
                Time, dt_eff, x0, patterns, taup=taup_eff, taux=taux_eff, T=T_eff
            )

            time_taken_dist.append(len(distances) * dt_eff)
            time_taken_perp.append(len(perplexities) * dt_eff)
            distances_final.append(distances[-1])
            perp_final.append(perplexities[-1])
            conf_final.append(confidences[-1])
            energy_final.append(energies[-1])

    time_taken_dist = np.array(time_taken_dist).reshape(len(sweep_values), reps)
    time_taken_perp = np.array(time_taken_perp).reshape(len(sweep_values), reps)
    distances_final = np.array(distances_final).reshape(len(sweep_values), reps)
    perp_final      = np.array(perp_final).reshape(len(sweep_values), reps)
    conf_final      = np.array(conf_final).reshape(len(sweep_values), reps)
    energy_final    = np.array(energy_final).reshape(len(sweep_values), reps)

    data_dict = {
        "Error": distances_final,
        "Perplexity": perp_final,
        "Confidence": conf_final,
        "Error_conv._Time": time_taken_dist,
        "Perplexity_conv._Time": time_taken_perp,
        "Energy": energy_final,
    }

    colors = ["royalblue", "crimson", "orange", "darkblue", "firebrick", "forestgreen"]

    xlabel = {"taup": r"$\tau_p$", "taux": r"$\tau_x$", "T": r"$T$"}[sweep_name]
    plot_parameter_sweep(sweep_values, data_dict, xlabel, colors)

    return data_dict


# sweep tau_x (taup fixed)
taux = np.logspace(-3, 5, 100)
data_tau_x = run_parameter_sweep("taux",taux)

# sweep tau_p (taux fixed)
taup = np.logspace(-3, 3, 100)
data_tau_p = run_parameter_sweep("taup",taup)

# sweep Temperature (taup & taux fixed)
T = np.logspace(-3, 3, 100)
data_T = run_parameter_sweep("T", T)
