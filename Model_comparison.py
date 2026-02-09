
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm.notebook import tqdm
import seaborn as sns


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

def Hopfield(Time,dt,x0,patterns):

    k = 10
    N = patterns.size(1)
    K = patterns.size(0)
    x = x0.clone() 
    W = (patterns.T @ patterns) /(N)

    t = torch.linspace(0, Time, int(Time/dt))
    for _ in (range(len(t))):

        y = torch.tanh(k*x)

        v = W.T @ y
        dxdt = -x + v

        f = patterns @ y/N
        x = x+dxdt*dt 

    initial_distance = 0.5*(torch.sum(patterns[0].T-x0.T))
    final_distance = 0.5*(torch.sum(patterns[0].T-torch.sign(y.T)))

    return(initial_distance,final_distance)


def Astro_neuro(Time,dt,x0,patterns):
    beta = 5
    N = patterns.size(1)
    psi_0 = -torch.outer(torch.tanh(beta * x0), torch.tanh(beta * x0))
    P0 = (1 / beta) * torch.atanh(psi_0)
    S0 = (1 / beta) * torch.atanh(-(1 / N ** 3) * torch.einsum('im,jm,km,lm,kl->ij', patterns.T, patterns.T, patterns.T, patterns.T, psi_0))
    x, S, P = x0.clone(), S0.clone(), P0.clone()

    t = torch.linspace(0, Time, int(Time/dt))
    for _ in (range(len(t))):
        
        y = torch.tanh(beta * x)
        g = torch.tanh(beta * S)
        psi = torch.tanh(beta * P)

        x += dt * (-x + g @ y)
        S += dt * (-S + torch.outer(y, y) + psi)
        P += dt * (-P + (1 / N ** 3) * torch.einsum('im,jm,km,lm,kl->ij', patterns.T, patterns.T, patterns.T, patterns.T, psi) + g)
        f = patterns @ y

    initial_distance = 0.5*(patterns[0].T@patterns[0] -(x0.T@patterns[0]))
    final_distance = 0.5*(torch.sum(patterns[0].T-torch.sign(y.T)))

    return(initial_distance,final_distance)


def Astrocytes(Time,dt,x0,patterns):
    k = 10
    T = 0.01
    taux = 1
    taup = 1
    
    K = patterns.size(0) # num patterns
    N = patterns.size(1) # num neurons
    p = torch.ones(len(patterns))/K #initial condition for the astrocyte variable
    x = x0.clone() 

    t = torch.linspace(0, Time, int(Time/dt))
    for _ in (range(len(t))):

        y = torch.tanh(k*x)
        f = (patterns @ y)**2/(2*N) 
        
        p = p.clamp_min(1e-10)
        logp = torch.log(p+1e-10)
        F = f-T*logp

        P = torch.diag(p) 
        b = K*(patterns.T @ P @ patterns).T @ y/N

        dxdt = (-x + b )/taux 

        dpdt = (torch.mul(p,F) - p*torch.dot(F,p))/taup      

        x = x+dxdt*dt
        p = p+dpdt*dt

    initial_distance = 0.5*(torch.sum(patterns[0].T-x0.T))
    final_distance = 0.5*(torch.sum(patterns[0].T-torch.sign(y.T)))

    return(initial_distance,final_distance)



def Error_heatmap(model_fn, title, Time=10, dt=0.001, N=20, N_reps=50):

    Noise_list = np.linspace(0.05,0.5,10)
    pattern_list = np.linspace(2,200,10).astype(int) 

    #Matrix to strore the final errors:
    result_matrix = np.zeros((len(Noise_list), len(pattern_list), 1))

    for i, noise in enumerate(tqdm(Noise_list)):
        for j, K in enumerate(tqdm(pattern_list)):
            errors =[]
            for _ in (range(N_reps)):
                
                patterns,x0 = discrete_pattern_generator(N,K,noise)
                _,final_distance = model_fn(Time,dt,x0,patterns)
                errors.append(final_distance)

            Error = torch.tensor(np.mean(errors))
            result_matrix[i, j, 0] = Error.item()

    #Plot the matrix as a heatmap:
    plt.figure(figsize=(8, 6))

    ax = sns.heatmap(result_matrix[:, :, 0], 
                    xticklabels=pattern_list, 
                    yticklabels=[f'{x:.0f}' for x in Noise_list*20], 
                    cmap="mako_r" , 
                    vmin=0, 
                    vmax=result_matrix[:, :, 0].max(), 
                    annot=False)

    ax.collections[0].colorbar.ax.invert_yaxis()
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    plt.xlabel("Pattern Dimension",fontsize=16)
    plt.ylabel("Noise Level",fontsize=16)
    plt.title(title, fontsize=16)
    plt.show()

    return(result_matrix)


heat_hopfield = Error_heatmap(Hopfield, title="Classical Hopfield model")
heat_krotov  = Error_heatmap(Astro_neuro, title="Neuron-astrocyte associative model")
heat_astro   = Error_heatmap(Astrocytes, title="Proposed model")

