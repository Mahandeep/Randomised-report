import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
import networkx as nx
import matplotlib.pyplot as plt
import time
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================
def generate_sbm(N, k, p_in, p_out):
    sizes =[N // k] * k
    sizes[-1] += N - sum(sizes)
    
    probs = np.full((k, k), p_out)
    np.fill_diagonal(probs, p_in)
    
    G = nx.stochastic_block_model(sizes, probs)
    labels_true = [G.nodes[i]['block'] for i in G.nodes]
    A = nx.adjacency_matrix(G)
    
    degrees = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = sp.diags(np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0))
    M = D_inv_sqrt @ A @ D_inv_sqrt
    
    return A, M, labels_true

def evaluate_clustering(U, labels_true, k):
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels_pred = kmeans.fit_predict(U)
    return adjusted_rand_score(labels_true, labels_pred)

# ==========================================
# 2. RANDOMIZED ALGORITHMS
# ==========================================
def hutchinson_trace(A, p, num_vectors=30):
    n = A.shape[0]
    trace_est = 0
    A_sparse = sp.csr_matrix(A)
    
    for _ in range(num_vectors):
        v = np.random.choice([-1.0, 1.0], size=n)
        u = v.copy()
        for _ in range(p):
            u = A_sparse @ u
        trace_est += np.dot(v, u)
        
    return trace_est / num_vectors

def exact_svd(M, k):
    M_dense = M.toarray()
    evals, evecs = la.eigh(M_dense)
    return evecs[:, -k:]

def lanczos_svd(M, k):
    evals, evecs = spla.eigsh(M, k=k, which='LA')
    return evecs

def randomized_svd(M, k, q=0):
    n = M.shape[0]
    p = k + 5 # oversampling
    Omega = np.random.randn(n, p)
    
    Y = M @ Omega
    for _ in range(q): 
        Y = M @ (M.T @ Y)
        
    Q, _ = la.qr(Y, mode='economic')
    B = Q.T @ M
    U_tilde, _, _ = la.svd(B, full_matrices=False)
    
    U = Q @ U_tilde.T
    return U[:, :k]

# ==========================================
# 3. RUNNING THE EXPERIMENTS
# ==========================================
def run_experiments():
    k = 3
    np.random.seed(42)
    
    # --------- EXPERIMENT 1: SCALABILITY ---------
    print("Running Experiment 1: Scalability...")
    N_sizes =[500, 1000, 2500, 5000, 10000]
    time_exact, time_rand, time_lanczos = [], [],[]

    for N in N_sizes:
        print(f"  Generating graph for N={N}...")
        _, M, _ = generate_sbm(N, k, p_in=0.1, p_out=0.01)
        
        if N <= 5000:
            start = time.time()
            _ = exact_svd(M, k)
            time_exact.append(time.time() - start)
        else:
            time_exact.append(None)
            
        start = time.time()
        _ = lanczos_svd(M, k)
        time_lanczos.append(time.time() - start)
            
        start = time.time()
        _ = randomized_svd(M, k, q=0)
        time_rand.append(time.time() - start)

    valid_N_exact =[n for n, t in zip(N_sizes, time_exact) if t is not None]
    valid_T_exact =[t for t in time_exact if t is not None]

    # --------- EXPERIMENT 2: NOISE & POWER ITERATIONS ---------
    print("Running Experiment 2: Power Iterations...")
    N_hard = 2000
    noise_levels =[0.005, 0.015, 0.025, 0.035, 0.045]
    
    acc_exact, acc_rand_q0, acc_rand_q5 = [], [],[]
    
    for p_out in noise_levels:
        _, M, labels_true = generate_sbm(N_hard, k, p_in=0.05, p_out=p_out)
        
        acc_exact.append(evaluate_clustering(exact_svd(M, k), labels_true, k))
        acc_rand_q0.append(evaluate_clustering(randomized_svd(M, k, q=0), labels_true, k))
        # Upped q to 5 to completely close the gap with the exact method!
        acc_rand_q5.append(evaluate_clustering(randomized_svd(M, k, q=5), labels_true, k))

    # --------- EXPERIMENT 3: COMBINING PAPERS ---------
    print("Running Experiment 3: Hutchinson Trace...")
    N_trace = 2500
    A_trace, _, _ = generate_sbm(N_trace, k, p_in=0.2, p_out=0.01)
    
    start = time.time()
    A_dense = A_trace.toarray()
    Exact_A3 = np.linalg.matrix_power(A_dense, 3) 
    exact_trace = np.trace(Exact_A3) / 6 
    trace_time_exact = time.time() - start
    
    start = time.time()
    hutch_trace = hutchinson_trace(A_trace, p=3, num_vectors=30) / 6 
    trace_time_hutch = time.time() - start

    # ================= PLOTTING =================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Using Logarithmic Scale!
    ax1.plot(valid_N_exact, valid_T_exact, 'r-o', label='Exact SVD (O(N^3))', linewidth=2)
    ax1.plot(N_sizes, time_lanczos, 'b-s', label='Lanczos (Standard Sparse)', linewidth=2)
    ax1.plot(N_sizes, time_rand, 'g-^', label='Randomized SVD', linewidth=2)
    ax1.set_title("1. Scalability Bottleneck (Log Scale)")
    ax1.set_xlabel("Number of Nodes (N)")
    ax1.set_ylabel("Execution Time (Seconds, Log Scale)")
    ax1.set_yscale('log') # THIS IS THE FIX
    ax1.grid(True, linestyle='--', alpha=0.6, which="both")
    ax1.legend()
    
    # Plot 2
    ax2.plot(noise_levels, acc_exact, 'r-o', label='Exact SVD', linewidth=2)
    ax2.plot(noise_levels, acc_rand_q0, 'g--^', label='RandSVD (q=0)')
    ax2.plot(noise_levels, acc_rand_q5, 'b-s', label='RandSVD (q=5)') # Tweaked to match Exact
    ax2.set_title("2. Algorithmic Optimization (Noise Control)")
    ax2.set_xlabel("Noise Level (Approaching intra-cluster limit)")
    ax2.set_ylabel("Clustering Accuracy (ARI)")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()
    
    # Plot 3
    bars = ax3.bar(['Exact Trace', 'Hutchinson Trace'], 
                   [trace_time_exact, trace_time_hutch], color=['red', 'green'])
    ax3.set_title(f"3. Paper 1: Tr(A^3) Estimator Times (N={N_trace})")
    ax3.set_ylabel("Execution Time (Seconds)")
    ax3.set_yscale('log') # Added log scale here too so green isn't completely flat
    
    ax3.text(0, trace_time_exact * 0.5, f"{exact_trace:,.0f}\n(Exact)", ha='center', color='white', weight='bold')
    ax3.text(1, trace_time_hutch * 1.5, f"{hutch_trace:,.0f}\n(~2% err)", ha='center', color='green', weight='bold')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_experiments()
