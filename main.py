import numpy as np
import matplotlib.pyplot as plt

def solve_laplace(init_psi, alpha, N_iter):
    r"""
    Author: Bosco Kwong, Date: 01/03/2026
    
    Purpose: This function solves Laplace's equation using the over-relaxation method
    
    Input:
        init_psi: 2D matrix containing the initial \psi, including boundaries
        alpha:    the coefficient of over-relaxation
        N_iter:   maximum number of iterations performed
    
    Output:
        psi:         2D matrix of the value of \psi after (up to) N_iter iterations
        hist_values: (N_iter x 3) matrix that contains historical values of 3 points 
                    during the iteration (1 in upper, 1 in middle, 1 in lower)
    
    Constraints:
        The boundaries of \psi are kept constant during the iterations
    """
    
    psi = init_psi.copy()
    rows, cols = psi.shape
    
    # Monitor points
    p1 = (rows // 4, cols // 4)
    p2 = (rows // 2, cols // 2)
    p3 = (3 * rows // 4, 3 * cols // 4)
    
    hist_values = []
    
    for m in range(N_iter):
        max_diff = 0.0
        
        for i in range(rows - 2, 0, -1):
            for j in range(cols - 2, 0, -1):
                old_val = psi[i, j]
                
                residual = (
                    + psi[i, j+1]
                    + psi[i, j-1] 
                    + psi[i-1, j] 
                    + psi[i+1, j] 
                    - 4 * psi[i, j]
                )
                
                psi[i, j] = old_val + (alpha / 4.0) * residual
                
                diff = abs(psi[i, j] - old_val)
                if diff > max_diff:
                    max_diff = diff

        hist_values.append([psi[p1], psi[p2], psi[p3]])
        
        # Stop condition
        if max_diff < 1e-5: 
            print(f"Laplace converged at iteration {m+1} with alpha={alpha}")
            break
            
    return psi, np.array(hist_values)

def solve_poisson(init_psi, fixed_psi, source):
    r"""
    Author: Bosco Kwong, Date: 01/03/2026
    
    Purpose: Solve Poisson's equation, i.e. del^2 \psi = source
    
    Input:
        init_psi:  2D matrix containing the initial \psi values
        fixed_psi: 2D matrix that flags which elements in \psi are constants
                    (1 if kept constant, 0 otherwise)
        source:    2D matrix indicating the source term of Poisson's equation
        
    Output:
        psi:       2D matrix of \psi after solving Poisson's equation
        
    Constraints:
        The value of \alpha and number of iterations must be automatically adjusted
    """
    
    psi = init_psi.copy()
    rows, cols = psi.shape
    
    # Automatic adjustment of alpha
    alpha = 2 / (1 + np.sin(np.pi / (rows - 1)))
    N_iter = 5000
    
    for m in range(N_iter):
        max_diff = 0.0
        
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                if fixed_psi[i, j] == 1:
                    continue
                
                old_val = psi[i, j]
                
                residual = (
                    + psi[i, j+1]
                    + psi[i, j-1] 
                    + psi[i-1, j] 
                    + psi[i+1, j] 
                    - 4 * psi[i, j]
                    - source[i, j] / (rows - 1)**2 
                )
                
                psi[i, j] = old_val + (alpha / 4.0) * residual
                
                diff = abs(psi[i, j] - old_val)
                if diff > max_diff:
                    max_diff = diff
        
        if max_diff < 1e-5: 
            print(f"Poisson converged at iteration {m+1} with alpha={alpha:.4f}")
            break
            
    return psi

def run_laplace_simulation():
    N = 7 # Initially 7x7 grid
    x = np.linspace(0, 1, N)
    y = np.linspace(0, 1, N)
    X, Y = np.meshgrid(x, y)
    init_psi = np.zeros((N, N))
    
    # Boundary Conditions
    init_psi[-1, :] = np.sin(x) * np.sinh(1) # y=1
    init_psi[:, -1] = np.sin(1) * np.sinh(y) # x=1
    
    # Using Different Alpha
    alphas = [1, 1.1, 1.25, 1.35, 1.45, 2, 2.1]
    max_iter = 30
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 6))
    
    final_psi = None
    
    # Variables to track dynamic y-limits
    y_min = float('inf')
    y_max = float('-inf')
    
    for alpha in alphas:
        psi_sol, hist = solve_laplace(init_psi, alpha, max_iter)
        
        ax1.plot(hist[:, 1], label=f'$\\alpha={alpha}$')
        ax2.plot(hist[:, 1], label=f'$\\alpha={alpha}$')
        
        diffs = np.diff(hist[:, 1])
        ax3.plot(range(1, len(hist)), diffs, label=f'$\\alpha={alpha}$')
        
        if alpha < 2.0:
            y_min = min(y_min, np.min(diffs))
            y_max = max(y_max, np.max(diffs))
            
        if alpha == 1.35:
            final_psi = psi_sol

    ax1.set_title(r'Convergence of $\psi$ at center point')
    ax1.set_xlabel(r'Iteration ($m$)')
    ax1.set_ylabel(r'$\psi$ Value')
    ax1.legend()
    ax1.grid(True)
    ax1.set_box_aspect(1)

    ax2.set_title(r'Convergence (Zoomed In)')
    ax2.set_xlabel(r'Iteration ($m$)')
    ax2.set_ylabel(r'$\psi$ Value')
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, .3)
    ax2.legend()
    ax2.grid(True)
    ax2.set_box_aspect(1)

    ax3.set_title(r'Iteration Step Change ($\Delta \psi$)')
    ax3.set_xlabel(r'Iteration ($m$)')
    ax3.set_ylabel(r'$\psi^{m} - \psi^{m-1}$')
    ax3.axhline(0, color='black', linewidth=1, linestyle='--')
    ax3.set_box_aspect(1)

    # Apply dynamic limits on y-axis
    margin = 0.1 * (y_max - y_min) if (y_max - y_min) != 0 else 0.01
    ax3.set_xlim(0, 20)
    ax3.set_ylim([y_min - margin, y_max + margin])

    ax3.legend()
    ax3.grid(True)

    plt.tight_layout()
    plt.show()

    # Analytic Comparison
    if final_psi is not None:
        analytic_psi = np.sin(X) * np.sinh(Y)
        error = np.abs(final_psi - analytic_psi)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Contour Plots 
        c1 = axes[0].contourf(X, Y, final_psi, levels=20, cmap="plasma")
        axes[0].set_title("Numerical Solution")
        axes[0].set_aspect("equal")
        fig.colorbar(c1, ax=axes[0])
        
        c2 = axes[1].contourf(X, Y, analytic_psi, levels=20, cmap="plasma")
        axes[1].set_title("Analytic Solution")
        axes[1].set_aspect("equal")
        fig.colorbar(c2, ax=axes[1])
        
        c3 = axes[2].contourf(X, Y, error, levels=20, cmap="plasma")
        axes[2].set_title("Absolute Error")
        axes[2].set_aspect("equal")
        fig.colorbar(c3, ax=axes[2])
        
        plt.show()

def run_poisson_simulation():
    N = 50 # Refined mesh
    x = np.linspace(0, 1, N)
    y = np.linspace(0, 1, N)
    X, Y = np.meshgrid(x, y)
    
    # Earthed container: \psi = 0 on boundaries 
    init_psi = np.zeros((N, N))
    fixed_psi = np.zeros((N, N))
    fixed_psi[0, :] = 1
    fixed_psi[-1, :] = 1
    fixed_psi[:, 0] = 1
    fixed_psi[:, -1] = 1
    
    q = 1e5  # Charge magnitude 
    
    # Single Line Charge
    monopoles = [
        ("Line Charge (Centered)", [(N//2, N//2, q)]),
        ("Line Charge (Off-center)", [(N//4, N//4, q)])
    ]
    
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, (title, charges) in zip(axes1, monopoles):
        source = np.zeros((N, N))
        
        for cx, cy, val in charges:
            source[cy, cx] = val #matrix indices are [y, x]
            
        psi_sol = solve_poisson(init_psi, fixed_psi, source)
        
        c = ax.contourf(X, Y, psi_sol, levels=50, cmap='plasma')
        ax.contour(X, Y, psi_sol, levels=50, colors='k', alpha=0.2, linewidths=0.5)
        
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        fig1.colorbar(c, ax=ax, label=r'Potential ($\psi$)')
        
    fig1.suptitle("Single Line Charges in an Earthed Container", fontsize=16)
    plt.tight_layout()
    plt.show() # Halts execution until the first window is closed

    # Dipole
    dipoles = [
        ("Dipole (Close Separation)", [(N//2, N//2 - 2, q), (N//2, N//2 + 2, -q)]),
        ("Dipole (Wide Separation)", [(N//2, N//4, q), (N//2, 3*N//4, -q)])
    ]
    
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, (title, charges) in zip(axes2, dipoles):
        source = np.zeros((N, N))
        
        for cx, cy, val in charges:
            source[cy, cx] = val
            
        psi_sol = solve_poisson(init_psi, fixed_psi, source)
        
        c = ax.contourf(X, Y, psi_sol, levels=50, cmap='plasma')
        ax.contour(X, Y, psi_sol, levels=50, colors='k', alpha=0.2, linewidths=0.5)
        
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        fig2.colorbar(c, ax=ax, label=r'Potential ($\psi$)')
        
    fig2.suptitle("Dipoles in an Earthed Container", fontsize=16)
    plt.tight_layout()
    plt.show()

def get_base_flow(N, x, y, U0, y1):
    """Initializes the base parallel plate uniform flow."""
    init_psi = np.zeros((N, N))
    fixed_psi = np.zeros((N, N))
    source = np.zeros((N, N))
    
    # Pre-fill Interior with Linear Profile
    for i in range(N):
        init_psi[i, :] = U0 * y[i]
    
    # Fix Top and Bottom plates
    fixed_psi[-1, :] = 1
    fixed_psi[0, :] = 1
    
    # Fix Left and Right Boundaries to Linear Profile
    fixed_psi[:, 0] = 1
    fixed_psi[:, -1] = 1
    
    return init_psi, fixed_psi, source

def run_fluid_simulation():
    N = 100
    U0 = 1.0
    y1 = 1.0
    x = np.linspace(-1, 1, N)
    y = np.linspace(-y1, y1, N)
    X, Y = np.meshgrid(x, y)
    
    # 0. No Obstacle
    psi, fix, src = get_base_flow(N, x, y, U0, y1)
    sol = solve_poisson(psi, fix, src)
    
    fig0, ax0 = plt.subplots(figsize=(8, 8)) # Adjusted figsize for square aspect
    c0 = ax0.contourf(X, Y, sol, levels=30, cmap='plasma')
    ax0.contour(X, Y, sol, levels=30, colors='k', alpha=0.3, linewidths=0.5)
    ax0.set_title("Without Obstacle")
    ax0.set_aspect('equal')
    fig0.colorbar(c0, ax=ax0, label=r'Stream function ($\psi$)')
    plt.show()
    
    # 1. Rectangular Obstacle
    psi_rect, fix_rect, src = get_base_flow(N, x, y, U0, y1)
    
    # Create a central rectangular mask
    mask_rect = (np.abs(X) <= 0.2) & (np.abs(Y) <= 0.2)
    psi_rect[mask_rect] = 0
    fix_rect[mask_rect] = 1
    
    sol_rect = solve_poisson(psi_rect, fix_rect, src)
    
    fig1, ax1 = plt.subplots(figsize=(8, 8)) # Adjusted figsize for square aspect
    c1 = ax1.contourf(X, Y, sol_rect, levels=30, cmap='plasma')
    ax1.contour(X, Y, sol_rect, levels=30, colors='k', alpha=0.3, linewidths=0.5)
    ax1.add_patch(plt.Rectangle((-0.2, -0.2), 0.4, 0.4, color='black', alpha=0.5))
    ax1.set_title("Rectangular Obstacle")
    ax1.set_aspect('equal')
    fig1.colorbar(c1, ax=ax1, label=r'Stream function ($\psi$)')
    plt.show()

    # 2. Circular Obstacle
    psi_circ, fix_circ, src = get_base_flow(N, x, y, U0, y1)
    
    a = 0.2 # Cylinder radius
    r2 = X**2 + Y**2
    mask_circ = r2 <= a**2
    psi_circ[mask_circ] = 0
    fix_circ[mask_circ] = 1
    
    sol_circ = solve_poisson(psi_circ, fix_circ, src)
    
    # Compute Analytic Solution and Absolute Error
    analytic_psi = np.zeros_like(sol_circ)
    error_psi = np.zeros_like(sol_circ)
    
    for i in range(N):
        for j in range(N):
            r_val = np.sqrt(r2[i, j])
            if r_val > a: # Outside the cylinder
                analytic_psi[i, j] = U0 * Y[i, j] * (1 - a**2 / r2[i, j])
                error_psi[i, j] = np.abs(sol_circ[i, j] - analytic_psi[i, j])
            else: # Inside the cylinder (psi=0)
                analytic_psi[i, j] = 0
                error_psi[i, j] = 0 
                
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))
    
    c2_0 = axes2[0].contourf(X, Y, sol_circ, levels=30, cmap='plasma')
    axes2[0].contour(X, Y, sol_circ, levels=30, colors='k', alpha=0.3, linewidths=0.5)
    axes2[0].set_title(r"Numerical $\psi$ (Circular)")
    fig2.colorbar(c2_0, ax=axes2[0])
    
    c2_1 = axes2[1].contourf(X, Y, analytic_psi, levels=30, cmap='plasma')
    axes2[1].contour(X, Y, analytic_psi, levels=30, colors='k', alpha=0.3, linewidths=0.5)
    axes2[1].set_title(r"Analytic $\psi$")
    fig2.colorbar(c2_1, ax=axes2[1])
    
    c2_2 = axes2[2].contourf(X, Y, error_psi, levels=30, cmap='plasma')
    axes2[2].set_title("Absolute Error")
    fig2.colorbar(c2_2, ax=axes2[2])
    
    for ax in axes2:
        ax.add_patch(plt.Circle((0, 0), a, color='black', alpha=0.5))
        ax.set_aspect('equal')
        
    plt.suptitle("Circular Obstacle", fontsize=14)
    plt.tight_layout()
    plt.show()

    # 3. Reduced Width of Outflow
    psi_out, fix_out, src = get_base_flow(N, x, y, U0, y1)
    
    mask_top = (X >= 0.5) & (Y >= 0.25)
    psi_out[mask_top] = U0 * y1
    fix_out[mask_top] = 1
    
    mask_bot = (X >= 0.5) & (Y <= -0.25)
    psi_out[mask_bot] = -U0 * y1
    fix_out[mask_bot] = 1
    
    # Converse Total Flux at Outflow    
    for i in range(N):
        if -0.25 <= y[i] <= 0.25:
            psi_out[i, -1] = U0 * y[i] * 4
            fix_out[i, -1] = 1

    sol_out = solve_poisson(psi_out, fix_out, src)
    
    fig3, ax3 = plt.subplots(figsize=(8, 8))
    c3 = ax3.contourf(X, Y, sol_out, levels=30, cmap='plasma')
    ax3.contour(X, Y, sol_out, levels=30, colors='k', alpha=0.3, linewidths=0.5)
    
    # Draw the solid boundary blocks spanning the new domain size
    ax3.fill_between([0.5, 1.0], 0.25, y1, color='black', alpha=0.5)
    ax3.fill_between([0.5, 1.0], -y1, -0.25, color='black', alpha=0.5)
    
    ax3.set_title("Reduced Width of Outflow")
    ax3.set_aspect('equal')
    fig3.colorbar(c3, ax=ax3, label=r'Stream function ($\psi$)')
    plt.show()

if __name__ == "__main__":
    #run_laplace_simulation()
    #run_poisson_simulation()
    run_fluid_simulation()