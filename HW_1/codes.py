import numpy as np
import matplotlib.pyplot as plt

MAX_ITER = 100
ERROR = 1e-6

# Algorithms part

# implementation of bisection method
def bisection_method(func, lower_limit, upper_limit):

    a = lower_limit
    b = upper_limit

    if(func(a) * func(b) > 0):
        print("Unfortunatelly there is no any roots in that interval")
        return None, None, 0, []
    
    sequence = []

    for i in range(MAX_ITER):
        c = (a + b) / 2
        sequence.append(c)

        # Stopping criteria controls
        if(abs(func(c)) < ERROR or (b - a) / 2 < ERROR):
            return c, func(c), i+1, sequence

        if(func(a) * func(c) < 0):
            b = c
        else:
            a = c

    return c, func(c), MAX_ITER, sequence


# implementation of fixed-point method
def fixed_point_iteration(g, f_original, x_starting):
    sequence = [x_starting]
    x_curr = x_starting

    # change f(x) = 0 into a form like x = g(x)
    for i in range(MAX_ITER):
        try:

            x_next = g(x_curr)
            sequence.append(x_next)

            if(abs(x_next - x_curr) < ERROR or abs(f_original(x_next)) < ERROR):
                return x_next, f_original(x_next), i + 1, sequence
            
            x_curr = x_next
        except OverflowError:
            print(f"OverflowError: Calculation failed due to divergence at iteration {i+1}")
            return None, None, i + 1, sequence
            
    return x_curr, f_original(x_curr), MAX_ITER, sequence

# implementation of newtons method
def newtons_method(original_f, derivate_f, x_starting):
    sequence = [x_starting]
    x_curr = x_starting

    for i in range(MAX_ITER):
        derivative = derivate_f(x_curr)
        if(abs(derivative) < 1e-12):
            print("Derivative too close to zero, we cannot continue")
            return None, None, i, sequence
        
        x_next = x_curr - original_f(x_curr) / derivative
        sequence.append(x_next)

        if(abs(x_next - x_curr) < ERROR or abs(original_f(x_next)) < ERROR):
            return x_next, original_f(x_next), i + 1, sequence
        
        x_curr = x_next

    return x_next, original_f(x_next), MAX_ITER, sequence


# Define of Problems

# General polnomial    ->   f(x) = x^3 − x − 2.
foo1 = lambda x: x**3 - x - 2
dif_foo1 = lambda x: 3*x**2 - 1

g1_convergent = lambda x: np.power(x + 2, 1/3)
g1_divergent = lambda x: x**3 - 2

# Transcendental Equation   ->   f(x) = cos(x) − x
foo2 = lambda x: np.cos(x) - x
dif_foo2 = lambda x: -np.sin(x) - 1

# Multiple Roots/Singularities   ->    f(x) = x^3
foo3 = lambda x: x**3
dif_foo3 = lambda x: 3*x**2

# Test and execution of problems

print("--- Problem 1: General Polynomial f(x) = x^3 - x - 2 ---")
 
# Bisection on [1, 2]
root, res, iters, seq_bisect_p1 = bisection_method(foo1, 1, 2)
print(f"Bisection Result:               Root={root:.6f}, Res={res:.2e}, Iters={iters}")
 
# Fixed-Point (Convergent) g(x) = (x+2)^(1/3)
root, res, iters, seq_fp_conv = fixed_point_iteration(g1_convergent, foo1, 1.5)
print(f"Fixed-Point (Convergent) Result: Root={root:.6f}, Res={res:.2e}, Iters={iters}")
 
# Fixed-Point (Divergent) g(x) = x^3 - 2
root, res, iters, seq_fp_div = fixed_point_iteration(g1_divergent, foo1, 1.5)
print(f"Fixed-Point (Divergent) Result:  Root={root}, Iters={iters} (Note: Likely Diverged)")
 
# Newton's Method for Problem 1
root, res, iters, seq_newt_p1 = newtons_method(foo1, dif_foo1, 1.5)
print(f"Newton's Method Result:          Root={root:.6f}, Res={res:.2e}, Iters={iters}\n")
 
 
print("--- Problem 2: Transcendental Equation f(x) = cos(x) - x ---")
 
# Newton with initial guess 0.5
root, res, iters, seq_newt_p2_05 = newtons_method(foo2, dif_foo2, 0.5)
print(f"Newton (Guess 0.5) Result: Root={root:.6f}, Res={res:.2e}, Iters={iters}")
 
# Newton with initial guess 2.0  ->  sensitivity analysis
root, res, iters, seq_newt_p2_20 = newtons_method(foo2, dif_foo2, 2.0)
print(f"Newton (Guess 2.0) Result: Root={root:.6f}, Res={res:.2e}, Iters={iters}\n")
 
 
print("--- Problem 3: Multiple Roots f(x) = x^3 ---")
 
# Newton for triple root at x=0  ->  convergence is linear not quadratic
root, res, iters, seq_newt_p3 = newtons_method(foo3, dif_foo3, 1.0)
print(f"Newton Result: Root={root:.8f}, Res={res:.2e}, Iters={iters}")
print("Note: Convergence is slow (linear) because f'(root) = 0.\n")



# Graphical part -> Directly taken from AI as it is about sckreatching somethings, note about understanding working mechanic of algorithms

TRUE_ROOT_P1 = 1.521379706804567   # exact root of x^3 - x - 2
TRUE_ROOT_P2 = 0.7390851332151607  # exact root of cos(x) - x (Dottie number)
TRUE_ROOT_P3 = 0.0                 # exact root of x^3
 
def compute_errors(sequence, true_root):
    return [abs(x - true_root) for x in sequence]
 
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Convergence Plots (semilogy: |x_k - x*| vs Iteration)", fontsize=13)
 
# --- Plot 1: Problem 1 comparison ---
ax = axes[0]
ax.semilogy(compute_errors(seq_bisect_p1, TRUE_ROOT_P1), 'b-o', markersize=4, label="Bisection")
ax.semilogy(compute_errors(seq_fp_conv,   TRUE_ROOT_P1), 'g-s', markersize=4, label="Fixed-Point (Conv.)")
ax.semilogy(compute_errors(seq_newt_p1,   TRUE_ROOT_P1), 'r-^', markersize=4, label="Newton")
ax.set_title("Problem 1: $f(x) = x^3 - x - 2$")
ax.set_xlabel("Iteration")
ax.set_ylabel("|x_k - x*|")
ax.legend()
ax.grid(True, which="both", linestyle="--", alpha=0.5)
 
# --- Plot 2: Problem 2 Newton sensitivity ---
ax = axes[1]
ax.semilogy(compute_errors(seq_newt_p2_05, TRUE_ROOT_P2), 'b-o', markersize=4, label="Newton (x0=0.5)")
ax.semilogy(compute_errors(seq_newt_p2_20, TRUE_ROOT_P2), 'r-s', markersize=4, label="Newton (x0=2.0)")
ax.set_title("Problem 2: $f(x) = \\cos(x) - x$")
ax.set_xlabel("Iteration")
ax.set_ylabel("|x_k - x*|")
ax.legend()
ax.grid(True, which="both", linestyle="--", alpha=0.5)
 
# --- Plot 3: Problem 3 Newton slow convergence ---
ax = axes[2]
errors_p3 = compute_errors(seq_newt_p3, TRUE_ROOT_P3)
# filter out zeros before semilogy
errors_p3_safe = [e if e > 0 else 1e-20 for e in errors_p3]
ax.semilogy(errors_p3_safe, 'r-^', markersize=4, label="Newton")
ax.set_title("Problem 3: $f(x) = x^3$ (Linear Convergence)")
ax.set_xlabel("Iteration")
ax.set_ylabel("|x_k - x*|")
ax.legend()
ax.grid(True, which="both", linestyle="--", alpha=0.5)
 
plt.tight_layout()
plt.savefig("convergence_plots.png", dpi=150)
plt.show()
print("Convergence plots saved as 'convergence_plots.png'")
