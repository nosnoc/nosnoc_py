from disc_obstacle import load_solution, animate, plot_time_series

sol = load_solution()
x, u, t, t_u = sol["x"], sol["u"], sol["t"], sol["t_u"]
print(float(sol["objective"]), bool(sol["converged"]))
animate(x)
plot_time_series(x, u, t, t_u)
sol.close()