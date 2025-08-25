import ioh
import smac
import numpy as np
from ConfigSpace import Configuration, ConfigurationSpace, Float
import matplotlib.pyplot as plt
from smac import Scenario, BlackBoxFacade
from smac.acquisition.function.probability_improvement import PI
from smac.acquisition.function.confidence_bound import LCB

# Schwefel function in 2d for nice plotting
# v--------------- You can also select other function ids (between 1-24)
objective_function = ioh.get_problem(fid=8, dimension=2)

def target_function(config: Configuration, seed=None) -> float:
  x = list(config.values())
  return -objective_function(x)

lower = objective_function.bounds.lb
upper = objective_function.bounds.ub
configspace = ConfigurationSpace()
configspace.add([Float(name=f"x{i}", bounds=(lower[i], upper[i])) for i in range(2)])

# Scenario
scenario = Scenario(
    configspace,
    n_trials=50, # <--------------- play with this
    deterministic=True,  # We have synthetic function here
)

# SMAC
optimizer = BlackBoxFacade(
    scenario=scenario,
    target_function=target_function,
    overwrite=True,
    acquisition_function=LCB(),  
    # v--------------- play with this (uncomment to see how differently the landscape is covered)
    #initial_design=BlackBoxFacade.get_initial_design(scenario=scenario, n_configs=40, max_ratio=1)
)

# optimize
incumbent = optimizer.optimize()

# Get the runhistory
trial_keys = list(optimizer.runhistory.keys())
config_ids = [tk.config_id for tk in trial_keys]
configs = [optimizer.runhistory.get_config(cid) for cid in config_ids]
trial_values = optimizer.runhistory.values()
hist_x = np.array([list(dict(c).values()) for c in configs])
hist_y = np.array([v.cost for v in trial_values])
is_intial_design = np.array(["Initial Design" in c.origin for c in configs])

# Get the incumbent info
inc_x = np.array(list(dict(incumbent).values()))
inc_y = optimizer.runhistory.get_cost(incumbent)

# Create a grid to plot
x0 = np.linspace(lower[0], upper[0], 100)
x1 = np.linspace(lower[1], upper[1], 100)
x0v, x1v = np.meshgrid(x0, x1)
y = np.zeros_like(x0v)
for i, _x0 in enumerate(x0):
  for j, _x1 in enumerate(x1):
    y[j,i] = objective_function([_x0, _x1])

fig = plt.figure(figsize=(10,4))
axes = fig.subplots(nrows=1, ncols=2)

# Plot the landscape
ax = axes[0]
cs = ax.contourf(x0v, x1v, y, levels=30)
hist_x_initial_design = hist_x[is_intial_design]
hist_x = hist_x[~is_intial_design]
ax.scatter(hist_x_initial_design[:, 0], hist_x_initial_design[:, 1], marker="o", color="white", label="initial design")
ax.scatter(hist_x[:, 0], hist_x[:, 1], marker="x", color="white", label="BO")
ax.scatter(inc_x[0], inc_x[1], marker="*", color="black", s=200, label="incumbent")
ax.set_xlabel("x0")
ax.set_ylabel("x1")
ax.legend(labelcolor="linecolor", facecolor="grey")
ax.set_aspect('equal', 'box') # Make scale of x0 and x1 the same and auto-adjust
ax.set_title("Landscape")
cbar = fig.colorbar(cs)
fig.set_tight_layout(True)

# Plot the incumbent cost trajectory
ax = axes[1]
inc_cost = np.minimum.accumulate(hist_y)
ax.plot(inc_cost, lw=2, color="forestgreen")
ax.set_title("Incumbent Cost Trajectory")
ax.set_xlabel("Number of Trials")
ax.set_ylabel("Objective Function Value")
plt.show()

