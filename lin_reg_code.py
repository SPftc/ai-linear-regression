import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

csv_path = "CO2_Emissions_Canada.csv"
df = pd.read_csv(csv_path)

df = df[["Engine Size(L)", "Cylinders", "CO2 Emissions(g/km)"]].dropna()
if len(df) > 1500:
    df = df.sample(1500, random_state=42).reset_index(drop=True)

x1 = df[["Engine Size(L)", "Cylinders"]].values.astype(float)
y = df["CO2 Emissions(g/km)"].values.astype(float)
m = len(y)

mu = x1.mean(axis=0)
s = x1.std(axis=0, ddof=0)
x2 = (x1 - mu) / s
x = np.hstack([np.ones((m, 1)), x2])

def compute_cost(x, y, theta):
    m = len(y)
    errors = x.dot(theta) - y
    return (1 / (2 * m)) * np.sum(errors ** 2)

def gradient_descent(x, y, theta, alpha, epochs):
    m = len(y)
    pastJ = []
    pasttheta = []
    for i in range(epochs):
        preds = x.dot(theta)
        error = preds - y
        grad = (1 / m) * x.T.dot(error)
        theta = theta - alpha * grad
        J = compute_cost(x, y, theta)
        pastJ.append(J)
        pasttheta.append(theta.copy())
    return theta, np.array(pastJ), np.array(pasttheta)
theta1 = np.zeros(x.shape[1])
alpha = 0.01
epochs = 1500
print("initial theta:", theta1)
print("learning rate:", alpha)
print("epochs:", epochs)
print("starting cost:", compute_cost(x, y, theta1))
theta2, pastJ, pasttheta = gradient_descent(x, y, theta1, alpha, epochs)
print("final theta:", theta2)
print("final cost:", pastJ[-1])
print("epochs run:", len(pastJ))

plt.plot(range(1, len(pastJ) + 1), pastJ)
plt.xlabel("epoch")
plt.ylabel("cost j")
plt.title("cost over epochs")
plt.show()
y_pred = x.dot(theta2)
plt.scatter(y, y_pred, alpha=0.6)
plt.xlabel("actual co2")
plt.ylabel("predicted co2")
plt.title("actual vs predicted co2")
plt.show()

eng = np.linspace(x1[:, 0].min(), x1[:, 0].max(), 30)
cylinder = np.linspace(x1[:, 1].min(), x1[:, 1].max(), 30)
e1, c1 = np.meshgrid(eng, cylinder)

grid_orig = np.column_stack([e1.ravel(), c1.ravel()])
grid_std = (grid_orig - mu) / s
grid_X = np.hstack([np.ones((grid_std.shape[0], 1)), grid_std])

def plot_surface(theta, title):
    preds = grid_X.dot(theta).reshape(e1.shape)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(e1, c1, preds, cmap="viridis")
    ax.set_xlabel("engine size (l)")
    ax.set_ylabel("cylinders")
    ax.set_zlabel("predicted co2")
    ax.set_title(title)
    plt.show()

plot_surface(theta1, "hypothesis function for initial")
plot_surface(theta2, "hypothesis function for final")
