import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import scipy.sparse.linalg
from sklearn.linear_model import Lasso


# Loading the Urban hyperspectral dataset

# Load hyperspectral image data
data = loadmat("Urban_R162.mat")
max_val = float(np.asarray(data["maxValue"]).squeeze())

# Normalize reflectance matrix Y (bands x pixels)
Y = np.asarray(data["Y"], dtype=float) / max_val
print("Y shape:", Y.shape)

# Image dimensions
n_bands, _ = Y.shape
nb_row = int(np.asarray(data["nRow"]).squeeze())
nb_col = int(np.asarray(data["nCol"]).squeeze())
print(f"Image size = {nb_row} x {nb_col}")

# Load ground-truth endmembers matrix X (bands x endmembers)
ground_truth = loadmat("end4_groundTruth.mat")
X = np.asarray(ground_truth["M"], dtype=float)
_, p = X.shape
endmember_names = ["Asphalt", "Grass", "Tree", "Roof"]
print("Number of endmembers p =", p)

# Filtered wavelengths (nm) after removing noisy/water-absorption bands
wavelengths = np.arange(410, 2501, 10)
removed = (
    list(range(1, 5))
    + [76, 87]
    + list(range(101, 112))
    + list(range(136, 154))
    + list(range(198, 211))
)
wavelengths = np.delete(wavelengths, np.array(removed) - 1)
n = len(wavelengths)
print("Number of bands n =", n)


# Image display (True Color RGB)

# Reshape flat matrix Y into a 3D hyperspectral cube (rows, cols, bands)
image = Y.reshape(n, nb_row, nb_col, order="F").transpose(1, 2, 0)

# Find band indices closest to Red (650 nm), Green (550 nm), and Blue (450 nm)
R = np.argmin(np.abs(wavelengths - 650))
G = np.argmin(np.abs(wavelengths - 550))
B = np.argmin(np.abs(wavelengths - 450))


def enhance_contrast(img_cube, gamma=0.5):
    """Apply 2%-98% percentile contrast stretching and gamma correction per channel."""
    p2 = np.percentile(img_cube, 2, axis=(0, 1))
    p98 = np.percentile(img_cube, 98, axis=(0, 1))
    stretched = np.clip((img_cube - p2) / (p98 - p2), 0, 1)
    return stretched ** gamma


# Build and enhance True Color RGB composite
rgb = np.stack([image[:, :, R], image[:, :, G], image[:, :, B]], axis=2)
rgb = enhance_contrast(rgb, gamma=0.5)

# Plot image
plt.figure(figsize=(7, 7))
plt.imshow(rgb)
plt.axis("off")
plt.title("Urban Hyperspectral Image (RGB)")
plt.show()

# plt.figure(2)
# for i in range(100, 116):
#     plt.plot(wavelengths, Y[:, i])

# plt.figure(3)
# for i in range(4):
#     plt.plot(wavelengths, X[:, i])



# Functions


def ols(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)  # (XᵀX)⁻¹Xᵀy, no intercept

def rel_error(y, y_hat):
    return np.sum((y - y_hat) ** 2) / np.sum(y ** 2)  # ||y - ŷ||² / ||y||²

def lasso(X, y, lam):
    model = Lasso(alpha=lam / 2, fit_intercept=False, max_iter=100_000)
    model.fit(X, y)
    return model.coef_

colors = ["C0", "C1", "C2", "C3"]



# Q1-Q2 - a few pixels: abundances + observed vs reconstructed spectrum


for i in range(1000, 1008):
    y = Y[:, i]
    beta_ols = ols(X, y)
    y_hat = X @ beta_ols
    print(f"Pixel {i}: abundances = {dict(zip(endmember_names, np.round(beta_ols, 3)))}"
          f"   sum = {beta_ols.sum():.3f}   error = {rel_error(y, y_hat):.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(endmember_names, beta_ols, color=colors)
    ax1.axhline(0, color="k", linewidth=0.8)
    ax1.set_ylabel("abundance")
    ax1.set_title(f"OLS abundances, pixel {i}")

    ax2.plot(wavelengths, y, label="observed $y_i$")
    ax2.plot(wavelengths, y_hat, "--", label="reconstructed $\\hat y_i$")
    ax2.set_xlabel("wavelength (nm)")
    ax2.set_ylabel("reflectance")
    ax2.set_title(f"Spectra, pixel {i}")
    ax2.legend()
    fig.tight_layout()



# Q3 - check the constraints on ALL pixels


B_ols = np.linalg.solve(X.T @ X, X.T @ Y)
sums = B_ols.sum(axis=0)
has_neg = (B_ols < 0).any(axis=0)

print(f"\nPixels with at least one negative abundance: {100 * has_neg.mean():.1f} %")
print(f"Pixels with sum within 0.05 of 1: {100 * (np.abs(sums - 1) < 0.05).mean():.1f} %")
print(f"Sum of abundances: min = {sums.min():.3f}, mean = {sums.mean():.3f}, max = {sums.max():.3f}")
for j, name in enumerate(endmember_names):
    print(f"{name:8s}: min = {B_ols[j].min():.3f}, max = {B_ols[j].max():.3f}")

print("negative reconstructed values:", np.sum(X @ B_ols < 0))
plt.figure()
plt.hist(sums, bins=100)
plt.axvline(1, color="r", label="sum = 1")
plt.xlabel("sum of OLS abundances")
plt.ylabel("number of pixels")
plt.legend()


# Q4 - abundance maps (one image per endmember)


fig, axes = plt.subplots(2, 2, figsize=(10, 10))
for j, ax in enumerate(axes.flat):
    ab_map = B_ols[j].reshape(nb_row, nb_col, order="F")
    im = ax.imshow(ab_map, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"{endmember_names[j]} (OLS)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()

plt.figure(figsize=(6, 6))
plt.imshow(rgb)
plt.axis("off")
plt.title("Urban (RGB)")



# Q5 - LASSO on one pixel, effect of λ

i = 1000
y = Y[:, i]
n_bands = len(y)

lam_max = 2 * np.max(np.abs(X.T @ y)) / n_bands
lambdas = lam_max * np.logspace(-4, 0, 40)

betas = np.array([lasso(X, y, lam) for lam in lambdas])

print("\nOLS  :", np.round(ols(X, y), 3))
for lam in lambdas[::8]:
    b = lasso(X, y, lam)
    print(f"λ = {lam:.2e}  abundances = {np.round(b, 3)}  "
          f"nonzero = {np.sum(b != 0)}  sum = {b.sum():.3f}  error = {rel_error(y, X @ b):.4f}")

print(dict(zip(endmember_names, np.round(np.linalg.norm(X, axis=0), 2))))  # "size" of each endmember spectrum

plt.figure()
for j in range(4):
    plt.semilogx(lambdas, betas[:, j], color=colors[j], label=endmember_names[j])  # path of each abundance
plt.axhline(0, color="k", linewidth=0.8)
plt.xlabel("λ (log scale)")
plt.ylabel("abundance")
plt.title(f"LASSO abundances vs λ, pixel {i}")
plt.legend()



# Q6 - OLS vs LASSO on several pixels

pixels = [1000, 1003, 20000, 50000, 80000]
lam_list = [1e-4, 1e-3, 1e-2, 5e-2]

for i in pixels:
    y = Y[:, i]
    b = ols(X, y)
    print(f"\nPixel {i}")
    print(f"  OLS          {np.round(b, 3)}  nonzero = 4  sum = {b.sum():.3f}  error = {rel_error(y, X @ b):.4f}")
    for lam in lam_list:
        b = lasso(X, y, lam)
        print(f"  LASSO {lam:.0e}  {np.round(b, 3)}  nonzero = {np.sum(b != 0)}  "
              f"sum = {b.sum():.3f}  error = {rel_error(y, X @ b):.4f}")

# General trend over many pixels
rng = np.random.default_rng(0)
sample = rng.choice(Y.shape[1], 300, replace=False)
lam_grid = np.logspace(-5, -0.5, 20)

mean_nonzero, mean_error = [], []
for lam in lam_grid:
    nz, err = [], []
    for i in sample:
        y = Y[:, i]
        b = lasso(X, y, lam)
        nz.append(np.sum(b != 0))
        err.append(rel_error(y, X @ b))
    mean_nonzero.append(np.mean(nz))
    mean_error.append(np.mean(err))

ols_err = np.mean([rel_error(Y[:, i], X @ ols(X, Y[:, i])) for i in sample])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.semilogx(lam_grid, mean_nonzero, "o-")
ax1.set_xlabel("λ (log scale)")
ax1.set_ylabel("mean number of non-zero abundances")
ax1.set_title("Sparsity vs λ (300 pixels)")

ax2.loglog(lam_grid, mean_error, "o-", label="LASSO")
ax2.axhline(ols_err, color="k", linestyle="--", label="OLS")  # OLS = lowest possible error
ax2.set_xlabel("λ (log scale)")
ax2.set_ylabel("mean relative error")
ax2.set_title("Reconstruction error vs λ (300 pixels)")
ax2.legend()
fig.tight_layout()


# Q7

# Q7 - LASSO abundance maps

# Choose lambda
lam = 1e-2

# Compute LASSO abundances for all pixels
B_lasso = np.zeros((p, Y.shape[1]))

for i in range(Y.shape[1]):
    B_lasso[:, i] = lasso(X, Y[:, i], lam)

fig, axes = plt.subplots(2, 2, figsize=(10, 10))

for j, ax in enumerate(axes.flat):
    ab_map = B_lasso[j, :].reshape(nb_row, nb_col, order="F")

    im = ax.imshow(ab_map, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"{endmember_names[j]} (LASSO)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)

fig.tight_layout()

plt.show()