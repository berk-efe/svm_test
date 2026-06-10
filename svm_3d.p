import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
X = cancer.data
# classes returned;
# WDBC-malignant
# WDBC-benign
y = cancer.target

# 3d figure
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# use first three features/columns for scatter plot
scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap='coolwarm', edgecolor='k', s=50)

# use the actual labels
ax.set_xlabel(cancer.feature_names[0])
ax.set_ylabel(cancer.feature_names[1])
ax.set_zlabel(cancer.feature_names[2])
ax.set_title("3D Visualization of First 3 Features")

handles, _ = scatter.legend_elements()
ax.legend(handles, cancer.target_names, title="Diagnosis")

plt.show()
