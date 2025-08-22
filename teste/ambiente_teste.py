import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib  # Importar matplotlib diretamente
import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

print("Versões instaladas:")
print(f"Numpy: {np.__version__}")
print(f"Pandas: {pd.__version__}")
print(f"Matplotlib: {matplotlib.__version__}")
print(f"TensorFlow: {tf.__version__}")

arr = np.array([1, 2, 3])
df = pd.DataFrame({'coluna': arr})
plt.figure(figsize=(6, 4))
plt.plot(arr)
plt.close()  

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

print("\nTeste de ML concluído com sucesso!")