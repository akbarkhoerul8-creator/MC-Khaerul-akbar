import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Sembunyikan log TensorFlow

import tensorflow as tf
from tensorflow.keras import layers
from rich import print  # biar output berwarna

# ==============================
# 🚀 MULAI PROGRAM
# ==============================
print("[bold green]🚀 Membuat model Deep Q-Network...[/bold green]")

# Bangun model DQN
model = tf.keras.Sequential([
    layers.Dense(24, activation='relu', input_shape=(4,)),
    layers.Dense(24, activation='relu'),
    layers.Dense(2, activation='linear')  # 2 action
])

# Compile model
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.Huber()
)

# ==============================
# 📊 TAMPILKAN ARSITEKTUR MODEL
# ==============================
print("\n[bold cyan]📊 Struktur Model:[/bold cyan]")
model.summary()

# ==============================
# 🧪 TEST PREDIKSI (DUMMY INPUT)
# ==============================
import numpy as np

dummy_input = np.random.rand(1, 4)
q_values = model.predict(dummy_input)

print("\n[bold yellow]🧪 Contoh Input:[/bold yellow]", dummy_input)
print("[bold magenta]🎯 Q-Values Output:[/bold magenta]", q_values)

# ==============================
# ✅ SELESAI
# ==============================
print("\n[bold green]✅ Model berhasil dibuat dan diuji![/bold green]")