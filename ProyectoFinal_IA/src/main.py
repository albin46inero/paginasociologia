"""
PROYECTO FINAL IA - SISTEMA DE RECOMENDACIÓN SIMPLIFICADO
Ejecutar: python src/main.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🎬 PROYECTO FINAL - SISTEMA DE RECOMENDACIÓN")
print("="*60)

# ========== 1. CREAR DATASET SIMULADO (NO NECESITA INTERNET) ==========
print("\n1️⃣ CREANDO DATASET SIMULADO...")

# Crear datos de ejemplo
np.random.seed(42)
n_users = 100
n_movies = 50
n_ratings = 2000

# Generar ratings aleatorios
user_ids = np.random.randint(1, n_users+1, n_ratings)
movie_ids = np.random.randint(1, n_movies+1, n_ratings)
ratings = np.random.randint(1, 6, n_ratings)  # Ratings 1-5

# Crear DataFrame
ratings_df = pd.DataFrame({
    'user_id': user_ids,
    'movie_id': movie_ids,
    'rating': ratings
})

# Crear información de películas
movies = []
for i in range(1, n_movies+1):
    movies.append({
        'movie_id': i,
        'title': f'Película {i}',
        'genre': np.random.choice(['Acción', 'Comedia', 'Drama', 'Ciencia Ficción'])
    })
movies_df = pd.DataFrame(movies)

print(f"✅ Dataset creado:")
print(f"   Ratings: {ratings_df.shape[0]} calificaciones")
print(f"   Usuarios: {n_users}")
print(f"   Películas: {n_movies}")

# ========== 2. PREPARAR DATOS ==========
print("\n2️⃣ PREPARANDO DATOS PARA EL MODELO...")

# Codificar usuarios y películas
user_encoder = LabelEncoder()
movie_encoder = LabelEncoder()

ratings_df['user_encoded'] = user_encoder.fit_transform(ratings_df['user_id'])
ratings_df['movie_encoded'] = movie_encoder.fit_transform(ratings_df['movie_id'])

# Normalizar ratings (1-5 a 0-1)
ratings_df['rating_norm'] = (ratings_df['rating'] - 1) / 4

# Crear X e y
X = ratings_df[['user_encoded', 'movie_encoded']].values
y = ratings_df['rating_norm'].values

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✅ Datos preparados:")
print(f"   Entrenamiento: {X_train.shape[0]} muestras")
print(f"   Prueba: {X_test.shape[0]} muestras")

# ========== 3. CONSTRUIR MODELO DE RED NEURONAL ==========
print("\n3️⃣ CONSTRUYENDO RED NEURONAL...")

# Parámetros
n_users_encoded = len(user_encoder.classes_)
n_movies_encoded = len(movie_encoder.classes_)

# Arquitectura del modelo
user_input = keras.Input(shape=(1,), name='user_input')
movie_input = keras.Input(shape=(1,), name='movie_input')

# Embeddings
user_embedding = layers.Embedding(n_users_encoded, 32)(user_input)
user_embedding = layers.Flatten()(user_embedding)

movie_embedding = layers.Embedding(n_movies_encoded, 32)(movie_input)
movie_embedding = layers.Flatten()(movie_embedding)

# Concatenar
concat = layers.Concatenate()([user_embedding, movie_embedding])

# Capas densas
x = layers.Dense(64, activation='relu')(concat)
x = layers.Dropout(0.3)(x)
x = layers.Dense(32, activation='relu')(x)
x = layers.Dense(16, activation='relu')(x)

# Salida
output = layers.Dense(1, activation='sigmoid')(x)

# Crear modelo
model = keras.Model(inputs=[user_input, movie_input], outputs=output)

# Compilar
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

print("✅ Modelo construido:")
model.summary()

# ========== 4. ENTRENAR MODELO ==========
print("\n4️⃣ ENTRENANDO MODELO...")

# Separar inputs para entrenamiento
user_train = X_train[:, 0]
movie_train = X_train[:, 1]
user_test = X_test[:, 0]
movie_test = X_test[:, 1]

# Entrenar
history = model.fit(
    x=[user_train, movie_train],
    y=y_train,
    validation_data=([user_test, movie_test], y_test),
    epochs=10,
    batch_size=32,
    verbose=1
)

print("✅ Modelo entrenado")

# ========== 5. EVALUAR MODELO ==========
print("\n5️⃣ EVALUANDO MODELO...")

# Predecir
y_pred = model.predict([user_test, movie_test], verbose=0).flatten()

# Calcular métricas
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Desnormalizar predicciones
y_pred_original = y_pred * 4 + 1
y_test_original = y_test * 4 + 1

mse = mean_squared_error(y_test_original, y_pred_original)
mae = mean_absolute_error(y_test_original, y_pred_original)

print(f"📊 RESULTADOS:")
print(f"   Error Cuadrático Medio (MSE): {mse:.4f}")
print(f"   Error Absoluto Medio (MAE): {mae:.4f}")

# ========== 6. HACER RECOMENDACIONES ==========
print("\n6️⃣ GENERANDO RECOMENDACIONES...")

# Función para recomendar
def recomendar_para_usuario(user_id, top_n=5):
    """Genera recomendaciones para un usuario"""
    
    try:
        user_idx = user_encoder.transform([user_id])[0]
    except:
        print(f"Usuario {user_id} no encontrado")
        return None
    
    # Películas ya vistas por el usuario
    peliculas_vistas = ratings_df[ratings_df['user_id'] == user_id]['movie_id'].unique()
    
    # Predecir para todas las películas no vistas
    recomendaciones = []
    for movie_id in range(1, n_movies+1):
        if movie_id not in peliculas_vistas:
            try:
                movie_idx = movie_encoder.transform([movie_id])[0]
                
                # Predecir rating
                pred_norm = model.predict(
                    [[user_idx], [movie_idx]],
                    verbose=0
                )[0][0]
                
                # Convertir a rating 1-5
                pred_rating = pred_norm * 4 + 1
                
                # Obtener título
                titulo = movies_df[movies_df['movie_id'] == movie_id]['title'].values[0]
                
                recomendaciones.append({
                    'pelicula_id': movie_id,
                    'titulo': titulo,
                    'rating_estimado': pred_rating
                })
            except:
                continue
    
    # Ordenar por rating estimado
    recomendaciones.sort(key=lambda x: x['rating_estimado'], reverse=True)
    
    return recomendaciones[:top_n]

# Ejemplo: Recomendaciones para usuario 1
print("\n🎯 RECOMENDACIONES PARA USUARIO 1:")
print("-" * 50)

recomendaciones = recomendar_para_usuario(1, 5)

if recomendaciones:
    for i, rec in enumerate(recomendaciones, 1):
        print(f"{i}. {rec['titulo']}")
        print(f"   Rating estimado: {rec['rating_estimado']:.2f}/5")
        print()

# ========== 7. VISUALIZACIONES ==========
print("\n7️⃣ CREANDO GRÁFICOS...")

# Crear carpeta para resultados
os.makedirs('results', exist_ok=True)

# Gráfico 1: Historial de entrenamiento
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Pérdida durante Entrenamiento')
plt.xlabel('Época')
plt.ylabel('Pérdida (MSE)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Entrenamiento')
plt.plot(history.history['val_mae'], label='Validación')
plt.title('MAE durante Entrenamiento')
plt.xlabel('Época')
plt.ylabel('MAE')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/entrenamiento.png', dpi=100)
print("✅ Gráfico guardado: results/entrenamiento.png")

# Gráfico 2: Distribución de ratings
plt.figure(figsize=(8, 4))
plt.hist(ratings_df['rating'], bins=5, edgecolor='black', alpha=0.7)
plt.title('Distribución de Ratings en el Dataset')
plt.xlabel('Rating (1-5)')
plt.ylabel('Frecuencia')
plt.grid(True, alpha=0.3)
plt.savefig('results/distribucion_ratings.png', dpi=100)
print("✅ Gráfico guardado: results/distribucion_ratings.png")

# Gráfico 3: Predicciones vs Reales
plt.figure(figsize=(6, 6))
plt.scatter(y_test_original[:100], y_pred_original[:100], alpha=0.5)
plt.plot([1, 5], [1, 5], 'r--', alpha=0.5)
plt.xlabel('Rating Real')
plt.ylabel('Rating Predicho')
plt.title('Predicciones vs Valores Reales')
plt.grid(True, alpha=0.3)
plt.savefig('results/predicciones_vs_reales.png', dpi=100)
print("✅ Gráfico guardado: results/predicciones_vs_reales.png")

# Mostrar gráficos
plt.show()

# ========== 8. GUARDAR MODELO ==========
print("\n8️⃣ GUARDANDO MODELO...")

# Crear carpeta para modelos
os.makedirs('models', exist_ok=True)

# Guardar modelo
model.save('models/modelo_recomendacion.h5')
print("✅ Modelo guardado: models/modelo_recomendacion.h5")

# Guardar encoders
import pickle
with open('models/encoders.pkl', 'wb') as f:
    pickle.dump({
        'user_encoder': user_encoder,
        'movie_encoder': movie_encoder
    }, f)
print("✅ Encoders guardados: models/encoders.pkl")

# ========== 9. RESUMEN FINAL ==========
print("\n" + "="*60)
print("🎉 ¡PROYECTO COMPLETADO EXITOSAMENTE!")
print("="*60)

print("\n📁 ARCHIVOS GENERADOS:")
print("   • models/modelo_recomendacion.h5")
print("   • models/encoders.pkl")
print("   • results/entrenamiento.png")
print("   • results/distribucion_ratings.png")
print("   • results/predicciones_vs_reales.png")

print("\n📊 RESULTADOS DEL MODELO:")
print(f"   • Error MSE: {mse:.4f}")
print(f"   • Error MAE: {mae:.4f}")

print("\n🚀 PARA VOLVER A EJECUTAR:")
print("   python src/main.py")

print("\n✨ Proyecto listo para presentar en el examen final!")
