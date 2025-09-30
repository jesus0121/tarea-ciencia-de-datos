import io
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

# --- Configuración de la página ---
st.set_page_config(page_title="Clasificador CIFAR-10", page_icon="🤖", layout="centered")

st.title("Clasificador de imágenes 🤖")
st.write("Sube una imagen y el modelo `modelotarea.keras` predecirá su clase.")

# --- Clases en español ---
CLASS_NAMES = ['avión', 'automóvil', 'pájaro', 'gato', 'ciervo',
               'perro', 'rana', 'caballo', 'barco', 'camión o bus']

# --- Cargar modelo con caché (se carga 1 sola vez) ---
@st.cache_resource
def load_model(path="modelotarea.keras"):
    model = tf.keras.models.load_model(path, compile=False)
    return model

# --- Inferir tamaño de entrada del modelo ---
def get_model_input_hw_c(model):
    # Intentar obtener (H, W, C) desde model.input_shape
    ishape = model.input_shape
    # Casos típicos: (None, H, W, C) o (H, W, C)
    if isinstance(ishape, (list, tuple)):
        if len(ishape) == 4:
            _, h, w, c = ishape
        elif len(ishape) == 3:
            h, w, c = ishape
        else:
            # Fallback razonable para CIFAR-10
            h, w, c = 32, 32, 3
    else:
        h, w, c = 32, 32, 3
    # Si canal primero (C, H, W), corregir
    if c is None and h == 3:  # p.ej. (None, 3, 32, 32)
        c, h, w = h, w, c  # no perfecto, pero evitamos crashear
    return int(h or 32), int(w or 32), int(c or 3)

# --- Preprocesamiento ---
def preprocess_image(img: Image.Image, target_size):
    # Asegurar RGB
    img = img.convert("RGB")
    # Redimensionar
    img = img.resize(target_size, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    # (H, W, C) -> (1, H, W, C)
    arr = np.expand_dims(arr, axis=0)
    return arr, img

# --- Cargar modelo ---
try:
    model = load_model("modelotarea.keras")
    input_h, input_w, input_c = get_model_input_hw_c(model)
except Exception as e:
    st.error("No pude cargar `modelotarea.keras`. Asegúrate de que el archivo esté en el mismo directorio que este `app.py`.")
    st.exception(e)
    st.stop()

st.caption(f"Tamaño de entrada detectado: **{input_h}×{input_w}×{input_c}**")

# --- Uploader ---
uploaded = st.file_uploader("Sube una imagen (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        image = Image.open(io.BytesIO(uploaded.read()))
    except Exception as e:
        st.error("No pude abrir la imagen. Intenta con un JPG o PNG válido.")
        st.exception(e)
        st.stop()

    # Mostrar imagen original
    st.subheader("Imagen subida")
    st.image(image, use_column_width=True)

    # Preprocesar
    x, resized_img = preprocess_image(image, (input_w, input_h))

    # Predicción
    try:
        preds = model.predict(x, verbose=0)
        # Asegurar forma (1, num_clases)
        preds = np.asarray(preds)
        if preds.ndim == 1:
            preds = preds[None, :]
        # Convertir a probabilidades por si el modelo devuelve logits
        probs = tf.nn.softmax(preds[0]).numpy()
    except Exception as e:
        st.error("Ocurrió un problema al predecir con el modelo.")
        st.exception(e)
        st.stop()

    # Validar tamaño de salida con CLASS_NAMES
    num_out = probs.shape[-1]
    if num_out != len(CLASS_NAMES):
        st.warning(f"El modelo devuelve {num_out} salidas pero hay {len(CLASS_NAMES)} nombres de clase. Ajusta `CLASS_NAMES` si es necesario.")

    # Top-3
    top3_idx = np.argsort(-probs)[:3]
    st.subheader("Top-3 predicciones")
    for rank, idx in enumerate(top3_idx, start=1):
        cls = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"Clase {idx}"
        st.write(f"**#{rank}** {cls}: {probs[idx]*100:.2f}%")

    # Tabla y gráfico
    df = pd.DataFrame({
        "clase": [CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"Clase {i}" for i in range(num_out)],
        "probabilidad": probs[:num_out]
    }).set_index("clase")

    st.subheader("Probabilidades por clase")
    st.bar_chart(df)

    with st.expander("Ver datos numéricos"):
        st.dataframe(df.style.format({"probabilidad": "{:.4f}"}))

    st.success("¡Predicción completada!")

else:
    st.info("👉 Sube una imagen para realizar la predicción.")
