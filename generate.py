from tensorflow.keras.models import load_model
model = load_model("best_model_bi_lstm.h5")
print("Model output shape:", model.output_shape)
