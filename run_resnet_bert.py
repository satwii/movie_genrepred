# -*- coding: utf-8 -*-
"""
ResNet50 + DistilBERT Multimodal Movie Genre Prediction
Runs on GPU with 5-Fold Cross Validation
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import os
import pickle
import tensorflow as tf
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
from tensorflow.keras import layers, models, Input, optimizers, callbacks, backend as K
from transformers import DistilBertTokenizer, TFDistilBertModel
import gc

# ===== GPU SETUP =====
print("=" * 60)
print("GPU CHECK")
print("=" * 60)
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {gpus}")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[OK] Using GPU: {gpus[0].name}")
    except RuntimeError as e:
        print(f"GPU setup error: {e}")
else:
    print("[WARNING] No GPU found, running on CPU (will be slow)")
print("=" * 60)

# --- CONFIGURATION ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data_merged", "training_data")
CSV_PATH = os.path.join(os.path.dirname(__file__), "data_merged", "movies_final_aligned.csv")
RESULTS_FILE = os.path.join(os.path.dirname(__file__), "data_merged", "results_resnet_bert_gpu.csv")
BATCH_SIZE = 16   # Reduced for BERT (Heavy model)
EPOCHS = 6        # BERT learns fast, 6 epochs is usually enough
FOLDS = 5         # Reduced to 5 to save time (BERT is slow)
MAX_LEN = 128     # DistilBERT limit for speed

# 1. Load Data (Images & Labels only)
print("\nLoading data...")
X_images = np.load(os.path.join(DATA_DIR, 'X_images.npy'))
y = np.load(os.path.join(DATA_DIR, 'y_labels.npy'))

# Load Raw Text for BERT (We need raw strings, not the old tokenized numbers)
df = pd.read_csv(CSV_PATH)
raw_texts = (df['title'].fillna('') + " " + df['overview'].fillna('')).astype(str).tolist()

# 2. Prepare BERT Tokenizer
print("Tokenizing for BERT...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

# Tokenize all texts at once
encodings = tokenizer(
    raw_texts,
    truncation=True,
    padding='max_length',
    max_length=MAX_LEN,
    return_tensors='tf'
)
input_ids = encodings['input_ids'].numpy()
attention_masks = encodings['attention_mask'].numpy()

print(f"Data Ready. Images: {X_images.shape}, Labels: {y.shape}, Tokens: {input_ids.shape}")

# 3. Asymmetric Loss (Reuse your winning loss)
def asymmetric_loss(gamma_neg=4, gamma_pos=1, clip=0.05, disable_torch_grad_focal_loss=True):
    def loss_impl(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, K.epsilon(), 1 - K.epsilon())
        x_sigmoid = y_pred
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid
        if clip is not None and clip > 0:
            xs_neg = tf.where(xs_neg + clip > 1, tf.ones_like(xs_neg), xs_neg)
        los_pos = y_true * K.log(xs_pos)
        los_neg = (1 - y_true) * K.log(xs_neg)
        loss = -1 * (los_pos + los_neg)
        pt0 = xs_pos * y_true
        pt1 = xs_neg * (1 - y_true)
        pt = pt0 + pt1
        one_sided_gamma = gamma_pos * y_true + gamma_neg * (1 - y_true)
        one_sided_w = K.pow(1 - pt, one_sided_gamma)
        return K.sum(one_sided_w * loss)
    return loss_impl

class BERTWrapper(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bert = TFDistilBertModel.from_pretrained('distilbert-base-uncased')
        self.bert.trainable = False # Freeze BERT

    def call(self, inputs):
        input_ids = inputs[0]
        attention_mask = inputs[1]
        
        # Call BERT with explicit keyword arguments
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Return the last hidden state (the actual features)
        return outputs.last_hidden_state

    def get_config(self):
        return super().get_config()


# 4. Multimodal Model: ResNet50 + DistilBERT
def create_bert_model():
    # --- Image Branch (ResNet) ---
    img_input = Input(shape=(128, 128, 3), name='img_input')
    cnn_layer = tf.keras.applications.ResNet50V2(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
    cnn_layer.trainable = False 
    x = cnn_layer(img_input)
    x = layers.GlobalAveragePooling2D()(x)
    img_features = layers.Dense(128, activation='relu')(x)

    # --- Text Branch (DistilBERT) ---
    input_ids_input = Input(shape=(MAX_LEN,), dtype=tf.int32, name='input_ids')
    attention_mask_input = Input(shape=(MAX_LEN,), dtype=tf.int32, name='attention_mask')
    
    # USE THE CUSTOM WRAPPER HERE
    bert_layer = BERTWrapper()
    last_hidden_state = bert_layer([input_ids_input, attention_mask_input])
    
    # Take the [CLS] token (first token of every sequence)
    cls_token = last_hidden_state[:, 0, :] 
    text_features = layers.Dense(128, activation='relu')(cls_token)

    # --- Fusion ---
    combined = layers.concatenate([img_features, text_features])
    z = layers.Dense(128, activation='relu')(combined)
    z = layers.Dropout(0.5)(z)
    output = layers.Dense(20, activation='sigmoid')(z)

    model = models.Model(inputs=[img_input, input_ids_input, attention_mask_input], outputs=output)
    
    opt = optimizers.Adam(learning_rate=2e-5) 
    model.compile(optimizer=opt, loss=asymmetric_loss(), metrics=['binary_accuracy'])
    return model

# 5. Run Cross-Validation
kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
print(f"\n>> Starting ResNet + DistilBERT Experiment...")

fold_results = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_images)):
    print(f"\nFold {fold+1}/{FOLDS} (BERT is slower, please wait...):")
    
    # Split Data
    train_inputs = [X_images[train_idx], input_ids[train_idx], attention_masks[train_idx]]
    val_inputs =   [X_images[val_idx],   input_ids[val_idx],   attention_masks[val_idx]]
    y_train, y_val = y[train_idx], y[val_idx]
    
    model = create_bert_model()
    
    model.fit(
        train_inputs, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(val_inputs, y_val),
        verbose=1 # Show progress bar
    )
    
    # Evaluate
    y_pred_probs = model.predict(val_inputs, verbose=0)
    
    # Threshold Tuning
    best_f1 = 0
    best_thresh = 0.5
    for t in np.arange(0.2, 0.7, 0.05):
        y_pred_temp = (y_pred_probs > t).astype(int)
        score = f1_score(y_val, y_pred_temp, average='micro')
        if score > best_f1: best_f1 = score; best_thresh = t
            
    print(f"  > Optimized F1: {best_f1:.4f} (Thresh: {best_thresh:.2f})")
    fold_results.append({'Fold': fold+1, 'Optimized_F1': best_f1, 'Best_Threshold': best_thresh})
    
    tf.keras.backend.clear_session()
    del model
    gc.collect()

# Save
results_df = pd.DataFrame(fold_results)
avg_f1 = results_df['Optimized_F1'].mean()
print(f"\n{'='*60}")
print(f">> ResNet+BERT Average F1: {avg_f1:.4f}")
print(f"{'='*60}")
print(f"\nPer-fold results:")
print(results_df.to_string(index=False))
results_df.to_csv(RESULTS_FILE, index=False)
print(f"\nResults saved to {RESULTS_FILE}")
