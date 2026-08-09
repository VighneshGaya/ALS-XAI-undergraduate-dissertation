import streamlit as st
import pymongo
from datetime import datetime
import os
import zipfile
import shap
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras.regularizers import l2
from tensorflow.keras.metrics import AUC
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Conv2D, MaxPooling2D, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model, clone_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.cm as cm
import io
import base64
import sklearn.metrics as metrics
import eli5
from eli5.sklearn import PermutationImportance
import dice_ml
from dice_ml import Dice
from scipy.signal import resample
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_absolute_error, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.model_selection import KFold
import pandas as pd
import json


#pip install numpy==1.26.0 scikit-learn==1.1.3 tensorflow==2.18.0 matplotlib==3.7.1 scipy==1.10.1 eli5 dice-ml omnixai opencv-python pillow scikit-image shap>=0.41.0 streamlit pymongo 

#1. MongoDB Setup
#   - Establish connection to a MongoDB Atlas cluster.
#   - Select the "EMG" database, with "Doctor" and "results" collections.

#2. Utility Functions
#   - extract_zip:
#       * Unpacks an uploaded ZIP file into a temporary directory.
#       * Returns the path and a handle for automatic cleanup.
#   - fig_to_base64:
#       * Takes a Matplotlib figure, saves it to an in-memory buffer as PNG.
#       * Encodes the image bytes as a base64 string for easy embedding.

#3. Data Loading Helpers
#   - load_txt_clean:
#       * Reads a whitespace-delimited .txt file, strips out malformed tokens.
#       * Returns a 2-column NumPy array of floats (e.g. [timestep, voltage]).
#   - load_label_1d:
#       * Builds on load_txt_clean to extract the second column as a 1D label array.

#4. universal_preprocess
#   - Auto-detects file format by extension (.npy, .csv, .txt).
#   - Loads X and y from the appropriate reader (np.load, np.loadtxt, or custom text parser).
#   - Ensures X is a 3D array (samples, timesteps, features). Adds a singleton feature axis if needed.
#   - Resamples each time series to a uniform window length (default 1000 timesteps).
#   - Squeezes y to 1D, trims any sample-count mismatches, and reports final shapes.
#   - Returns (X, y) ready for LSTM+Attention training/validation.

# MongoDB Setup
MONGO_URI = "mongodb+srv://vighneshgaya30:GTTs5cjTswvCGhvT@cluster0.5gogq.mongodb.net/"
client = pymongo.MongoClient(MONGO_URI)
db = client["EMG"]
users_collection = db["Doctor"]
results_collection = db["results"]

# Utility Functions 
def extract_zip(uploaded_file):
    #Extracts a zip file to a temporary directory.
    temp_dir = tempfile.TemporaryDirectory()
    temp_path = temp_dir.name
    with zipfile.ZipFile(uploaded_file, 'r') as z:
        z.extractall(temp_path)
    return temp_path, temp_dir

def fig_to_base64(fig):
    #Convert a matplotlib figure to a base64-encoded PNG.
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches="tight")
    buf.seek(0)
    img_bytes = buf.getvalue()
    base64_str = base64.b64encode(img_bytes).decode('utf-8')
    return base64_str

# LSTM + Attention XAI Functions and Model
def load_txt_clean(file_path, encoding='latin1'):
    with open(file_path, 'r', encoding=encoding, errors='replace') as f:
        lines = f.readlines()
    valid_data = []
    for line in lines:
        line = line.replace('β', '').replace('+í', '+').replace('ì', ' ')
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        row_floats = []
        skip_line = False
        for p in parts:
            try:
                row_floats.append(float(p))
            except ValueError:
                skip_line = True
                break
        if skip_line:
            continue
        row_floats = row_floats[:2]
        valid_data.append(row_floats)
    data = np.array(valid_data)
    return data

def load_label_1d(file_path, encoding='latin1'):
    data = load_txt_clean(file_path, encoding=encoding)
    if data.ndim == 1 or data.shape[1] < 2:
        raise ValueError("Label file must contain at least two columns.")
    return data[:, 1]

def universal_preprocess(X_file, y_file, file_format='auto', desired_window_size=1000):
    if file_format.lower() == 'auto':
        ext_X = os.path.splitext(X_file)[1].lower()
        if ext_X == '.npy':
            file_format = 'npy'
        elif ext_X == '.csv':
            file_format = 'csv'
        elif ext_X == '.txt':
            file_format = 'txt'
        else:
            raise ValueError(f"Unsupported file extension: {ext_X}")
    if file_format == 'npy':
        X = np.load(X_file, allow_pickle=True)
    elif file_format == 'csv':
        X = np.loadtxt(X_file, delimiter=',')
    elif file_format == 'txt':
        X = load_txt_clean(X_file, encoding='latin1')
    else:
        raise ValueError("Unsupported file format for X.")
    if file_format == 'npy':
        y = np.load(y_file, allow_pickle=True)
    elif file_format == 'csv':
        y = np.loadtxt(y_file, delimiter=',')
    elif file_format == 'txt':
        y = load_label_1d(y_file, encoding='latin1')
    else:
        raise ValueError("Unsupported file format for y.")
    st.write("Original X shape:", X.shape)
    if X.ndim == 2:
        X = X[..., np.newaxis]
        st.write("Converted X to 3D shape:", X.shape)
    elif X.ndim != 3:
        raise ValueError("X must be a 2D or 3D array.")
    current_window = X.shape[1]
    if current_window != desired_window_size:
        st.write(f"Resampling from {current_window} to {desired_window_size} timesteps...")
        num_samples, _, num_features = X.shape
        X_resampled = np.empty((num_samples, desired_window_size, num_features), dtype=X.dtype)
        for i in range(num_samples):
            for j in range(num_features):
                X_resampled[i, :, j] = resample(X[i, :, j], desired_window_size)
            if (i+1) % 100 == 0:
                st.write(f"Processed {i+1}/{num_samples} samples.")
        X = X_resampled
        st.write("Resampled X shape:", X.shape)
    else:
        st.write("No resampling needed; X already has desired timesteps.")
    y = np.squeeze(y)
    if y.ndim != 1:
        raise ValueError("Labels y must be a 1D array after squeezing.")
    st.write("Final y shape:", y.shape)
    n_samples = min(X.shape[0], y.shape[0])
    if X.shape[0] != y.shape[0]:
        st.write(f"Warning: Mismatch in sample sizes. Trimming data to {n_samples} samples.")
        X = X[:n_samples]
        y = y[:n_samples]
    st.write("Final data shapes -- X:", X.shape, " y:", y.shape)
    return X, y

class AttentionLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    # input shape = (batch_size, timesteps which is 1000, hidden_size which is 64 same number as the filter applied in the LSTM)
    def build(self, input_shape):
        """
        Build method initializes trainable weights based on input dimensions.
        input shape: (batch_size, 1000 for timesteps, 64 for hidden size)
        """
         # weight matrix to mix features at each time step
        self.W = self.add_weight(name='att_weight',
                                 shape=(input_shape[-1], input_shape[-1]),
                                 initializer='random_normal',
                                 trainable=True)
        # bias added after mixing features
        self.b = self.add_weight(name='att_bias',
                                 shape=(input_shape[1], input_shape[-1]),
                                 initializer='zeros',
                                 trainable=True)
        # vector to turn mixed features into one score per time step
        self.V = self.add_weight(name='att_score',
                                 shape=(input_shape[-1], 1),
                                 initializer='random_normal',
                                 trainable=True)
        super(AttentionLayer, self).build(input_shape)
    def call(self, inputs):
        """
        Compute context vector and attention weights.
        inputs: tensor of shape (batch, 1000, 64)
        returns:
          context_vector: (batch, 64)
          attention_weights: (batch, 1000, 1)
        """
        # mix features and add bias, then use tanh to keep values in range
        score = tf.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        # turn scores into probabilities over time steps
        attention_weights = tf.nn.softmax(tf.tensordot(score, self.V, axes=1), axis=1)
        # use those probabilities to get a weighted sum of inputs
        context_vector = tf.reduce_sum(attention_weights * inputs, axis=1)
        return context_vector, attention_weights

def integrated_gradients(model, x, baseline=None, steps=50):
    """
    Find which parts of x matter most for model output.
    model: returns (prediction, attention) when given x
    x: input data array, shape (batch, timesteps, features)
    baseline: same shape as x, default is all zeros
    steps: number of steps from baseline to x
    """
    if baseline is None:
        baseline = np.zeros_like(x)
    # Convert inputs to float values for TensorFlow
    x_tf = tf.cast(x, tf.float32)
    baseline_tf = tf.cast(baseline, tf.float32)
    batch_size = tf.shape(x_tf)[0]
    # make a list of inputs from baseline to x
    scaled_inputs = []
    for i in range(steps + 1):
        alpha = float(i) / steps
        scaled = baseline_tf + alpha * (x_tf - baseline_tf)
        scaled_inputs.append(scaled)
    scaled_inputs = tf.concat(scaled_inputs, axis=0)
    # record gradients of model output with respect to inputs
    with tf.GradientTape() as tape:
        tape.watch(scaled_inputs)
        preds, _ = model(scaled_inputs)
        outputs = preds[:, 0]
    # Group gradients by step and sample, then take the mean over all steps
    grads = tape.gradient(outputs, scaled_inputs)
    grads_reshaped = tf.reshape(grads, (steps + 1, batch_size, x.shape[1], 1))
    avg_grads = tf.reduce_mean(grads_reshaped, axis=0)
    # multiply average gradient by input change
    integrated_grads = (x_tf - baseline_tf) * avg_grads
    return integrated_grads.numpy()

# The dicewrapper works in the same way as the fusedfeaturewrapper in that the top 10 producing timesteps outputted by the fused IG and 
# ATT are essentially filtered back into a zero 1000 timesteps with only those top 10 appearing and forward passed through the model again and the counterfactual change occurs seeing if there is any major change 
class DiceModelWrapper(tf.keras.Model):
    # Wraps the trained LSTM+Attention model so it can work with partial inputs
    def __init__(self, base_model, window_size, active_idx):
        super().__init__()
        # base_model is the original trained model
        self.base_model = base_model
        # window_size is the number of time steps in each EMG sample which in this case in 1000
        self.window_size = window_size
        # indices of the time steps we keep from the input values
        self.active_idx = np.asarray(active_idx, dtype=np.int32)
    # inputs a batch of short value lists, one list per sample
    def call(self, inputs):   
        def _scatter_one(x):
            # x is one list of values for the active indices
            # create a zero vector of length window size
            blank = tf.zeros((self.window_size,), dtype=x.dtype)
            # put the values from x back into blank at the positions in active idx
            scatter = tf.tensor_scatter_nd_update(
                blank,
                indices=tf.expand_dims(self.active_idx, 1), 
                updates=x                                   
            )
            return scatter  
        # apply the reconstruction to each sample in the batch                                 
        full = tf.map_fn(_scatter_one, inputs) 
        # add a final dimension so it matches the model’s expected input shape              
        full = tf.expand_dims(full, -1)       
        # run the original model on the reconstructed full inputs               
        y_hat, _ = self.base_model(full, training=False)
        return y_hat                                         

# The FusedFeaturesWrapper takes in the LSTM's full 1000 timesteps and the top 10 salient timesteps produced by the FusedIG and Attention layer so the fusedfeaturewrapper wraps the fusedIG 
# and ATt for the top 10 salient timesteps and filters it back to the 1000 timesteps 
# and remove very other timesteps other than this top 10 timestyeps and measures by how much the sigmoid probability output chasnges and it wraps this 2d tensor so that Permutation Importance can work on it
class FusedFeaturesWrapper:
    # base_model: the trained LSTM model that makes predictions
    def __init__(self, base_model, window_size, active_idx):
        # original model
        self.base_model = base_model
        # total number of time steps
        self.window_size = window_size
        # positions of chosen features
        self.active_idx = np.asarray(active_idx, dtype=np.int32)
        # binary classes
        self.classes_ = np.array([0, 1])
        # number of input features used
        self.n_features_in_ = len(active_idx)  
    
    def fit(self, X, y=None):
        # no training needed
        return self  
    
    def predict(self, X):
        # build full-length input filled with zeros
        X_full = np.zeros((X.shape[0], self.window_size))
        # place each feature back at its original position
        for i, idx in enumerate(self.active_idx):
            X_full[:, idx] = X[:, i]
        # reshape to match model input
        X_reshaped = X_full.reshape(-1, self.window_size, 1)
        # get model output
        preds, attn = self.base_model.predict(X_reshaped, verbose=0)
        # return flat array of scores
        return preds.flatten()
    
    def predict_proba(self, X):
         # get direct outputs of model scores
        p = self.predict(X)
        # return two-column array of [prob of 0, prob of 1]
        return np.vstack([1 - p, p]).T
    
    def score(self, X, y):
        # threshold at 0.5 for class labels
        preds = (self.predict(X) >= 0.5).astype(int)
        # compute accuracy
        return accuracy_score(y, preds)

# This function takes the top 10 fused IG ATT timestep shuffles each one across a small subset of the 1000 tiemsteps 
# to measure the drop in AUC when it’s permuted that is have the order and original signal shuffled, then ranks those timesteps by the size of the AUC decrease and returns the original values for this timesteps that is
# the original voltage and timestep position.
# calculate how much each selected timestep matters by shuffling its values and measuring the change in model performance
def calculate_permutation_importance(model, X_test, y_test, top_fused_idx, window_size):
    # turn 3D test data into 2D array (samples x all timesteps)
    X_flat = X_test.reshape(len(X_test), -1)
    # save first sample voltages to report later
    sample_v = X_flat[0] 
    # use at most 100 samples to speed up
    subset_n = min(100, len(X_flat))  
    # pick only the important timesteps from those samples
    X_fused_subset = X_flat[:subset_n, top_fused_idx]
    # match labels for these samples
    y_sub = y_test[:subset_n]
    # make a model that only sees the fused features
    fused_wrapper = FusedFeaturesWrapper(model, window_size, top_fused_idx)
    # compute importance by shuffling each feature 3 times, score by ROC AUC
    perm = PermutationImportance(
        fused_wrapper, random_state=1, n_iter=3,  
        scoring="roc_auc"
    ).fit(X_fused_subset, y_sub)
    # get raw importance scores
    imps = perm.feature_importances_
    # sort features by descending importance
    sorted_indices = np.argsort(-imps)
     # map sorted positions back to original timesteps
    idx_perm = top_fused_idx[sorted_indices]
    # reorder importance values
    imps_ordered = imps[sorted_indices]
    # build a list of info dicts for each timestep
    perm_info = [
        {
            "rank": r + 1,
            "time_step": int(tp),
            "importance": float(imps_ordered[r]),
            "sample_voltage": float(sample_v[tp])
        }
        for r, tp in enumerate(idx_perm)
    ]
    
    return idx_perm, imps_ordered, perm_info

# run_lstm_model: LSTM layer, attention, and integrated gradients 
def run_lstm_model(uploaded_file):
    try:
        # Unzip & load
        dataset_path, temp_dir = extract_zip(uploaded_file)
        X_train_file = os.path.join(dataset_path, "X_train_3d.npy")
        y_train_file = os.path.join(dataset_path, "y_train_1d.npy")
        X_test_file = os.path.join(dataset_path, "X_test_3d.npy")
        y_test_file = os.path.join(dataset_path, "y_test_1d.npy")

       # Preprocess data 
        window_size = 1000                           
        X_train, y_train = universal_preprocess(
                X_train_file, y_train_file,
                file_format="npy",
                desired_window_size=window_size
        )
        X_test,  y_test  = universal_preprocess(
        X_test_file,  y_test_file,
                file_format="npy",
                desired_window_size=window_size
        )
        shuffle_indices = np.random.permutation(X_train.shape[0])
        X_train = X_train[shuffle_indices]
        y_train = y_train[shuffle_indices]

        # Build LSTM + Attention
        # Build the model with the follwoing hyperparameters
        inputs = Input(shape=(window_size, 1))
        lstm_out = LSTM(64, return_sequences=True, name="lstm_layer")(inputs)
        context_vector, attn_weights = AttentionLayer(name="attention_layer")(lstm_out)
        output = Dense(1, activation='sigmoid')(context_vector)
        model = Model(inputs=inputs, outputs=[output, attn_weights])

        # Define a dummy zero loss for the attention output, zero in this implementation
        def zero_loss(y_true, y_pred):
            return tf.zeros_like(y_pred)

        # Compile the model
        model.compile(optimizer=Adam(learning_rate=0.001),
                      loss=['binary_crossentropy', zero_loss],
                      metrics=['accuracy', None])
        model.summary()

        # Train the model using a validation split (80 Testing, 20 Validation)
        dummy_att_train = np.zeros((X_train.shape[0], window_size, 1), dtype=np.float32)
        from tensorflow.keras.callbacks import EarlyStopping
        early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        history = model.fit(
            X_train, [y_train, dummy_att_train],
            epochs=30,         
            batch_size=32,
            validation_split=0.2,  
            verbose=1,
            callbacks=[early_stopping]
        )

        # 5) Save train curves
        # create a plot of the training and validation loss/accuracy
        fig_train = plot_history(history, "LSTM")
        # save the plot into a memory buffer as a PNG image
        buf = io.BytesIO()
        fig_train.savefig(buf, format="png", bbox_inches="tight")
        # move the buffer cursor back to the start
        buf.seek(0)
        # turn the image bytes into a base64 string for easy transport
        fig_train_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        # close the figure to free up memory
        plt.close(fig_train)

        # Evaluate & predict
        # evaluate the model on test data and dummy attention maps
        model.evaluate(X_test,
                    [y_test, np.zeros((len(X_test),window_size,1))],
                    verbose=1)
        # get probability predictions from the model and ignore the attention output
        y_prob, attention_weights = model.predict(X_test, verbose=0)
        # flatten the probability array to shape (n_samples,)
        y_prob = y_prob.flatten()
        # convert probabilities to class labels using 0.4 as the cutoff
        y_pred = (y_prob >= 0.4).astype(int)

        # Performance Metrics
        # calculate how often the predictions match the true labels
        acc = accuracy_score(y_test, y_pred)
        # calculate of the positive predictions, how many were correct
        prec = precision_score(y_test, y_pred)
        # calculate of the actual positives, how many were found
        rec = recall_score(y_test, y_pred)
        # calculate the area under the ROC curve using true labels and predicted probabilities
        auroc = roc_auc_score(y_test, y_prob)
        # calculate the balance between precision and recall
        f1 = f1_score(y_test, y_pred)
        # calculate the average difference between predicted probabilities and true labels
        mae = mean_absolute_error(y_test, y_prob)
        # select the first test example for analysis
        x0 = X_test[0:1]

        # Integrated Gradients & attention weights 
        # get integrated gradients for the sample, then take its first channel
        ig_map = integrated_gradients(model,
                            x0,
                            baseline=np.zeros_like(x0),
                            steps=50)[0, :, 0]        
        # run the model to get prediction and attention scores
        y_pred, att_map = model.predict(x0, verbose=0)
        # make attention scores a 1D array
        att_map = att_map.squeeze()  
        # multiply gradients by attention to get combined scores
        fused_map = ig_map * att_map                            
        # make a new figure and axes for the XAI plot
        fig_xai, ax = plt.subplots(figsize=(10, 4))

        ax.plot(ig_map, color="steelblue",  label="Integrated Gradients")
        ax.plot(att_map, color="darkorange", label="Attention Weights")
        ax.plot(fused_map, marker='o', markersize=3,
                color="forestgreen", label="Fused Attribution (IG × Attention)")

        ax.set_title("XAI: Integrated Gradients, Attention & Fused Attribution")
        ax.set_xlabel("Time Steps")
        ax.set_ylabel("Value")
        ax.legend(loc="upper right")
        ax.axhline(0, color="k", linewidth=0.4)
        plt.tight_layout()
        # encode to base-64 and save image to memory buffer
        buf = io.BytesIO()
        fig_xai.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        xai_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        plt.close(fig_xai)
        
        # Get top indices from fused map for all XAI methods
        top_fused_idx = np.argsort(np.abs(fused_map))[::-1][:10]

        print("Top-10 time-steps by |IG × Att|:")
        for rank, t in enumerate(top_fused_idx, start=1):
            print(f"Rank {rank:2d}: ts = {t:4d} | "
                f"IG = {ig_map[t]:+.4f}, "
                f"Att = {att_map[t]:+.4f}, "
                f"Fused = {fused_map[t]:+.4f}")
        
        # create a model that returns only the prediction scores
        shap_model = Model(inputs=model.input, outputs=model.outputs[0])
        
        # pick 50 random sequences as background examples
        bg_seq = X_train[np.random.choice(len(X_train), 50, replace=False)]
        
        # set up SHAP explainer with the model and background data
        explainer = shap.GradientExplainer(shap_model, bg_seq)
        
        # compute SHAP values for the first test sample
        shap_vals = explainer.shap_values(x0)[0].squeeze()
        
        # focus SHAP on the important time steps
        idx_shap = top_fused_idx
        shap_focused_vals = shap_vals[idx_shap]
        
        # prepare flat version of test data for permutation check
        X_flat = X_test.reshape(len(X_test), -1)
        sample_v = X_flat[0]
        
        # limit to 100 samples and take only the key steps
        subset_n = min(100, len(X_flat))
        X_fused_subset = X_flat[:subset_n, top_fused_idx]
        y_sub = y_test[:subset_n]
        
        # wrap model so it accepts only selected steps
        fused_wrapper = FusedFeaturesWrapper(model, window_size, top_fused_idx)
        # run permutation importance on that small set
        perm = PermutationImportance(
                    fused_wrapper, random_state=1, n_iter=1,
                    scoring="roc_auc"
                    ).fit(X_fused_subset, y_sub)
        
        # get importance scores for each selected step
        imps = perm.feature_importances_
        
        # order the steps by decreasing importance
        idx_perm = top_fused_idx[np.argsort(-imps)]
        imps_ordered = imps[np.argsort(-imps)]
        # build a list of info for each step: rank, step index, importance, and its value
        perm_info = [
            {
                "rank": r + 1,
                "time_step": int(tp),
                "importance": float(imps_ordered[r]),
                "sample_voltage": float(sample_v[tp])
            }
            for r, tp in enumerate(idx_perm)
        ]

        # find what needs to change to flip the model decision on the top steps
        # flatten test data into 2D array of length by window size
        X_flat = X_test.reshape(X_test.shape[0], window_size)
        # make a table of only the important steps plus the true label
        df_dice = pd.DataFrame(
            X_flat[:, top_fused_idx],
            columns=[f"time_{t}" for t in top_fused_idx]
        )
        df_dice["target"] = y_test

        # tell Dice about the data and which features are continuous
        dice_data = dice_ml.Data(
            dataframe=df_dice,
            continuous_features=[f"time_{t}" for t in top_fused_idx],
            outcome_name="target"
        )
        # wrap the trained model so Dice can call it on only the chosen steps
        dice_wrapper = DiceModelWrapper(
            base_model=model,
            window_size=window_size,
            active_idx=top_fused_idx
        )
        # tell Dice to use this wrapper as a classifier
        dice_model = dice_ml.Model(
            model=dice_wrapper,
            backend="TF2",
            model_type="classifier"
        )
        # set up the Dice counterfactual generator
        dice_exp = Dice(dice_data, dice_model, method="random")

        # make one counterfactual for the first sample flipping the true class
        cf = dice_exp.generate_counterfactuals(
            df_dice.iloc[[0]].drop(columns="target"),
            total_CFs=1,
            desired_class=int(1 - y_test[0])
        )

        # get counterfactual voltages for the first sample
        cfv = cf.cf_examples_list[0].final_cfs_df.drop(columns="target").values.flatten()
        # find how much each voltage would need to change
        delta = cfv - df_dice.iloc[0].drop("target").values
        
        # sort the steps by the size of the change needed which is largest first
        sorted_delta_indices = np.argsort(np.abs(delta))[::-1]
        idx_dice = top_fused_idx[sorted_delta_indices]
        
        # build a list of info dicts with step, original and new voltages, and change
        dice_info = []
        for i, t in enumerate(idx_dice):
            dice_info.append({
                "time_step": int(t),
                "original_voltage": float(X_flat[0, t]),
                "counterfactual_voltage": float(cfv[sorted_delta_indices[i]]),
                "change": float(delta[sorted_delta_indices[i]])
            })
        # make lines of text showing the top changes
        dice_lines = ["=== Top 10 Most Significant Feature Changes (Voltage Values) ==="]
        for item in dice_info:
            dice_lines.append(
                f"time_step {item['time_step']}: "
                f"Original Voltage = {item['original_voltage']:+.4f}  "
                f"→  Counterfactual Voltage = {item['counterfactual_voltage']:+.4f} "
                f"(Change = {item['change']:+.4f})"
            )
        dice_counterfactual_text = "\n".join(dice_lines)
        # make lines for permutation importance display
        perm_lines = ["Top 10 important features (time steps) and their voltages "
                    "for sample index 0:"]
        for item in perm_info:
            perm_lines.append(
                f"Rank {item['rank']}: Time Step {item['time_step']} "
                f"=> Voltage = {item['sample_voltage']:+.5f}"
            )
        permutation_text = "\n".join(perm_lines)
        # prepare detailed prediction lines for the first ten samples
        detailed_predictions_lines = []          
        for i in range(10):
            # get integrated gradient scores for sample i
            ig_i = integrated_gradients(
                        model,
                        X_test[i:i+1],
                        baseline=np.zeros_like(X_test[i:i+1]),
                        steps=50)[0, :, 0]          
            # get attention scores for sample i
            y_pred_i, aw_i = model.predict(X_test[i:i+1], verbose=0)
            # multiply to get fused attribution
            fused_i = ig_i * aw_i[0].squeeze()      
            # pick the time step with the largest absolute fused score
            top_ts = int(np.abs(fused_i).argmax())  
             # get the original voltage at that step   
            top_v = float(X_test[i, top_ts, 0])      

            # model output
            # get model probability and true label
            prob = float(y_prob[i])
            true_lab  = int(y_test[i])
             # choose label name based on 0.5 cutoff
            interp_lbl = "ALS (1)" if prob >= 0.5 else "Healthy (0)"
            # add formatted line to list
            detailed_predictions_lines.append(
                f"Sample {i+1:2d}: ts* = {top_ts:>4}, "
                f"Voltage = {top_v:+8.3f}, "
                f"Score = {prob:.3f}  →  {interp_lbl}, "
                f"True = {true_lab}"
            )

        # join into a single text block for Streamlit or your output dict
        detailed_predictions_text = "\n".join(detailed_predictions_lines)

        # helper to print a label and its sorted time-step list
        def show_set(label, arr):
            print(f"{label:8s} :", np.sort(arr))
        # show which time steps each method picked
        show_set("fused", top_fused_idx)
        show_set("shap", idx_shap)
        show_set("perm", idx_perm)
        show_set("dice", idx_dice)
        # check if each method’s set matches the fused set
        print("\nSet equality checks:")
        print("shap vs fused :", set(idx_shap) == set(top_fused_idx))
        print("perm vs fused :", set(idx_perm) == set(top_fused_idx))
        print("dice vs fused :", set(idx_dice) == set(top_fused_idx))



        # package all results into a dictionary for return
        output_dict = {
        "pred_score" : float(y_prob[0]),
        "true_label" : int(y_test[0]),
        "accuracy" : acc,
        "precision" : prec,
        "recall" : rec,
        "auroc" : auroc,
        "f1" : f1,
        "mae" : mae,
        "fig_train" : fig_train_b64,
        "xai" : xai_b64,
        "idx_shap" : idx_shap.tolist(),
        "idx_perm" : idx_perm.tolist(),
        "idx_dice" : idx_dice.tolist(),
        "top_fused_idx": top_fused_idx.tolist(),
        "ig_map" : ig_map.tolist(),
        "att_map" : att_map.tolist(),
        "fused_map" : fused_map.tolist(),
        "permutation_feature_importance" : perm_info,
        "dice_counterfactual" : dice_info,
        "permutation_feature_importance_text" : permutation_text,
        "dice_counterfactual_text" : dice_counterfactual_text,
        "detailed_predictions_text" : detailed_predictions_text,
}
        # return all results, the figure, and the temp folder
        return output_dict, fig_train, temp_dir    


    except Exception as e:
        st.error("Error in run_lstm_model: " + str(e))
        raise


# run_cnn_model
def run_cnn_model(uploaded_file):
    try:
    
        # Loading the dataset
        # unzip the uploaded file
        dataset_path, temp_dir = extract_zip(uploaded_file)  
        # set train and test folders
        train_dir = os.path.join(dataset_path, "Train")
        test_dir  = os.path.join(dataset_path, "Test")
        # image size and batch settings
        img_height = 224
        img_width = 224
        batch_size = 16
        # Set up augmenter for 80%training + 20%validation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            validation_split=0.20,                    
        )

        # training images (80%)
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(img_height, img_width),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=True,
            subset='training',
        )

        # validating images (20%)
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.20      
        )

        val_generator = val_datagen.flow_from_directory(
            train_dir,
            target_size=(img_height, img_width),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False,             
            subset='validation',
        )
        # separate test images
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=(img_height, img_width),
            batch_size=batch_size,
            class_mode='binary',
            shuffle=False
        )

        # define the CNN architecture with the following hyperparameters
        def create_cnn_model(input_shape=(img_height, img_width, 3)):
            inputs = Input(shape=input_shape)
            x = Conv2D(32, (3,3), activation='relu', padding='same', name="conv2d_1")(inputs)
            x = BatchNormalization()(x)
            x = MaxPooling2D((2,2))(x)

            x = Conv2D(64, (3,3), activation='relu', padding='same', name="conv2d_2")(x)
            x = BatchNormalization()(x)
            x = MaxPooling2D((2,2))(x)

            x = Conv2D(128, (3,3), activation='relu', padding='same', name="conv2d_3")(x)
            x = BatchNormalization()(x)
            x = MaxPooling2D((2,2))(x)

            x = Flatten()(x)
            x = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(x)
            x = Dropout(0.4)(x)
            outputs = Dense(1, activation='sigmoid')(x)

            return Model(inputs, outputs)

        model = create_cnn_model(input_shape=(img_height, img_width, 3))
        # build and compile the model
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', AUC(name="auc")]
        )

        model.summary()

        # train with early stopping on validation AUC
        early_stop = EarlyStopping(monitor='val_auc', patience=6, restore_best_weights=True)
        history = model.fit(
            train_generator,
            epochs=30,
            validation_data=val_generator,
            callbacks=[early_stop],
            verbose=1
        )
        # Plot and encode the CNN training history as a base64 PNG
        cnn_fig = plot_history(history, model_name="CNN")
        buf = io.BytesIO()
        cnn_fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        cnn_hist_png = base64.b64encode(buf.getvalue()).decode()
        plt.close(cnn_fig)

        # Run the model on the test data to get loss, accuracy, and AUC
        test_loss, test_acc, test_auc = model.evaluate(test_generator, verbose=0)

        # Get the model's raw prediction probabilities for each test sample
        y_pred_probs = model.predict(test_generator, batch_size=batch_size)

        # Get the true labels from the test generator
        y_true = test_generator.classes
        # Create a mapping from numeric class back to folder name
        idx2label = {v:k for k,v in test_generator.class_indices.items()}

        # Baseline metrics with default 0.5 threshold
        y_pred_05 = (y_pred_probs >= 0.5).astype(int).flatten()
        acc_05  = accuracy_score(y_true, y_pred_05)
        prec_05 = precision_score(y_true, y_pred_05)
        rec_05  = recall_score(y_true, y_pred_05)
        y_pred = y_pred_05

        # Compute confusion matrix and detailed classification report
        cm     = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred,
                                   target_names=[idx2label[0], idx2label[1]],
                                   output_dict=True)
        # Calculate overall metrics again 
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        auroc = roc_auc_score(y_true, y_pred_probs)

        # Build a dictionary of all outputs to return 
        output_dict = {
        "cnn_history_plot": cnn_hist_png,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_auc" : float(test_auc),
        "threshold_0_5": 0.5,
        "accuracy_at_0_5": float(acc_05),
        "precision_at_0_5": float(prec_05),
        "recall_at_0_5": float(rec_05),
        "confusion_matrix": cm.tolist(),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "auroc": float(auroc),
        "classification_report": report,
    }
        
        # Grad-CAM and SHAP explanation steps
        # Set up a small batch generator that picks a random test image
        xai_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=(img_height, img_width),
            batch_size=1,
            class_mode='binary',
            shuffle=True # pick a new random image each time  
        )
        sample_batch = next(xai_generator) # get one batch
        sample_img = sample_batch[0][0] # extract the image
        img_input = np.expand_dims(sample_img, axis=0) # add batch dimension

        # SHAP Image Explanations 
        # Sample a small background set for the SHAP masker
        bg_imgs, bg_labels = next(train_datagen.flow_from_directory(
            train_dir,
            target_size=(img_height, img_width),
            batch_size=10, # use 10 images
            class_mode='binary',
            shuffle=True
        ))
        bg_imgs = bg_imgs.astype(np.float64) # convert to float for SHAP

        # Define a helper that returns healthy prob and als prob
        def predict_proba(x):
            p_als = model.predict(x) # get ALS probability
            p_healthy = 1.0 - p_als # infer healthy probability
            return np.hstack([p_healthy, p_als]) # combine into two-class output
        
        shap.initjs() # load SHAP JavaScript visual tools

        # Create the SHAP masker and explainer
        masker    = shap.maskers.Image("inpaint_telea", bg_imgs[0].shape)
        explainer = shap.Explainer(
            predict_proba,
            masker,
            output_names=["Healthy", "ALS"]
        )

        # 4) Prepare the same image used for grad cam
        sample = sample_img.astype(np.float64)[np.newaxis, ...]  # Shape (1 batch size, H image height in pixels, W image width in pixels, C number of color channels 3 for RGB)

        # Compute SHAP explanations for that specific image
        shap_exp = explainer(sample, max_evals=50, batch_size=1)

        # Show the SHAP overlay
        shap.image_plot(shap_exp)
        fig_shap = plt.gcf()
        st.subheader("SHAP Analysis")
        st.pyplot(fig_shap)
        plt.clf()

        # Build a smooth map of SHAP values for the ALS class
        arr = shap_exp.values                      # Shape (1, H, W, C, 2)
        als_map = np.abs(arr[0, ..., 1]).mean(axis=-1) # take mean over color channels, Shape (H, W)
        als_norm = (als_map - als_map.min()) / (als_map.ptp() + 1e-8) # normalize 0–1

        # Generate a grad cam heatmap on the same layer
        cam_heat = grad_cam(model, img_input, layer_name="conv2d_3",
                        H=img_height, W=img_width)
        # Plot SHAP and Grad-CAM side by side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.imshow(sample_img)
        ax1.imshow(als_norm, cmap="jet", alpha=0.6)
        ax1.set_title("SHAP → ALS");    ax1.axis("off")
        ax2.imshow(sample_img)
        ax2.imshow(cam_heat, cmap="jet", alpha=0.6)
        ax2.set_title("Grad‑CAM → ALS"); ax2.axis("off")
        plt.tight_layout()

        # Save the combined figure in memory buffer to base64 for display 
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        output_dict["shap_vs_gradcam_plot"] = base64.b64encode(buf.getvalue()).decode("utf-8")
        plt.close(fig)

        # Compute grad cam outputs
        # get a grad cam heatmap for the chosen conv layer
        cam_gradcam = grad_cam(model, img_input, layer_name="conv2d_3", H=img_height, W=img_width)
        # get a grad cam++ heatmap for the same layer
        cam_gradcam_plus = grad_cam_plus(model, img_input, layer_name="conv2d_3", H=img_height, W=img_width)
        # get a guided backpropagation map
        guided_bp = guided_backprop(model, img_input)
        # reuse the guided backprop map for coloring
        colored_gb = guided_bp 
        # get a guided grad cam map (combines guided backprop + grad cam)
        guided_gradcam_img = guided_grad_cam(model, img_input, layer_name="conv2d_3", H=img_height, W=img_width)  

        
        # blend the grad cam heatmap onto the original image
        overlay_gradcam = apply_heatmap_to_image(cam_gradcam, sample_img, alpha=0.4)
        overlay_gradcam_plus = apply_heatmap_to_image(cam_gradcam_plus, sample_img, alpha=0.4)

        # displaying all the XAI outputs.
        # make one row of 6 plots to show all the maps
        fig, axes = plt.subplots(1, 6, figsize=(20, 5))
        # show the actual input image
        axes[0].set_title("Original Image")
        axes[0].imshow(sample_img)
        axes[0].axis('off')
        # show the plain grad cam heatmap
        axes[1].set_title("Grad‑CAM Heatmap")
        axes[1].imshow(cam_gradcam, cmap='jet')
        axes[1].axis('off')
        # show the grad cam map overlaid on the image
        axes[2].set_title("Overlay (Grad‑CAM)")
        axes[2].imshow(overlay_gradcam)
        axes[2].axis('off')
        # show the grad cam++ heatmap
        axes[3].set_title("Grad‑CAM++ Heatmap")
        axes[3].imshow(cam_gradcam_plus, cmap='jet')
        axes[3].axis('off')
        # show the colored guided backpropagation result
        axes[4].set_title("Colored Guided Backprop")
        axes[4].imshow(colored_gb)          
        axes[4].axis('off')
        # show the guided grad cam result
        axes[5].set_title("Guided Grad‑CAM")
        axes[5].imshow(guided_gradcam_img)  
        axes[5].axis('off')

        plt.tight_layout()

        
        # Generate dynamic textual explanation using helper functions.
        # get the model’s raw confidence for the sample
        baseline_conf = model.predict(img_input)[0][0]
        # measure drop/increase when masking top pixels for grad cam++
        drop_pp, inc_pp = compute_gradcam_metrics(model, img_input[0], cam_gradcam_plus, baseline_conf)
        # measure drop/increase when masking top pixels for standard grad cam
        drop_basic, inc_basic = compute_gradcam_metrics(model, img_input[0], cam_gradcam, baseline_conf)
        # check if grad cam++ gave a smaller drop which indicates better importance
        win_flag = (drop_pp < drop_basic)
        # build a text summary comparing the two methods
        explanation_text = generate_textual_explanation(baseline_conf, drop_pp, inc_pp, drop_basic, inc_basic, win_flag)
        # store the written explanation
        output_dict["gradcam_explanation"] = explanation_text
        # store the plotted figure as a base64 string
        output_dict["gradcam_figure_base64"] = fig_to_base64(fig)
        # return all results, the figure, and the temp folder
        return output_dict, fig, temp_dir

    except Exception as e:
        st.error("Error in run_cnn_model: " + str(e))
        raise

# Helper functions for model explanations and utilities
# custom ReLU that blocks negative gradients for guided backprop
@tf.custom_gradient
def guided_relu(x):
    y = tf.nn.relu(x)
    def grad(dy):
        # allow only positive gradients where input and gradient are positive
        return tf.where(x > 0, tf.where(dy > 0, dy, tf.zeros_like(dy)), tf.zeros_like(dy))
    return y, grad
# make a copy of a model but use guided_relu everywhere instead of standard ReLU
def replace_relu_with_guided(model):
    guided_model = clone_model(model)
    guided_model.set_weights(model.get_weights())
    for layer in guided_model.layers:
        if hasattr(layer, 'activation') and layer.activation == tf.nn.relu:
            layer.activation = guided_relu
    return guided_model

# compute grad cam heatmap for one image and a given conv layer
def grad_cam(model, image, layer_name='conv2d_3', H=224, W=224):
    # build a model that outputs conv maps and final score
    grad_model = Model(inputs=model.input, outputs=[model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image)
        loss = predictions[0, 0]
    # gradients of score with respect to conv outputs
    grads = tape.gradient(loss, conv_outputs)
    # average gradients over height and width
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    # combine weighted maps into one heatmap
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = tf.nn.relu(heatmap) # keep only positive values
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8) # normalize to [0,1]
    heatmap = heatmap.numpy()
    heatmap = cv2.resize(heatmap, (W, H))
    return heatmap

# compute grad cam++ heatmap with higher-order gradient weighting
def grad_cam_plus(model, image, layer_name='conv2d_3', H=224, W=224):
    # use guided_relu in a new model for better saliency
    guided_model = replace_relu_with_guided(model)
    dummy_output = guided_model.predict(image) # run once to build layers
    grad_model = Model(inputs=guided_model.input, outputs=[guided_model.get_layer(layer_name).output, guided_model.output])
    # start recording operations to compute gradients
    with tf.GradientTape() as tape:
        # get feature maps and output score from the model
        conv_outputs, predictions = grad_model(image)
        # take the score for the chosen class (first batch item, first output)
        y_c = predictions[0, 0]
    # get gradient of that score with respect to the feature maps
    grads = tape.gradient(y_c, conv_outputs)
    # exponentiate score for weighting
    exp_yc = tf.exp(y_c)
    first = exp_yc * grads
    second = exp_yc * tf.square(grads)
    third = exp_yc * tf.pow(grads, 3)
    conv_outputs_val = conv_outputs[0].numpy()
    first_val = first[0].numpy()
    second_val = second[0].numpy()
    third_val = third[0].numpy()
    # compute alpha coefficients
    # sum all values from spatial dimensions for each channel
    global_sum = np.sum(conv_outputs_val.reshape((-1, conv_outputs_val.shape[2])), axis=0)
    # alpha numerator is the second-order gradient values
    alpha_num = second_val
    # alpha denominator mixes second and third order terms with global sum
    alpha_denom = 2 * second_val + third_val * global_sum.reshape((1, 1, conv_outputs_val.shape[2]))
    # replace any zero denominators with ones to avoid divide-by-zero
    alpha_denom = np.where(alpha_denom != 0.0, alpha_denom, np.ones(alpha_denom.shape))
    # compute actual alpha values per pixel and channel
    alphas = alpha_num / alpha_denom
    # sum alpha values over height and width for each channel
    alpha_norm = np.sum(np.sum(alphas, axis=0), axis=0)
    # scale alphas so they add up to 1 per channel
    alphas = alphas / alpha_norm.reshape((1, 1, conv_outputs_val.shape[2]))
    # final weights
    # combine positive gradient signals with alpha weights per channel
    weights = np.sum(np.maximum(first_val, 0) * alphas, axis=(0, 1))
    # mix feature maps using channel weights to get raw heatmap
    cam = np.sum(conv_outputs_val * weights, axis=2)
    # remove any negative values
    cam = np.maximum(cam, 0)
    # resize heatmap to match input image size
    cam = cv2.resize(cam, (W, H))
    # scale values to range [0,1]
    cam = cam / (np.max(cam) + 1e-8)
    return cam  

# Guided Backpropagation
# compute gradients of output with respect to input image
def guided_backprop(model, image):
    # make image into float tensor
    image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    # create model with guided relu
    guided_model = replace_relu_with_guided(model)

    with tf.GradientTape() as tape:
        tape.watch(image_tensor)
        # get model output
        preds = guided_model(image_tensor)
        # pick first output value
        loss  = preds[:, 0]                       
      # get gradient of output with respect to image
    grads = tape.gradient(loss, image_tensor)[0].numpy()
     # compute absolute values
    grads_abs  = np.abs(grads)
    # normalize to [0,1]
    grads_norm = (grads_abs - grads_abs.min()) / (grads_abs.max() - grads_abs.min() + 1e-8)
    return grads_norm                            


# Guided Grad-CAM
# combine guided backprop with grad cam
def guided_grad_cam(model, image, layer_name='conv2d_3', H=224, W=224):
    # get grad cam heatmap
    cam = grad_cam(model, image, layer_name, H, W)
    # get guided backprop map
    guided_grads = guided_backprop(model, image)
    # add channel axis to heatmap
    cam_expanded = np.expand_dims(cam, axis=-1)
    # multiply maps
    guided_gradcam = guided_grads * cam_expanded
    # normalize result to [0,1]
    guided_gradcam = (guided_gradcam - guided_gradcam.min()) / (guided_gradcam.max() - guided_gradcam.min() + 1e-8)
    return guided_gradcam

# overlay a heatmap on an original image
def apply_heatmap_to_image(heatmap, original_img, alpha=0.4):
    # scale heatmap to 0–255
    heatmap_uint8 = np.uint8(255 * heatmap)
    # get jet colors
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    # colorize heatmap
    jet_heatmap = np.uint8(jet_colors[heatmap_uint8] * 255)
    # convert original image to uint8
    if original_img.max() <= 1.0:
        original_img_uint8 = np.uint8(original_img * 255)
    else:
        original_img_uint8 = original_img.copy()
    # resize heatmap to image size
    jet_heatmap = cv2.resize(jet_heatmap, (original_img_uint8.shape[1], original_img_uint8.shape[0]))
    # blend images
    superimposed_img = jet_heatmap * alpha + original_img_uint8
    # instantiate values to valid range
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    return superimposed_img

# Occlude unimportant regions based on the heatmap
def occlude_unimportant_regions(img, heatmap, keep_fraction=0.2):
    # flatten heatmap for threshold
    heatmap_flat = heatmap.flatten()
    # find cutoff for top fraction
    cutoff = np.percentile(heatmap_flat, 100 * (1 - keep_fraction))
    # build mask of important pixels
    important_mask = (heatmap >= cutoff).astype(np.uint8)
    # convert image to uint8
    if img.max() <= 1.0:
        original_img = np.uint8(img * 255)
    else:
        original_img = img.copy()
    occluded_img = original_img.copy()
    # zero out unimportant pixels
    occluded_img[important_mask == 0] = 0
    # scale back to [0,1]
    return occluded_img / 255.0

# measure effect of occlusion on confidence.
def compute_gradcam_metrics(model, original_img, gradcam_map, baseline_conf):
    # hide low-importance parts
    occluded_img = occlude_unimportant_regions(original_img, gradcam_map, keep_fraction=0.2)
    # add batch axis
    occluded_img_input = np.expand_dims(occluded_img, axis=0)
    # get new confidence
    new_conf = model.predict(occluded_img_input)[0][0]
    # compute percent drop
    drop = (baseline_conf - new_conf) / (baseline_conf + 1e-8) * 100
    # check if confidence increased
    increase = (new_conf > baseline_conf)
    return drop, increase

# convert plot figure to base64 string
def fig_to_base64(fig):
    import io, base64
    buf = io.BytesIO()
    # save figure to buffer
    fig.savefig(buf, format="png")
    buf.seek(0)
    image_bytes = buf.getvalue()
    base64_str = base64.b64encode(image_bytes).decode("utf-8")
    return base64_str

# make text summary of grad cam metrics
def generate_textual_explanation(baseline, drop_pp, inc_pp, drop_basic, inc_basic, win):
    # decide label from baseline
    pred_label = "ALS" if baseline >= 0.5 else "Healthy"
    return (
        f"Prediction: {pred_label}\n"
        f"Baseline Confidence: {baseline:.4f}\n"
        f"Grad‑CAM++ Drop%: {drop_pp:.2f}%, Increase flag: {inc_pp}\n"
        f"Standard Grad‑CAM Drop%: {drop_basic:.2f}%, Increase flag: {inc_basic}"
    )
# plot training history of loss and accuracy
def plot_history(history, model_name="Model"):
    epochs = range(1, len(history.history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # plot training and validation loss
    ax1.plot(epochs, history.history["loss"],    label="Train Loss")
    ax1.plot(epochs, history.history.get("val_loss", []), label="Val Loss")
    ax1.set_title(f"{model_name} Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    # find keys with metric name that ends with accuracy for training and validation
    acc_key = next((k for k in history.history if k.endswith("_accuracy")), None)
    val_acc_key = next((k for k in history.history 
                        if k.startswith("val_") and k.endswith("_accuracy")), None)
    # plot accuracy if available
    if acc_key and val_acc_key:
        ax2.plot(epochs, history.history[acc_key],     label="Train Acc")
        ax2.plot(epochs, history.history[val_acc_key], label="Val Acc")
    else:
        ax2.text(0.5, 0.5, "No accuracy metric", ha="center")

    ax2.set_title(f"{model_name} Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    return fig

# Streamlit Pages and Navigation
# restart app
def safe_rerun():
    try:
        st.rerun()
    except Exception:
        st.experimental_rerun()
# signup form
def signup_page():
    st.title("Doctor's Signup")
    name = st.text_input("Enter your name", key="signup_name")
    doctor_id = st.text_input("Enter your Doctor ID (numbers only)", key="signup_id")
    
    # check id digits
    if doctor_id and not doctor_id.isdigit():
        st.error("Doctor ID must contain numbers only.")
        return
    
    if st.button("Sign Up", key="signup_button", help="Click here to sign up"):
        # require fields
        if not name or not doctor_id:
            st.error("Please fill in all fields.")
            return
            
        try:
            existing_user = users_collection.find_one({"DoctorID": doctor_id})
            if existing_user:
                st.error("Doctor ID already exists. Please log in.")
                st.session_state.page = "Login"
                safe_rerun()
            else:
                # add user
                new_user = {
                    "name": name,
                    "DoctorID": doctor_id,
                    "created_at": datetime.utcnow()
                }
                users_collection.insert_one(new_user)
                st.success("Signup successful! Redirecting to login...")
                st.session_state.page = "Login"
                safe_rerun()
        except Exception as e:
            st.error("Signup error: " + str(e))
# login form
def login_page():
    st.title("Doctor's Login")
    doctor_id = st.text_input("Enter your Doctor ID (numbers only)", key="login_doctor_id")
    
    # check id digits
    if doctor_id and not doctor_id.isdigit():
        st.error("Doctor ID must contain numbers only.")
        if st.button("Create new account"):
            st.session_state.page = "Signup"
            safe_rerun()
        return

    if st.button("Login", key="login_button", help="Click here to log in"):
        # require id
        if not doctor_id:
            st.error("Please enter your Doctor ID.")
            return
            
        try:
            user = users_collection.find_one({"DoctorID": doctor_id})
            if user:
                # set login
                st.session_state.logged_in = True
                st.session_state.doctor_id = user["DoctorID"]
                st.session_state.name = user["name"]
                st.success(f"Welcome, Dr. {user['name']}! Redirecting to dashboard...")
                st.session_state.page = "Dashboard"
                safe_rerun()
            else:
                st.error("Invalid Doctor ID. No account found.")
                if st.button("Sign up instead"):
                    st.session_state.page = "Signup"
                    safe_rerun()
        except Exception as e:
            st.error("Login error: " + str(e))
# dashboard view
def dashboard_page():
    st.title("Doctor's Dashboard")
    st.write(f"Logged in as Dr. {st.session_state.name}")
    
    # logout button
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.page = "Login"
        st.session_state.doctor_id = None
        st.session_state.name = None
        safe_rerun()
    # choose analysis
    analysis_type = st.selectbox("Choose Analysis Type", ["EMG Scores (LSTM)", "EMG Signal Graphs (CNN)"])
    # upload file
    uploaded_file = st.file_uploader("Upload a zipped dataset (For LSTM: .npy files; For CNN: images)", type=["zip"])
    
    # Validate file upload.
    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith(".zip"):
            st.error("Error: The uploaded file is not a ZIP file.")
            return

    if st.button("Run AI Model", key="run_ai_button", help="Click here to run the AI model"):
        if uploaded_file is None:
            st.error("Please upload a .zip file.")
            return
        try:
            with st.spinner("Running AI model"):
                if analysis_type == "EMG Scores (LSTM)":
                    # run lstm
                    results_dict, fig, _ = run_lstm_model(uploaded_file)
                    # st.subheader("Predicted ALS Confidence")
                    # st.write(results_dict["pred_score"])
                    # show xai indexes
                    st.subheader("Top 10 Salient timesteps by XAI Method")
                    st.write("SHAP timesteps:", results_dict["idx_shap"])
                    st.write("Permutation importance timesteps:", results_dict["idx_perm"])
                    st.write("Dice timesteps:", results_dict["idx_dice"])
                    # show plots
                    st.subheader("XAI Plot")
                    results_dict, fig_train, temp_dir = run_lstm_model(uploaded_file)
                    # get the XAI maps & index list out of the dict:
                    top_fused_idx = results_dict["top_fused_idx"]
                    ig_map = results_dict["ig_map"]
                    att_map = results_dict["att_map"]
                    fused_map = results_dict["fused_map"]
                    st.subheader("Permutation Importance (Top-10)")
                    st.code(results_dict["permutation_feature_importance_text"])

                    st.subheader("Dice Counterfactual Changes (Top-10)")
                    st.code(results_dict["dice_counterfactual_text"])

                    st.subheader("First-10 Predictions")
                    st.code(results_dict["detailed_predictions_text"])

                    st.image(
                        base64.b64decode(results_dict["xai"]),
                        use_container_width=True
                    )
                    st.write("Top-10 time-steps by Integrated Gradient and Attention layer")
                    for rank, t in enumerate(top_fused_idx, start=1):
                        st.write(
                            f"Rank {rank:2d}: ts = {t:4d}  |  "
                            f"IG = {ig_map[t]:+7.4f}  |  "
                            f"Att = {att_map[t]:+7.4f}  |  "
                            f"Fused = {fused_map[t]:+7.4f}"
                        )
                    # save result
                    result_doc = {
                        "doctor_id": st.session_state.doctor_id,
                        "name": st.session_state.name,
                        "analysis_type": analysis_type,
                        "results": results_dict,
                        "figure_image_b64": results_dict["xai"],
                        "created_at": datetime.now()
                    }
                    # after results dict is returned
                    st.subheader("Training Curves (Loss & Accuracy)")
                    st.image(base64.b64decode(results_dict["fig_train"]),
                            caption="Train / Val Loss & Accuracy",
                            use_container_width=True)
                     # show metrics
                    st.subheader("Performance Metrics")
                    st.write(f"Accuracy: {results_dict['accuracy']:.3f}")
                    st.write(f"Precision: {results_dict['precision']:.3f}")
                    st.write(f"Recall: {results_dict['recall']:.3f}")
                    st.write(f"AUROC: {results_dict['auroc']:.3f}")
                    st.write(f"F1 Score: {results_dict['f1']:.3f}")
                    st.write(f"MAE: {results_dict['mae']:.3f}")

                    results_collection.insert_one(result_doc)
                    st.success("LSTM results saved to database.")
                else:
                    # run cnn
                    results_dict, fig, temp_dir = run_cnn_model(uploaded_file)
                    
                    st.markdown("CNN Results")
                    st.code(json.dumps(results_dict, indent=4), language="json")
                    # show cnn history
                    st.subheader("CNN Training History")
                    st.image(
                        base64.b64decode(results_dict["cnn_history_plot"]),
                        caption="Train/Val Loss & Accuracy over epochs",
                        use_container_width=True
                    )
                    # show xai compare
                    st.subheader("SHAP vs Grad‑CAM Comparison")
                    st.image(
                        base64.b64decode(results_dict["shap_vs_gradcam_plot"]),
                        caption="Overlay of SHAP vs Grad‑CAM",
                        use_container_width=True
                    )
                    # show gradcam text
                    st.markdown("Grad‑CAM Metrics")
                    st.code(results_dict.get("gradcam_explanation", ""), language="plaintext")
                    # show final figure
                    st.markdown("CNN Model Figure")
                    st.pyplot(fig)
                    # save cnn result
                    result_doc = {
                        "doctor_id": st.session_state.doctor_id,
                        "name": st.session_state.name,
                        "analysis_type": analysis_type,
                        "results": results_dict,
                        "figure_image_base64": results_dict.get("gradcam_figure_base64"),
                        "created_at": datetime.now()
                    }
                    results_collection.insert_one(result_doc)
                    st.success("CNN results saved to database.")
        except Exception as e:
            st.error("Error while running AI model: " + str(e))
# app start
def main():
    # initialize session state variables
    if "page" not in st.session_state:
        st.session_state.page = "Login"  
    if "signed_up" not in st.session_state:
        st.session_state.signed_up = False
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "doctor_id" not in st.session_state:
        st.session_state.doctor_id = None
    if "name" not in st.session_state:
        st.session_state.name = None

    # choose menu
    if st.session_state.logged_in:
        pages = ["Dashboard"]
    else:
        pages = ["Login", "Signup"]
    
    selected_page = st.sidebar.radio("Navigation", pages, index=pages.index(st.session_state.page) if st.session_state.page in pages else 0)
    
    # only allow page change if allowed based on login status
    if selected_page in pages:
        st.session_state.page = selected_page
        
    # prevent user if they try to access dashboard without login
    if st.session_state.page == "Dashboard" and not st.session_state.logged_in:
        st.session_state.page = "Login"
        safe_rerun()

    # Display the appropriate page
    if st.session_state.page == "Signup":
        signup_page()
    elif st.session_state.page == "Login":
        login_page()
    elif st.session_state.page == "Dashboard":
        dashboard_page()

if __name__ == "__main__":
    main()

