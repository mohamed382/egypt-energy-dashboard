import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
from VAE_functions import *

# ---------------------------------------------------------------------------
# Data loading — unchanged
# ---------------------------------------------------------------------------

def load_data(model, appliance, dataset, width, strides,
              test_from=0, set_type="both"):

    def import_data(app_type, house):
        x = np.load("Data/UKDALE/{}_main_house_{}.npy".format(app_type, house))
        y = np.load("Data/UKDALE/{}_appliance_house_{}.npy".format(app_type, house))
        return x, y

    def seq_dataset(x, y, width, stride):
        x_ = []
        y_ = []
        for t in range(0, x.shape[0] - width, stride):
            x_.append(x[t:t + width])
            y_.append(y[t:t + width])
        x_ = np.array(x_).reshape([-1, width, 1])
        y_ = np.array(y_).reshape([-1, width, 1])
        return x_, y_

    def select_ratio(x, y, ratio, set_type, test_from=0):
        num_data = x.shape[0]
        if set_type == "train":
            ind = np.random.permutation(num_data)
        else:
            ind = np.arange(num_data)
        min_data = int(num_data * test_from)
        max_data = int(num_data * ratio)
        if ratio == 0:
            return x[ind[0:1]], y[ind[0:1]]
        else:
            return x[ind[:max_data]], y[ind[:max_data]]

    def create_dataset(appliance, dataset, width, strides, set_type,
                       test_from=0):
        x_tot = np.array([]).reshape(0, width, 1)
        y_tot = np.array([]).reshape(0, width, 1)
        for h, r in zip(dataset[set_type]["house"],
                        dataset[set_type]["ratio"]):
            x, y = import_data(appliance, h)
            x_, y_ = seq_dataset(x, y, width, strides)
            if set_type == "test":
                x_r, y_r = select_ratio(x_, y_, r, set_type,
                                        test_from=test_from)
            else:
                x_r, y_r = select_ratio(x_, y_, r, set_type)
            print("Total house {} : x:{}, y:{}".format(h, x_.shape, y_.shape))
            print("Ratio house {} : {}, x:{}, y:{}".format(h, r, x_r.shape,
                                                            y_r.shape))
            x_tot = np.vstack([x_tot, x_r])
            y_tot = np.vstack([y_tot, y_r])
        print("Complete dataset : x:{}, y{}".format(x_tot.shape, y_tot.shape))
        return x_tot, y_tot

    ###########################################################################
    if dataset["name"] == "ukdale":
        if model == "S2P":
            width = int(width) * 2 - 1
            stride = int(strides)
        elif model in ("VAE", "S2S", "DAE"):
            width = width
            stride = strides

        print("#" * 79)
        if set_type in ("train", "both"):
            print("Create train dataset")
            x_train, y_train = create_dataset(appliance, dataset, width,
                                               strides, "train")
        if set_type in ("test", "both"):
            print("Create test dataset")
            x_test, y_test = create_dataset(appliance, dataset, width,
                                             strides, "test",
                                             test_from=test_from)
        if set_type == "both":
            return x_train, y_train, x_test, y_test
        elif set_type == "train":
            return x_train, y_train
        else:
            return x_test, y_test


# ---------------------------------------------------------------------------
# VAE model builder — Option A: custom VAEModel subclass with proper
# train_step so the KL term is computed cleanly without closure variables.
# All encoder/decoder blocks are IDENTICAL to the original.
# ---------------------------------------------------------------------------

class VAEModel(tf.keras.Model):
    """
    Thin wrapper around the functional VAE graph.
    Adds a proper train_step that computes KL + reconstruction loss
    cleanly, without relying on Python closure variables over z_mu/z_log_var.
    """
    def __init__(self, encoder_inputs, x_pred, z_mu, z_log_var, **kwargs):
        # Build the full model: inputs → reconstructed output
        super(VAEModel, self).__init__(
            inputs=encoder_inputs, outputs=x_pred, **kwargs)
        # Keep references to the latent layers so we can build a
        # sub-model that also returns z_mu / z_log_var during training.
        self._z_mu      = z_mu
        self._z_log_var = z_log_var
        # Sub-model used inside train_step / test_step to get latent params
        self._latent_model = tf.keras.Model(
            inputs=encoder_inputs,
            outputs=[x_pred, z_mu, z_log_var])

    def train_step(self, data):
        x_in, y_true = data
        with tf.GradientTape() as tape:
            x_pred, z_mu, z_log_var = self._latent_model(x_in, training=True)
            recon_loss = tf.reduce_mean(tf.square(y_true - x_pred))
            kl_loss    = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + z_log_var
                              - tf.square(z_mu)
                              - tf.exp(z_log_var), axis=-1))
            total_loss = recon_loss + kl_loss
        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {"loss": total_loss,
                "recon_loss": recon_loss,
                "kl_loss": kl_loss}

    def test_step(self, data):
        x_in, y_true = data
        x_pred, z_mu, z_log_var = self._latent_model(x_in, training=False)
        recon_loss = tf.reduce_mean(tf.square(y_true - x_pred))
        kl_loss    = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var
                          - tf.square(z_mu)
                          - tf.exp(z_log_var), axis=-1))
        total_loss = recon_loss + kl_loss
        return {"loss": total_loss,
                "recon_loss": recon_loss,
                "kl_loss": kl_loss}


def _build_vae_graph_fixe(width, latent_dim, start_filter_num, kernel_size):
    """
    Builds the fixe_filter VAE graph (the active config in the original code).
    Returns (inputs, x_pred_tensor, z_mu_tensor, z_log_var_tensor).
    Architecture is 100% identical to the original.
    """
    x = tf.keras.Input(shape=(width, 1), name="x_input")

    # ---- Encoder ----
    conv_seq1 = conv_block_seq_res_fixe(x, start_filter_num, kernel_size, 1, "conv_seq1", ResCon=False)
    pool1     = tf.keras.layers.MaxPooling1D(name="pool1")(conv_seq1)

    conv_seq2 = conv_block_seq_res_fixe(pool1, start_filter_num, kernel_size, 1, "conv_seq2")
    pool2     = tf.keras.layers.MaxPooling1D(name="pool2")(conv_seq2)

    conv_seq3 = conv_block_seq_res_fixe(pool2, start_filter_num, kernel_size, 1, "conv_seq3")
    pool3     = tf.keras.layers.MaxPooling1D(name="pool3")(conv_seq3)

    conv_seq4 = conv_block_seq_res_fixe(pool3, start_filter_num, kernel_size, 1, "conv_seq4")
    pool4     = tf.keras.layers.MaxPooling1D(name="pool4")(conv_seq4)

    conv_seq5 = conv_block_seq_res_fixe(pool4, start_filter_num, kernel_size, 1, "conv_seq5")
    pool5     = tf.keras.layers.MaxPooling1D(name="pool5")(conv_seq5)

    conv_seq6 = conv_block_seq_res_fixe(pool5, start_filter_num, kernel_size, 1, "conv_seq6", In=False)
    pool6     = tf.keras.layers.MaxPooling1D(name="pool6")(conv_seq6)

    conv_seq7 = conv_block_seq_res_fixe(pool6, start_filter_num, kernel_size, 1, "conv_seq7", In=False)
    flatten1  = tf.keras.layers.Flatten()(conv_seq7)

    # ---- Latent space ----
    z_mu      = tf.keras.layers.Dense(latent_dim, name="z_mu")(flatten1)
    z_log_var = tf.keras.layers.Dense(latent_dim, name="z_log_var")(flatten1)

    # FIX (Bug #2 & #3): use the Sampling layer instead of
    #   tf.keras.Input(tensor=K.random_normal(...))
    z = Sampling(name="z")([z_mu, z_log_var])

    reshape1 = tf.keras.layers.Reshape([width // 64, 1], name="reshape1")(z)

    # ---- Decoder (identical skip-connection structure) ----
    dconv_seq4 = conv_block_seq_res_fixe(reshape1, start_filter_num, kernel_size, 1, "dconv_seq4", In=False, ResCon=False)
    dconc5     = tf.keras.layers.concatenate([dconv_seq4, conv_seq7], name="dconc5")
    deconv1    = Conv1DTranspose(dconc5, start_filter_num, kernel_size=3, strides=2, padding='same')

    dconv_seq5 = conv_block_seq_res_fixe(deconv1, start_filter_num, kernel_size, 1, "dconv_seq5", In=False)
    dconc7     = tf.keras.layers.concatenate([dconv_seq5, conv_seq6], name="dconc7")
    deconv2    = Conv1DTranspose(dconc7, start_filter_num, kernel_size=3, strides=2, padding='same')

    dconv_seq6 = conv_block_seq_res_fixe(deconv2, start_filter_num, kernel_size, 1, "dconv_seq6", In=False)
    dconc9     = tf.keras.layers.concatenate([dconv_seq6, conv_seq5], name="dconc9")
    deconv3    = Conv1DTranspose(dconc9, start_filter_num, kernel_size=3, strides=2, padding='same')

    dconv_seq7 = conv_block_seq_res_fixe(deconv3, start_filter_num, kernel_size, 1, "dconv_seq7", In=False)
    dconc11    = tf.keras.layers.concatenate([dconv_seq7, conv_seq4], name="dconc11")
    deconv4    = Conv1DTranspose(dconc11, start_filter_num, kernel_size=3, strides=2, padding='same')

    dconv_seq8 = conv_block_seq_res_fixe(deconv4, start_filter_num, kernel_size, 1, "dconv_seq8", In=False)
    dconc13    = tf.keras.layers.concatenate([dconv_seq8, conv_seq3], name="dconc13")
    deconv5    = Conv1DTranspose(dconc13, start_filter_num, kernel_size=3, strides=2, padding='same')

    dconv_seq9 = conv_block_seq_res_fixe(deconv5, start_filter_num, kernel_size, 1, "dconv_seq9", In=False)
    dconc15    = tf.keras.layers.concatenate([dconv_seq9, conv_seq2], name="dconc15")
    deconv6    = Conv1DTranspose(dconc15, start_filter_num, kernel_size=3, strides=2, padding='same')

    dconv_seq10 = conv_block_seq_res_fixe(deconv6, start_filter_num, kernel_size, 1, "dconv_seq10", In=False)
    dconc17     = tf.keras.layers.concatenate([dconv_seq10, conv_seq1], name="dconc17")

    x_pred = tf.keras.layers.Conv1D(1, 3, padding="same", activation="relu",
                                     name="x_pred")(dconc17)

    return x, x_pred, z_mu, z_log_var


def create_model(model, config, width, optimizer):
    """
    Model factory — architecture 100% identical to original.
    Bugs fixed:
      - VAE: replaced tensor= Input with Sampling layer (Bugs #2 & #3)
      - VAE: loss now computed inside VAEModel.train_step (Bug #5)
      - DAE/S2P/S2S: unchanged
    """

    # force active config (matches original behaviour)
    config = "fixe_filter"

    if model == "VAE":
        start_filter_num = 256
        kernel_size      = 3
        latent_dim       = 16

        x, x_pred, z_mu, z_log_var = _build_vae_graph_fixe(
            width, latent_dim, start_filter_num, kernel_size)

        vae = VAEModel(x, x_pred, z_mu, z_log_var)
        vae.compile(optimizer=optimizer)   # loss handled in train_step
        vae.summary()
        return vae

    elif model == "DAE":
        sequence_len = width
        m = tf.keras.models.Sequential()
        m.add(tf.keras.layers.Conv1D(8, 4, activation="linear",
                                     input_shape=(sequence_len, 1),
                                     padding="same", strides=1))
        m.add(tf.keras.layers.Flatten())
        m.add(tf.keras.layers.Dropout(0.2))
        m.add(tf.keras.layers.Dense((sequence_len - 0) * 8, activation='relu'))
        m.add(tf.keras.layers.Dropout(0.2))
        m.add(tf.keras.layers.Dense(128, activation='relu'))
        m.add(tf.keras.layers.Dropout(0.2))
        m.add(tf.keras.layers.Dense((sequence_len - 0) * 8, activation='relu'))
        m.add(tf.keras.layers.Dropout(0.2))
        m.add(tf.keras.layers.Reshape(((sequence_len - 0), 8)))
        m.add(tf.keras.layers.Conv1D(1, 4, activation="linear",
                                     padding="same", strides=1))
        m.compile(loss='mse', optimizer=optimizer,
                  metrics=["mean_absolute_error"])
        return m

    elif model == "S2P":
        input_layer   = tf.keras.layers.Input(shape=(width,))
        reshape_layer = tf.keras.layers.Reshape((width, 1))(input_layer)
        cl1 = tf.keras.layers.Conv1D(30, 10, strides=1, padding="same", activation="relu")(reshape_layer)
        cl1 = tf.keras.layers.Dropout(0.5)(cl1)
        cl2 = tf.keras.layers.Conv1D(30,  8, strides=1, padding="same", activation="relu")(cl1)
        cl2 = tf.keras.layers.Dropout(0.5)(cl2)
        cl3 = tf.keras.layers.Conv1D(40,  6, strides=1, padding="same", activation="relu")(cl2)
        cl3 = tf.keras.layers.Dropout(0.5)(cl3)
        cl4 = tf.keras.layers.Conv1D(50,  5, strides=1, padding="same", activation="relu")(cl3)
        cl4 = tf.keras.layers.Dropout(0.5)(cl4)
        cl5 = tf.keras.layers.Conv1D(50,  5, strides=1, padding="same", activation="relu")(cl4)
        cl5 = tf.keras.layers.Dropout(0.5)(cl5)
        fl  = tf.keras.layers.Flatten()(cl5)
        ll  = tf.keras.layers.Dense(1024, activation="relu")(fl)
        ll  = tf.keras.layers.Dropout(0.5)(ll)
        out = tf.keras.layers.Dense(1, activation="linear")(ll)
        m   = tf.keras.Model(inputs=input_layer, outputs=out)
        m.compile(optimizer=optimizer, loss="mse",
                  metrics=["mean_absolute_error"])
        return m

    elif model == "S2S":
        input_layer = tf.keras.layers.Input(shape=(width, 1))
        cl1 = tf.keras.layers.Conv1D(30, 10, strides=1, padding="same", activation="relu")(input_layer)
        cl1 = tf.keras.layers.Dropout(0.5)(cl1)
        cl2 = tf.keras.layers.Conv1D(30,  8, strides=1, padding="same", activation="relu")(cl1)
        cl2 = tf.keras.layers.Dropout(0.5)(cl2)
        cl3 = tf.keras.layers.Conv1D(40,  6, strides=1, padding="same", activation="relu")(cl2)
        cl3 = tf.keras.layers.Dropout(0.5)(cl3)
        cl4 = tf.keras.layers.Conv1D(50,  5, strides=1, padding="same", activation="relu")(cl3)
        cl4 = tf.keras.layers.Dropout(0.5)(cl4)
        cl5 = tf.keras.layers.Conv1D(50,  5, strides=1, padding="same", activation="relu")(cl4)
        cl5 = tf.keras.layers.Dropout(0.5)(cl5)
        fl  = tf.keras.layers.Flatten()(cl5)
        ll  = tf.keras.layers.Dense(1024, activation="relu")(fl)
        ll  = tf.keras.layers.Dropout(0.5)(ll)
        out = tf.keras.layers.Dense(width, activation="linear")(ll)
        out = tf.keras.layers.Reshape((width, 1))(out)
        m   = tf.keras.Model(inputs=input_layer, outputs=out)
        m.compile(optimizer=optimizer, loss="mse",
                  metrics=["mean_absolute_error"])
        return m


# ---------------------------------------------------------------------------
# Remaining helpers — all unchanged
# ---------------------------------------------------------------------------

def transform_s2p(x, y, width, stride=1):
    print("Shape before S2P data transformations : {}, {}".format(
        x.shape, y.shape))
    x_s2p, y_s2p = [], []
    for i in range(x.shape[0]):
        for t in range(0, width, stride):
            x_s2p.append(x[i, t:t + width, 0])
            y_s2p.append(y[i, t + (width // 2) + 1, 0])
    x_s2p = np.array(x_s2p)
    y_s2p = np.array(y_s2p)
    print("Shape after S2P data transformations : {}, {}".format(
        x_s2p.shape, y_s2p.shape))
    return x_s2p, y_s2p


class CustomStopper(tf.keras.callbacks.EarlyStopping):
    def __init__(self, monitor='val_loss', min_delta=0.0001, patience=10,
                 verbose=1, mode='auto', start_epoch=5):
        super().__init__(monitor=monitor, min_delta=min_delta,
                         patience=patience, verbose=verbose, mode=mode)
        self.start_epoch = start_epoch

    def on_epoch_end(self, epoch, logs=None):
        if epoch > self.start_epoch:
            super().on_epoch_end(epoch, logs)


class AdditionalValidationSets(tf.keras.callbacks.Callback):
    def __init__(self, validation_sets, verbose=0, batch_size=None):
        super(AdditionalValidationSets, self).__init__()
        self.validation_sets = validation_sets
        for vs in self.validation_sets:
            if len(vs) not in [2, 3]:
                raise ValueError()
        self.epoch   = []
        self.history = {}
        self.verbose    = verbose
        self.batch_size = batch_size

    def on_train_begin(self, logs=None):
        self.epoch   = []
        self.history = {}

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.epoch.append(epoch)
        for k, v in logs.items():
            self.history.setdefault(k, []).append(v)
        for vs in self.validation_sets:
            if len(vs) == 3:
                val_data, val_targets, val_name = vs
                sample_weights = None
            elif len(vs) == 4:
                val_data, val_targets, sample_weights, val_name = vs
            results = self.model.evaluate(x=val_data, y=val_targets,
                                          verbose=self.verbose,
                                          sample_weight=sample_weights,
                                          batch_size=self.batch_size)
            for i, result in enumerate(results):
                vname = (val_name + '_loss' if i == 0
                         else val_name + '_' + str(self.model.metrics[i - 1].name))
                self.history.setdefault(vname, []).append(result)


def acc_Power(x_pred, x_test, c_test=0, app_ratio=0, disaggregation=False):
    if disaggregation:
        Pest  = np.sum(x_pred, axis=1).reshape([-1, 1])
        Preal = np.sum(x_test, axis=1).reshape([-1, 1])
        acc_P = ((np.abs(Pest - Preal) / (2 * Preal)) * -1) + 1
        acc_P = np.nan_to_num(acc_P)
        acc_P_tot = np.mean(acc_P[acc_P > 0])
        acc_P_app = acc_P.reshape(-1)
    else:
        M_ratio   = (np.tile(app_ratio, [c_test.shape[0], 1]) * c_test)
        Pest      = np.sum(x_pred, axis=1).reshape([-1, 1])
        Pest      = (np.tile(Pest, [1, c_test.shape[1]]) * M_ratio)
        Preal     = np.sum(x_test, axis=1).reshape([-1, 1])
        Preal     = (np.tile(Preal, [1, c_test.shape[1]]) * M_ratio)
        acc_P     = ((np.abs(Pest - Preal) / (2 * Preal)) * -1) + 1
        acc_P     = np.nan_to_num(acc_P)
        acc_P_tot = acc_P.sum(axis=1).mean()
        acc_P_app = acc_P.sum(axis=0) / c_test.sum(axis=0)
    print(acc_P_tot)
    return acc_P_tot, acc_P_app, acc_P


def MAE_metric(x_pred, x_test, c_test=0, app_ratio=0,
               disaggregation=False, only_power_on=False):
    if disaggregation:
        if only_power_on:
            MAE = np.zeros(x_pred.shape[0])
            for i in range(x_pred.shape[0]):
                ind    = (x_pred[i, :]) > 0
                MAE[i] = np.mean(np.abs(x_test[i, ind] - x_pred[i, ind]))
            MAE = np.nan_to_num(MAE)
        else:
            MAE = np.mean(np.abs(x_test - x_pred), axis=1).reshape([-1, 1])
        MAE_app = MAE
        MAE_tot = np.mean(MAE[MAE > 0])
    else:
        MAE     = np.mean(np.abs(x_test - x_pred), axis=1).reshape([-1, 1])
        M_ratio = (np.tile(app_ratio, [c_test.shape[0], 1]) * c_test)
        MAE     = np.tile(MAE, [1, c_test.shape[1]]) * M_ratio
        MAE_tot = MAE.sum(axis=1).mean()
        MAE_app = MAE.sum(axis=0) / c_test.sum(axis=0)
    print(MAE_tot)
    return MAE_tot, MAE_app, MAE


def SAE_metric(x_pred, x_test):
    SAE = np.zeros(x_pred.shape[0])
    for i in range(x_pred.shape[0]):
        SAE[i] = (np.abs(x_pred[i, :].sum() - x_test[i, :].sum())
                  / x_test[i, :].sum())
    print(SAE)
    return SAE


def EpD_metric(x_pred, x_test, sampling=6):
    sPerDay = (60 // sampling) * 60 * 24
    EpD = np.zeros(x_pred.shape[0])
    for i in range(x_pred.shape[0]):
        N_days = x_pred[i, :].shape[0] // sPerDay
        EpD[i] = np.mean(
            np.abs(
                np.sum(x_pred[i, 0:N_days * sPerDay].reshape(N_days, -1),
                       axis=-1)
                - np.sum(x_test[i, 0:N_days * sPerDay].reshape(N_days, -1),
                         axis=-1)
            )
        ) * sampling / 3600
    print(EpD)
    return EpD


def F1_metric(x_pred, x_test, thr):
    from sklearn.metrics import f1_score
    x_pred_b = np.copy(x_pred)
    x_pred_b[x_pred_b < thr] = 0
    x_pred_b[x_pred_b >= thr] = 1
    x_test_b = np.copy(x_test)
    x_test_b[x_test_b < thr] = 0
    x_test_b[x_test_b >= thr] = 1
    F1 = np.zeros(x_pred.shape[0])
    for i in range(x_pred.shape[0]):
        F1[i] = f1_score(x_test_b[i, :], x_pred_b[i, :])
    for s in F1:
        print(s)
    return F1


def RE_metric(x_pred, x_test, thr):
    from sklearn.metrics import recall_score
    x_pred_b = np.copy(x_pred)
    x_pred_b[x_pred_b < thr] = 0
    x_pred_b[x_pred_b >= thr] = 1
    x_test_b = np.copy(x_test)
    x_test_b[x_test_b < thr] = 0
    x_test_b[x_test_b >= thr] = 1
    RE = np.zeros(x_pred.shape[0])
    for i in range(x_pred.shape[0]):
        RE[i] = recall_score(x_test_b[i, :], x_pred_b[i, :])
    for s in RE:
        print(s)
    return RE


def PR_metric(x_pred, x_test, thr):
    from sklearn.metrics import precision_score
    x_pred_b = np.copy(x_pred)
    x_pred_b[x_pred_b < thr] = 0
    x_pred_b[x_pred_b >= thr] = 1
    x_test_b = np.copy(x_test)
    x_test_b[x_test_b < thr] = 0
    x_test_b[x_test_b >= thr] = 1
    PR = np.zeros(x_pred.shape[0])
    for i in range(x_pred.shape[0]):
        PR[i] = precision_score(x_test_b[i, :], x_pred_b[i, :])
    for s in PR:
        print(s)
    return PR


def reconstruct(y, width, strides, merge_type="mean"):
    len_total = width + (y.shape[0] - 1) * strides
    depth     = width // strides
    yr        = np.zeros([len_total, depth])
    yr[:]     = np.nan
    for i in range(y.shape[0]):
        for d in range(depth):
            yr[i * strides + (d * strides):i * strides + ((d + 1) * strides),
               d] = y[i, d * strides:(d + 1) * strides, 0]
    if merge_type == "mean":
        yr = np.nanmean(yr, axis=1)
    else:
        yr = np.nanmedian(yr, axis=1)
    return yr
