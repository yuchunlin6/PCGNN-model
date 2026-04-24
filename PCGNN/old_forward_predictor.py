"""
Feed-forward prediction process;
Including Capsule encoder, inference block, output block
"""
import os
import json
import pickle
import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras.layers import Input, Embedding
from tensorflow.keras.callbacks import CSVLogger
import matplotlib as mpl
import matplotlib.pyplot as plt
from tensorflow.keras.utils import plot_model
import pydotplus

from Loss import VampnetTools, Pre_loss
from utils import CryMat_Gen
from utils import data_pro
from .submodels import GaussianExpansion
from Loss import mse_metric, pred_loss_1
mpl.use('TkAgg')

class EpochCounter(keras.callbacks.Callback):
    """
    Count the number of epochs and save it.

    Parameters
    ----------
    filepath: str
      the path of the json file that saves the current number of epochs and
      number of training stage
    train_stage: int
      current training stage, starting with 0
    """
    def __init__(self, filepath, train_stage=0):
        super(EpochCounter, self).__init__()
        self.filepath = filepath
        self.train_stage = train_stage

    def on_epoch_end(self, epoch, logs=None):
        with open(self.filepath, 'w') as f:
            json.dump({'epoch': epoch,
                       'stage': self.train_stage}, f)

class SaveOptimizerState(keras.callbacks.Callback):
    """
    Save the state of optimizer at the end of each epoch.

    Parameters
    ----------
    filepath: str
      the path of the pickle (.pkl) file that saves the optimizer state
    """
    def __init__(self, filepath):
        super(SaveOptimizerState, self).__init__()
        self.filepath = filepath

    def on_epoch_end(self, epoch, logs=None):
        symbolic_weights = getattr(self.model.optimizer, 'weights')
        weight_values = keras.backend.batch_get_value(symbolic_weights)
        with open(self.filepath, 'wb') as f:
            pickle.dump(weight_values, f)

DTYPES = {
    "float32": {"numpy": np.float32, "tf": tf.float32},
    "float16": {"numpy": np.float16, "tf": tf.float16},
    "int32": {"numpy": np.int32, "tf": tf.int32},
    "int16": {"numpy": np.int16, "tf": tf.int16},
}


class DataType:
    """
    Data types for tensorflow. This enables users to choose
    from 32-bit float and int, and 16-bit float and int
    """

    np_float = np.float32
    np_int = np.int32
    tf_float = tf.float32
    tf_int = tf.int32

    @classmethod
    def set_dtype(cls, data_type: str) -> None:
        """
        Class method to set the data types
        Args:
            data_type (str): '16' or '32'
        """
        if data_type.endswith("32"):
            float_key = "float32"
            int_key = "int32"
        elif data_type.endswith("16"):
            float_key = "float16"
            int_key = "int16"
        else:
            raise ValueError("Data type not known, choose '16' or '32'")

        cls.np_float = DTYPES[float_key]["numpy"]
        cls.tf_float = DTYPES[float_key]["tf"]
        cls.np_int = DTYPES[int_key]["numpy"]
        cls.tf_int = DTYPES[int_key]["tf"]


class Forward_predictor(object):
    """
    Construct a graph network model with or without explicit atom features
    if n_feature is specified then a general graph model is assumed,
    otherwise a crystal graph model with z number as atom feature is assumed.
    """
    def __init__(self, MatRep_model, Cap_model, cry_graph,
                 str_data, bg_data, mode = 'hse',
                 learning_rate=0.0005,batch_size = 16,
                 k_eig=0, job_dir='./Results/0705', n_epoch=10):

        """
        Args:
            MatRep_model: (str) material representation model based on crystal structure,
                                atom information, bond and so on.
            crystal_graph: (str) data process for crystal material
            Cap_model: (str) capsule autoencoder model
            mode: (str) the calculation mode of DFT
            learning_rate: (float) learning rate
            k_eig: (float)
            job_dir: (str) weight path
            n_epoch: (int) number of training steps
        """

        self.MatRep_model = MatRep_model
        self.Cap_model = Cap_model
        self.cry_graph = cry_graph
        self.mode = mode
        self.k_eig = k_eig
        self.vamp = VampnetTools(epsilon=1e-5, k_eig=self.k_eig)
        self.pred_loss = Pre_loss()
        self.learning_rate = learning_rate
        self.job_dir = job_dir
        self.n_epoch = n_epoch
        self.batch_size = batch_size
        self.str_data = str_data
        self.bg_data = bg_data

        print("[*] Initialize model successfully...")

    def check_train_state(self):
        try:
            with open(os.path.join(self.job_dir, 'train_state.json')) as f:
                data = json.load(f)
                init_epoch, init_stage = data['epoch'], data['stage']
            if init_epoch == self.n_epoch - 1:
                init_epoch = 0
                init_stage += 1
            else:
                init_epoch += 1
            weights_file = os.path.join(self.job_dir,
                                        'inos_last_model.hdf5'.format(
                                            init_stage))
            self.model.load_weights(weights_file)
            is_continue = True
        except IOError:
            init_epoch, init_stage, is_continue = 0, 0, False
        return init_epoch, init_stage, is_continue

    def load_datagen(self, data_mode = None):
        # extract pbe data
        train_data, train_tar,test_data, test_tar = data_pro(self.bg_data, data_mode,
                                                             self.str_data, self.cry_graph)
        self.test_data = test_data
        self.test_tar = test_tar
        self.train_tar = train_tar

        self.train_gen, self.steps_per_train = CryMat_Gen(train_graphs = train_data,
                                                          train_targets = train_tar,
                                                          graph_converter = self.cry_graph,
                                                          batch_size = self.batch_size,
                                                          mode = 'train',).load_train_data()
        #self.train_generator, self.steps_per_train = self.train_gen.load_train_data()

        self.val_gen, self.steps_per_val = CryMat_Gen(val_graphs = test_data,
                                                      val_targets = test_tar,
                                                      graph_converter = self.cry_graph,
                                                      batch_size = self.batch_size,
                                                      mode = 'val').load_val_data()
        #self.val_generator, self.steps_per_val = self.val_gen.load_val_data()


    def build_predictor(self,
                        nfeat_edge: int = None,
                        nfeat_global: int = None,
                        nfeat_node: int = None,
                        nvocal: int = 108,
                        embedding_dim: int = 80,
                        nbvocal: int = None,
                        bond_embedding_dim: int = None,
                        ngvocal: int = None,
                        global_embedding_dim: int = None,
                        **kwargs):

        """build prediction model with capsule graphs constructed using the `direct` backend"""


        # atom inputs
        x_com_w = Input(shape=(None,), dtype=DataType.tf_float, name="composition_weights")
        x_ele_idx = Input(shape=(None,), dtype=DataType.tf_int, name="elements_index")
        x_atom_fea = Input(shape=(None, 103), dtype=DataType.tf_float, name="elements_fea")
        x_fea = Input(shape=(None,), dtype=DataType.tf_int, name="fea_list")
        x_nbr = Input(shape=(None,), dtype=DataType.tf_int, name="nvr_list")

        if nfeat_node is None:
            # only z as feature
            x1 = Input(shape=(None, ), dtype=DataType.tf_int, name="atom_int_input")
            x1_ = Embedding(nvocal, embedding_dim, name="atom_embedding")(x1)
        else:
            x1 = Input(shape=(None, nfeat_node), name="atom_feature_input")
            x1_ = x1

        # bond inputs
        if nfeat_edge is None:
            if bond_embedding_dim is not None:
                # bond attributes are integers for embedding
                x2 = Input(shape=(None, ), dtype=DataType.tf_int, name="bond_int_input")
                x2_ = Embedding(nbvocal, bond_embedding_dim, name="bond_embedding")(x2)
            else:
                # the bond attributes are float distance
                x2 = Input(shape=(None, ), dtype=DataType.tf_float, name="bond_float_input")
                #centers = kwargs.get("centers", None)
                centers = np.linspace(0, 6, 100)
                #width = kwargs.get("width", None)
                width = 0.5
                if centers is None and width is None:
                    raise ValueError(
                        "If the bond attributes are single float values, "
                        "we expect the value to be expanded before passing "
                        "to the models. Therefore, `centers` and `width` for "
                        "Gaussian basis expansion are needed"
                    )
                x2_ = GaussianExpansion(centers = np.linspace(0, 6, 100),
                                        width = 0.5)(x2)  # type: ignore
        else:
            x2 = Input(shape=(None, nfeat_edge), name="bond_feature_input")
            x2_ = x2

        # state inputs
        if nfeat_global is None:
            if global_embedding_dim is not None:
                # global state inputs are embedding integers
                x3 = Input(shape=(None,), dtype=DataType.tf_int, name="state_int_input")
                x3_ = Embedding(ngvocal, global_embedding_dim, name="state_embedding")(x3)
            else:
                # take default vector of two zeros
                x3 = Input(shape=(None, 2), dtype=DataType.tf_float, name="state_default_input")
                x3_ = x3
        else:
            x3 = Input(shape=(None, nfeat_global), name="state_feature_input")
            x3_ = x3
        x4 = Input(shape=(None, ), dtype=DataType.tf_int, name="bond_index_1_input")
        x5 = Input(shape=(None, ), dtype=DataType.tf_int, name="bond_index_2_input")
        x6 = Input(shape=(None, ), dtype=DataType.tf_int, name="atom_graph_index_input")
        x7 = Input(shape=(None, ), dtype=DataType.tf_int, name="bond_graph_index_input")
        real_bp = Input(shape=(None, ), dtype=DataType.tf_float, name="real_bandgap")

        # crystal representation and feature process
        branch_1 = self.MatRep_model(x_com_w, x_ele_idx, x_atom_fea, x_fea, x_nbr,
                                     x1_, x2_, x3_, x4, x5, x6, x7, real_bp)

        # capsule auto-ecoder and prediction
        final_vec, real_bg = branch_1
        likelihood_loss, mse_loss, rec_mse_loss, \
        pace_pre = self.Cap_model(final_vec, real_bg)

        self.inputs = [x_com_w, x_ele_idx, x_atom_fea, x_fea, x_nbr,
                  x1, x2, x3, x4, x5, x6, x7, real_bp]

        outputs = [likelihood_loss, mse_loss, rec_mse_loss, pace_pre]

        with tf.Session() as session:
            session.run(tf.global_variables_initializer())
            session.run(tf.local_variables_initializer())
            #session.run(tf.tables_initializer())
            self.model = tf.keras.Model(inputs = self.inputs, outputs = outputs)

            self.model.summary(line_length=240, positions=[0.65,0.75,0.8,1])
            #plot_model(self.model, to_file='./Results/model_structure.png', show_shapes=True)

            self.optimizer = tf.keras.optimizers.RMSprop(lr = self.learning_rate)

            self.losses = [{'tf_op_layer_material_autoencoder/mse_loss':
                                self.Cap_model._mse_loss}]


    def train_model(self):
        FIDELITIES = ['hse']
        # load data and build model
        if self.mode not in [['pbe'], ['hse'], ['scan'], ['gllb']]:
            raise ValueError('`DFT Mode` must in `pbe`, `hse`, `scan` or `gllb`')

        #self.load_datagen(data_mode=self.mode)
        self.build_predictor(nfeat_edge = 100,
                             nfeat_global = None,
                             ngvocal = len(FIDELITIES),
                             global_embedding_dim = 64,
                             bond_embedding_dim = None,
                             nblocks = 3,
                             nvocal = 108,
                             npass = 2)
        self.load_datagen(data_mode=self.mode)

        init_epoch, init_stage, is_continue = self.check_train_state()
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            sess.run(tf.local_variables_initializer())
            for epoch in range(self.n_epoch):
                print("\nStart of epoch %d" % (epoch,))

                for l, loss_function in enumerate(self.losses):
                    # skip this round if previous training records are found
                    if l < init_stage:
                        continue
                    ### compile model ###
                    self.model.compile(optimizer =  self.optimizer,
                                        loss =       loss_function,
                                        metrics =    [mse_metric])
                    csv_logger = CSVLogger('train_%d.log' % epoch)
                    if is_continue:
                        opti_state_file = os.path.join(self.job_dir, 'opti_state.pkl')
                        load_keras_optimizer(self.model, opti_state_file)
                        is_continue = False
                    best_model_path = os.path.join(
                        self.job_dir, 'inos_best_model_{}.tf'.format(l))
                    last_model_path = os.path.join(
                        self.job_dir, 'inos_last_model.tf')
                    train_logger_path = os.path.join(
                        self.job_dir, 'inos_train_{}.log'.format(l))
                    opti_state_path = os.path.join(
                        self.job_dir, 'inos_opti_state_{}.pkl'.format(l))
                    train_state_path = os.path.join(
                        self.job_dir, 'inos_train_state_{}.json'.format(l))
                    callbacks = [keras.callbacks.TerminateOnNaN(),
                                 keras.callbacks.ModelCheckpoint(
                                     best_model_path,
                                     monitor='mse_metric',
                                     save_best_only=True, save_weights_only=True,
                                     mode='max'),
                                 keras.callbacks.ModelCheckpoint(
                                     last_model_path,
                                     save_weights_only=True),
                                 keras.callbacks.CSVLogger(
                                     train_logger_path,
                                     separator=',', append=True),
                                 EpochCounter(train_state_path, train_stage=l),
                                 SaveOptimizerState(opti_state_path)]

                    self.model.fit_generator(generator = self.train_gen,
                                             steps_per_epoch = self.steps_per_train,
                                             validation_data = self.val_gen,
                                             validation_steps = self.steps_per_val,
                                             use_multiprocessing = False,
                                             epochs = 20,
                                             #callbacks = callbacks,
                                             shuffle=False,
                                             initial_epoch = init_epoch,)

                    layer_2_out = self.model.get_layer('activation').output
                    inter_2 = tf.keras.Model(inputs=self.model.input, outputs=layer_2_out)
                    layer_2_out = inter_2.predict(self.train_gen)
                    np.savetxt('./Results/0922/re_data_1/hf_1_data/layer_1_out_%s_%d.csv' % (epoch, l), layer_2_out,
                               delimiter=',')

                    # train_targets = self.train_gen.targets
                    pred_target = self.model.predict_generator(self.train_gen)

                    a = np.array(pred_target[-1]).reshape(-1)
                    c = np.array(self.train_tar).reshape(-1)

                    np.savetxt('./Results/0922/re_data_1/pre_data/pre_deta_%s-%d.csv' % (epoch, l), a, delimiter=',')
                    np.savetxt('./Results/0922/re_data_1/pre_data/real_deta_%s-%d.csv' % (epoch, l), c, delimiter=',')
                    l1_loss = np.mean(np.abs(a - c))
                    print("prediction L1 loss - %d: " % l, l1_loss)

                    fig, axs = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=True, figsize=(18, 6))
                    style = dict(size=32, color='gray')
                    axs.plot(range(200), a[200:400], 'b')
                    axs.plot(range(200), c[200:400], 'r')
                    fig.suptitle('Prediction & Ground truth data - %s-%d' % (epoch, l))
                    # plt.yticks([0, 0.5, 1])
                    # plt.xticks([0, 0.5, 1])
                    plt.savefig('./Results/0922/re_data_1/figure/plot_gen & real_%d_%s' % (epoch, l))
                    plt.close()
                    # plt.show()

                    fig, axs = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=True, figsize=(6, 6))
                    style = dict(size=32, color='gray')
                    axs.scatter(c, a, c='b', alpha=0.5)
                    fig.suptitle('Prediction & Ground truth data %s-%d' % (epoch, l))
                    plt.yticks([0, 0.5, 1])
                    plt.xticks([0, 0.5, 1])
                    plt.savefig('./Results/0922/re_data_1/figure/scatter_gen & real_%d_%s' % (epoch, l))
                    plt.close()
                    # plt.show()

                    # val test
                    pred_val_target = self.model.predict_generator(self.val_gen)

                    b = np.array(pred_val_target[-1]).reshape(-1)
                    d = np.array(self.test_tar).reshape(-1)

                    np.savetxt('./Results/0922/re_data_1/val_pre_data/val_data_%s-%d.csv' % (epoch, l), b, delimiter=',')
                    np.savetxt('./Results/0922/re_data_1/val_pre_data/real_val_data_%s-%d.csv' % (epoch, l), d,
                               delimiter=',')
                    l1_loss = np.mean(np.abs(b - d))
                    print("prediction L1 loss of Val - %d: " % l, l1_loss)

                    fig, axs = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=True, figsize=(6, 6))
                    style = dict(size=32, color='gray')
                    axs.scatter(d, b, c='b', alpha=0.5)
                    fig.suptitle('Val Prediction & Ground truth data %s-%d' % (epoch, l))
                    plt.yticks([0, 0.5, 1])
                    plt.xticks([0, 0.5, 1])
                    plt.savefig('./Results/0922/re_data_1/val_figure/val_scatter_gen & real_%d_%s' % (epoch, l))
                    plt.close()


                if epoch % 5  == 0 and epoch != 0:
                    atom_inp = self.model.get_layer('atom_embedding').output[0]
                    preblock_atom_0 = self.model.get_layer('preblock_atom_0').output[0]
                    preblock_atom_1 = self.model.get_layer('preblock_atom_1').output[0]
                    block_add_atom_0 = self.model.get_layer('block_add_atom_0').output[0]
                    block_add_atom_1 = self.model.get_layer('block_add_atom_1').output[0]
                    block_add_atom_2 = self.model.get_layer('block_add_atom_2').output[0]
                    set2set_atom = self.model.get_layer('set2set_atom').output[0]
                    multiply = self.model.get_layer('multiply').output[0]
                    set2set_bond = self.model.get_layer('set2set_bond').output[0]
                    lstm = self.model.get_layer('lstm').output[0]
                    dense_out = self.model.get_layer('tf_op_layer_material_autoencoder/dense_out').output

                    cap_pose = self.model.get_layer('tf_op_layer_material_autoencoder/pose_in').output
                    pose_2 = self.model.get_layer('tf_op_layer_material_autoencoder/pose_2/BiasAdd').output
                    pose_3 = self.model.get_layer('tf_op_layer_material_autoencoder/pose_3/BiasAdd').output
                    fea_pres = self.model.get_layer('tf_op_layer_material_autoencoder/multiply_fea').output
                    pose_fea_conc = self.model.get_layer('tf_op_layer_material_autoencoder/pose_fea_conc').output

                    pose_with_tem = self.model.get_layer('tf_op_layer_material_autoencoder/concat_3').output
                    h = self.model.get_layer('tf_op_layer_material_autoencoder/set_transformer/multi_head_qkv_attention/batch_apply_3/Reshape_1').output
                    rec_mode = self.model.get_layer('tf_op_layer_material_autoencoder/transpose_2').output
                    inpt_tem = self.model.get_layer('tf_op_layer_material_autoencoder/batch_flatten/Reshape').output



                    atom_inp_0 = tf.keras.Model(inputs=self.model.input, outputs=atom_inp)
                    inter_layer_0 = tf.keras.Model(inputs=self.model.input, outputs=preblock_atom_0)
                    inter_layer_1 = tf.keras.Model(inputs = self.model.input, outputs = preblock_atom_1)
                    inter_layer_2 = tf.keras.Model(inputs=self.model.input, outputs=block_add_atom_0)
                    inter_layer_3 = tf.keras.Model(inputs=self.model.input, outputs=block_add_atom_1)
                    inter_layer_4 = tf.keras.Model(inputs=self.model.input, outputs=block_add_atom_2)
                    set_atom_layer = tf.keras.Model(inputs=self.model.input, outputs=set2set_atom)
                    multiply_layer = tf.keras.Model(inputs=self.model.input, outputs=multiply)
                    set_bond_layer = tf.keras.Model(inputs=self.model.input, outputs=set2set_bond)
                    lstm_layer = tf.keras.Model(inputs=self.model.input, outputs=lstm)
                    dense_layer = tf.keras.Model(inputs=self.model.input, outputs=dense_out)


                    cap_pose_layer = tf.keras.Model(inputs=self.model.input, outputs=cap_pose)
                    pose_2_layer = tf.keras.Model(inputs=self.model.input, outputs=pose_2)
                    pose_3_layer = tf.keras.Model(inputs=self.model.input, outputs=pose_3)
                    fea_pres_layer = tf.keras.Model(inputs=self.model.input, outputs=fea_pres)
                    pose_fea_conc_layer = tf.keras.Model(inputs=self.model.input, outputs=pose_fea_conc)


                    pose_with_tem_layer = tf.keras.Model(inputs=self.model.input, outputs=pose_with_tem)
                    h_layer = tf.keras.Model(inputs=self.model.input, outputs=h)
                    rec_mode_layer = tf.keras.Model(inputs=self.model.input, outputs=rec_mode)
                    inpt_tem_layer = tf.keras.Model(inputs=self.model.input, outputs=inpt_tem)

                    atom_inp_out = atom_inp_0.predict(self.train_gen)
                    atom_0_out = inter_layer_0.predict(self.train_gen)
                    atom_1_out = inter_layer_1.predict(self.train_gen)
                    atom_2_out = inter_layer_2.predict(self.train_gen)
                    atom_3_out = inter_layer_3.predict(self.train_gen)
                    atom_4_out = inter_layer_4.predict(self.train_gen)
                    set_atom_out = set_atom_layer.predict(self.train_gen)
                    multiply_out = multiply_layer.predict(self.train_gen)
                    set_bond_out = set_bond_layer.predict(self.train_gen)
                    lstm_out = lstm_layer.predict(self.train_gen)
                    dense_out = dense_layer.predict(self.train_gen)


                    cap_pose_out = cap_pose_layer.predict(self.train_gen) #[(None, 16, 6, 1)]
                    pose_2_out = pose_2_layer.predict(self.train_gen)     #[(None, 16, 6, 16)]
                    pose_3_out = pose_3_layer.predict(self.train_gen)     #[(None, 16, 6, 1)]
                    fea_pres_out = fea_pres_layer.predict(self.train_gen) #[(None, 16, 1)]
                    pose_fea_conc_out = pose_fea_conc_layer.predict(self.train_gen)#[(None, 16, 22)]


                    pose_with_tem_out = pose_with_tem_layer.predict(self.train_gen)     #[(None, 16, 144)]
                    h_out = h_layer.predict(self.train_gen)     #[(None, 10, 256)]
                    rec_mode_out = rec_mode_layer.predict(self.train_gen) #[(None, 1, 256)]
                    inpt_tem_out = inpt_tem_layer.predict(self.train_gen)#[(None, 16, 121)]

                    np.savetxt('./Results/0922/mid_out/atom_inp_%s_%d.csv' % (epoch, l), atom_inp_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/atom_0_out_%s_%d.csv' % (epoch, l), atom_0_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/atom_1_out_%s_%d.csv' % (epoch, l), atom_1_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/atom_2_out_%s_%d.csv' % (epoch, l), atom_2_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/atom_3_out_%s_%d.csv' % (epoch, l), atom_3_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/atom_4_out_%s_%d.csv' % (epoch, l), atom_4_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/set_atom_%s_%d.csv' % (epoch, l), set_atom_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/multiply_%s_%d.csv' % (epoch, l), multiply_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/set_bond_%s_%d.csv' % (epoch, l), set_bond_out, delimiter=',')
                    np.savetxt('./Results/0922/mid_out/lstm_%s_%d.csv' % (epoch, l), lstm_out, delimiter=',')

                    for i in range(dense_out.shape[0]):
                        a = dense_out[i]
                        np.savetxt('./Results/0922/mid_out/dense/dense_%s_%d_%s.csv' % (epoch, l, i), a, delimiter=',')

                    for i in range(cap_pose_out.shape[0]):
                        cap_pose_out = cap_pose_out.reshape(-1, 16, 6)
                        a1 = cap_pose_out[i]
                        np.savetxt('./Results/0922/re_data_1/cap/cap_pose_%s_%d_%s.csv' % (epoch, l, i), a1, delimiter=',')

                    for i in range(pose_2_out.shape[0]):
                        b = pose_2_out[i]
                        for j in range(pose_2_out.shape[1]):
                            a2 = b[j]
                            np.savetxt('./Results/0922/re_data_1/cap/pose_2_%s_%d_%s_%s.csv' % (epoch, l, i, j), a2, delimiter=',')

                    for i in range(pose_3_out.shape[0]):
                        pose_3_out = pose_3_out.reshape(-1, 16, 6)
                        a3 = pose_3_out[i]
                        np.savetxt('./Results/0922/re_data_1/cap/pose_3_%s_%d_%s.csv' % (epoch, l, i), a3, delimiter=',')

                    for i in range(fea_pres_out.shape[0]):
                        a4 = fea_pres_out[i]
                        np.savetxt('./Results/0922/re_data_1/cap/fea_pres_%s_%d_%s.csv' % (epoch, l, i), a4, delimiter=',')

                    for i in range(pose_fea_conc_out.shape[0]):
                        a5 = pose_fea_conc_out[i]
                        np.savetxt('./Results/0922/re_data_1/cap/pose_fea_conc_%s_%d_%s.csv' % (epoch, l, i), a5, delimiter=',')



                    for i in range(pose_with_tem_out.shape[0]):
                        a6 = pose_with_tem_out[i]
                        np.savetxt('./Results/0922/capsule/pose_with_tem_%s_%d_%s.csv' % (epoch, l, i), a6, delimiter=',')

                    for i in range(h_out.shape[0]):
                        a7 = h_out[i]
                        np.savetxt('./Results/0922/capsule/h_%s_%d_%s.csv' % (epoch, l, i), a7, delimiter=',')

                    for i in range(rec_mode_out.shape[0]):
                        a8 = rec_mode_out[i]
                        np.savetxt('./Results/0922/capsule/rec_mode_%s_%d_%s.csv' % (epoch, l, i), a8, delimiter=',')

                    for i in range(inpt_tem_out.shape[0]):
                        a9 = inpt_tem_out[i]
                        np.savetxt('./Results/0922/capsule/inpt_tem_%s_%d_%s.csv' % (epoch, l, i), a9, delimiter=',')






            # delete training and validation data to save memory
            del self.train_gen
            del self.val_gen
            del self.model
            self.predict_model(self.job_dir)

    def predict_model(self, result_dir):

        self.test_generator = CryMat_Gen(self.test_data,
                                         self.test_tar,
                                         batch_size = self.batch_size,
                                         mode = 'test')
        self.build_predictor()

        # load weights
        weights_file = os.path.join(self.job_dir, 'last_model.hdf5')
        self.model.load_weights(weights_file)
        raw_preds = self.model.predict_generator(generator=self.test_generator,
                                                 use_multiprocessing=False)
        preds = reorder_predictions(raw_preds, len(self.test_data),tau = 1)
        np.save(os.path.join(result_dir, 'test_pred.npy'), preds)
        preds_placeholder = tf.placeholder(raw_preds.dtype,
                                           shape=raw_preds.shape)
        metric_vamp = self.vamp.metric_VAMP(None, preds_placeholder)
        metric_vamp2 = self.vamp.metric_VAMP2(None, preds_placeholder)
        with tf.Session() as sess:
            results = sess.run([metric_vamp, metric_vamp2],
                               feed_dict={preds_placeholder: raw_preds})
        np.savetxt(os.path.join(result_dir, 'test_eval.csv'),np.array(results), delimiter=',')

def reorder_predictions(raw_predictions, num_data, tau):
    """
    Reorder raw prediction array

    Parameters
    ----------
    raw_predictions: shape (num_data * (F - tau), num_atom, 2 * n_classes)
    predictions: shape (num_data, F, num_atom, n_classes)
    """
    if (raw_predictions.shape[0] % num_data != 0 or
            len(raw_predictions.shape) != 3 or
            raw_predictions.shape[2] % 2 != 0):
        raise ValueError('Bad format!')
    n_classes = raw_predictions.shape[2] // 2
    num_atom = raw_predictions.shape[1]
    raw_predictions = raw_predictions.reshape(num_data, -1, num_atom,
                                              n_classes * 2)
    assert np.allclose(raw_predictions[:, tau:, :, :n_classes],
                       raw_predictions[:, :-tau, :, n_classes:])
    predictions = np.concatenate([raw_predictions[:, :, :, :n_classes],
                                  raw_predictions[:, -tau:, :, n_classes:]],
                                 axis=1)
    return predictions


def load_keras_optimizer(model, filepath):
    """
    Load the state of optimizer.

    Parameters
    ----------
    optimizer: keras optimizer
      the optimizer for loading the state
    filepath: str
      the path of the pickle (.pkl) file that saves the optimizer state
    """
    with open(filepath, 'rb') as f:
        weight_values = pickle.load(f)
    model._make_train_function()
    model.optimizer.set_weights(weight_values)








