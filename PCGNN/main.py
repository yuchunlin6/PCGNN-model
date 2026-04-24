"""
This is the capsule spectral model for PDOS property prediction and material generation.
The cs-model consist of two part:
            1. Predictor: Predict property based on material representation
               and multi-dimensional descriptors;

            2. Designer: Inverse generate material samples with fixed representation
               based on learned params by predictor

Starting time: 2022.05.03
"""

from __future__ import print_function
from __future__ import division

import math

from absl import flags
import os
#os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import pickle
import numpy as np
import pandas as pd
import json
import gzip
from pymatgen.core import Structure
from crytall_pro.crystal import CrystalGraph
from models.forward_predictor import Forward_predictor
from models.atom_capsules import MatRep
from models import cap_enc
from crytall_pro.graph import GaussianDistance
from Configs import *
import warnings
warnings.filterwarnings('ignore')
# GPU SETTING
import tensorflow as tf
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    # Restrict Tensorflow to only allocate 1GB of memory on the first GPU
    try:
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=8000)])
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(len(gpus), 'Physical GPUs, ', len(logical_gpus), 'Logical GPUs')
    except RuntimeError as e:
        # Virtual devices must be set before GPUs have been initialized
        print(e)


crystal_graph = CrystalGraph(
    bond_converter = GaussianDistance(centers=np.linspace(0, 6, 100),
                                      width=0.5), cutoff=6.0)
# DATA LOADING
#bandgap_data = pd.read_csv('../mulit_clu_elec_9_17 (single_number)/cifdata_3402/id_prop.csv')
bandgap_data = pd.read_excel('../mulit_clu_elec_1_9/pie_x_newdebug.xlsx')
#bg_data = np.array(bg_data)
pie_xx = bandgap_data['pie_xx']
pie_yx = bandgap_data['pie_yx']
pie_zx = bandgap_data['pie_zx']
bg_data = bandgap_data[['pie_xx','pie_yx','pie_zx']].values.tolist()
ids = bandgap_data['id']
structure_data = []
bg_data2=[]
v=0
for i in ids:
    #with open('../Model_YCY/0-dataset/1-mc2d/0-ciffile/'+i + '.cif','r') as f:
        #data = f.read()
    #a = Structure.from_file(os.path.join('../Model_YCY/0-dataset/1-mc2d/0-ciffile/'+ i + '.cif'))
    #a = structures = Structure.from_str("\n".join(data), "CIF")
    with open(os.path.join('../mulit_clu_elec_1_9/pie_list', i + '.cif'),'r') as f:
        a=f.read()
    a = Structure.from_str(a, "cif")
    if np.abs(a.lattice.alpha-90)<0.1 and np.abs(a.lattice.beta-90)<0.1 and np.abs(a.lattice.gamma-120)<0.1:
        lattice_matrix = np.array(a.lattice.matrix)
        vec_a = lattice_matrix[0]
        vec_b = lattice_matrix[1]
        vec_c = lattice_matrix[2]
        d_1 = vec_a + vec_b
        d_2 = vec_a - vec_b
        d_3 = vec_c
        e_x = d_1 / np.linalg.norm(d_1)
        e_y = d_2 / np.linalg.norm(d_2)
        e_z = d_3 / np.linalg.norm(d_3)
        R = np.array([e_x, e_y, e_z]).T
        lattice_matrix_old = lattice_matrix.T
        lattice_matrix_new = np.linalg.inv(R) @ lattice_matrix_old
        lattice_matrix_new = lattice_matrix_new.T
        new_structure = Structure(lattice=lattice_matrix_new, species=a.species, coords=a.frac_coords)
        structure_data.append(new_structure)
    elif np.abs(a.lattice.alpha-90)<0.1 and np.abs(a.lattice.beta-90)<0.1 and np.abs(a.lattice.gamma-90)<0.1 :
        lattice_matrix = np.array(a.lattice.matrix)
        new_structure = Structure(lattice=lattice_matrix, species=a.species, coords=a.frac_coords)
        structure_data.append(new_structure)

    else:
        structure_data.append(a)
    bg_data2.append(bg_data[v])
    v+=1
bg_data2=np.array(bg_data2)
print('All structures in mp.2019.04.01.json contain %d structures' % len(structure_data))
print('ALL DATA ARE SUCCESSFULLY PREPARED')

print('---NUMBER OF DATAs ARE:---', len(ids ))
print('---ALL DATA ARE SUCCESSFULLY PREPARED---')


def main(_):
    FLAGS = tf.compat.v1.app.flags.FLAGS  # pylint: disable=invalid-name,redefined-outer-name
    config = FLAGS
    FLAGS.__dict__['config'] = config

    model_dict = cap_enc.get(FLAGS)
    cap_model = model_dict.model

    if FLAGS.use_gpu:
        # added to control the gpu memory
        with tf.compat.v1.Session() as sess:
            pre_model = Forward_predictor(sess, MatRep_model=MatRep, Cap_model=cap_model,
                                          cry_graph=crystal_graph, str_data=structure_data,
                                          bg_data=bg_data2, batch_size=FLAGS.batch_size,
                                          learning_rate=FLAGS.lr, n_epoch=FLAGS.training_epoch)
            if FLAGS.phase == 'train':
                pre_model.train_model()
            elif FLAGS.phase == 'test':
                pre_model.predict_model(FLAGS.job_dir)
            else:
                print('[!]Unknown phase')
                exit(0)
    else:
        print("CPU\n")
        with tf.compat.v1.Session() as sess:
            pre_model = Forward_predictor(sess, MatRep_model=MatRep, Cap_model=cap_model,
                                          cry_graph=crystal_graph, str_data=crystal_cif,
                                          bg_data=phdos, batch_size=FLAGS.batch_size,
                                          learning_rate=FLAGS.lr, n_epoch=FLAGS.training_epoch)
            if FLAGS.phase == 'train':
                pre_model.train_model()
            elif FLAGS.phase == 'test':
                pre_model.predict_model(FLAGS.job_dir)
            else:
                print('[!]Unknown phase')
                exit(0)



if __name__ == '__main__':
    FLAGS = flags.FLAGS
    #os.environ['CUDA_VISIBLE_DEVICES'] = str(FLAGS.gpu)
    tf.compat.v1.app.run()

