

import tensorflow.compat.v1 as tf
#tf.experimental.output_all_intermediates(True)
tf.disable_eager_execution()
import pandas as pd
import numpy as np
import os

sess = tf.Session()

X = tf.placeholder(tf.float32, shape = (None, 51), name="a")
Y = tf.placeholder(tf.float32, shape = (None, 51), name="b")




def tf_dtw_batch(X, Y, data_format='NWC'):
    '''
        X: [x1, x2, x3] (N,T,d) Y: [y1, y2, y3] (N,T,d)
        returns the accumulated matrix D
        D[len_x, len_y] is the DTW distance between x and y
    '''

    # X, Y : [N, T, d]
    # dist_mats = tf_l2norm_distmat_batch(X, Y, data_format=data_format) # [T*T, N]
    dist_mats = tf.squared_difference(X, Y)
    dist_mats = tf.sqrt(dist_mats)
    dist_mats = tf.transpose(dist_mats, (1, 0))
    batch_size, max_time = tf.shape(X)[0], tf.shape(X)[1]

    d_array = tf.TensorArray(tf.float32, size=max_time * max_time, clear_after_read=False)
    d_array = d_array.unstack(dist_mats)  # read(t) returns an [N,] array at t timestep

    D = tf.TensorArray(tf.float32, size=(max_time + 1) * (max_time + 1), clear_after_read=False)
    D = D.write(0, tf.zeros(shape=(batch_size,)))

    # initalize
    def cond_boder(idx, res):
        return idx < max_time + 1

    def body_border_x(idx, res):
        res = res.write(tf.cast(idx * (max_time + 1), tf.int32), 10000 * tf.ones(shape=(batch_size,)))
        return idx + 1, res

    def body_border_y(idx, res):
        res = res.write(tf.cast(idx, tf.int32), 10000 * tf.ones(shape=(batch_size,)))
        return idx + 1, res

    _, D = tf.while_loop(cond_boder, body_border_x, (1, D))
    _, D = tf.while_loop(cond_boder, body_border_y, (1, D))

    def cond(idx, res):
        return idx < (max_time + 1) * (max_time + 1)

    def body(idx, res):
        i = tf.cast(tf.divide(idx, max_time + 1), tf.int32)
        j = tf.mod(tf.cast(idx, tf.int32), max_time + 1)

        def f1():
            dt = d_array.read(i * (max_time + 1) + j - max_time - i - 1)
            min_v = tf.minimum(res.read((i - 1) * (max_time + 1) + j), res.read(i * (max_time + 1) + j - 1))
            min_v = tf.minimum(min_v, res.read((i - 1) * (max_time + 1) + j - 1))
            out = res.write(idx, min_v + dt)
            return out

        def f2():
            return res

        res = tf.cond(tf.less(i, 1) | tf.less(j, 1),
                      true_fn=f2,
                      false_fn=f1)
        return idx + 1, res

    _, D = tf.while_loop(cond, body, (0, D))

    D = D.stack()
    D = tf.reshape(D, (max_time + 1, max_time + 1, batch_size))  # [T+1, T+1, N]
    r_matrix_v1 = tf.identity(tf.cast(D, tf.float32), "r_matrix_v1")

    re = tf.transpose(D, (2, 0, 1))
    res = tf.matrix_diag_part(re)

    loss = tf.reduce_mean(res, -1)

    return loss

dis = tf_dtw_batch(X, Y)

pre = pd.read_csv('/data1/1-PDOS_Case/3-Models/2_multi_cluster_capsules/1205/multi_cluster_caps_1.31/Results/pre_data/pre_data_75-0.csv', header = None)
real = pd.read_csv('/data1/1-PDOS_Case/3-Models/2_multi_cluster_capsules/1205/multi_cluster_caps_1.31/Results/pre_data/real_data_0-0.csv', header = None)

pre = np.array(pre).reshape(-1)
real = np.array(real).reshape(-1)

x = pre[:510].reshape(10, 51)
y = real[:510].reshape(10, 51)

#x = tf.convert_to_tensor(x)
#y = tf.convert_to_tensor(y)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
env_config = tf.ConfigProto(log_device_placement=False, allow_soft_placement=False)
env_config.gpu_options.per_process_gpu_memory_fraction = 0.45
with tf.Session(config=env_config) as sess:
    feed_dict = {X: x, Y: y}
    cur_D = sess.run(dis, feed_dict=feed_dict)




print("A")


