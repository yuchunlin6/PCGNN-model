

import tensorflow.compat.v1 as tf
#tf.experimental.output_all_intermediates(True)
tf.disable_eager_execution()
#tf.reset_default_graph()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def batch_distance(X, Y, metric="L1"):

    assert metric == "L1", "wrong metric value !"

    N, T1, d = tf.shape(X)[0], tf.shape(X)[1], tf.shape(X)[2]
    T2 = tf.shape(Y)[1]

    X = tf.reshape(tf.tile(X, [1, 1, T2]), (N,T1*T2, d))
    Y = tf.reshape(tf.tile(Y, [1, T1, 1]), (N,T1*T2, d))

    res = tf.math.square(X-Y)
    res = tf.reduce_sum(res, axis=-1)
    res = tf.cast(tf.reshape(res, [N, T1, T2]), tf.float32)

    raw_res = tf.math.abs(X-Y)
    raw_res = tf.reduce_sum(raw_res, axis=-1)
    raw_res = tf.cast(tf.reshape(raw_res, [N, T1, T2]), tf.float32)

    return res, raw_res


X = tf.placeholder(tf.float32, shape = (None, 51, 1), name="a")
Y = tf.placeholder(tf.float32, shape = (None, 51, 1), name="b")

N, T1 = tf.shape(X)[0], tf.shape(X)[1]
T2 = tf.shape(Y)[1]

#  获取欧式距离矩阵
delta_matrix, raw_delta_matrix = batch_distance(X, Y, metric="L1")

delta_matrix1 = tf.reshape(delta_matrix, (N, -1))
delta_matrix1 = tf.transpose(delta_matrix1, (1, 0))
d_array = tf.TensorArray(tf.float32, size=(T1*T2), clear_after_read=False)
d_array = d_array.unstack(delta_matrix1)
r_matrix7 = d_array.stack()

r_array = tf.TensorArray(tf.float32, size=(T1+1)*(T2+1), clear_after_read=False)
r_array = r_array.write(0, tf.zeros(shape=(N, )))

#r_array = tf.transpose(r_array, [1, 0])


def cond_boder_x(idx, array):
    return idx < T1+1

def cond_boder_y(idx, seq_len):
    return idx < T2+1

def body_border_x(idx, array):
    array = array.write(tf.cast(idx*(T2+1), tf.int32), 1e8*tf.ones(shape=(N, )))
    return idx+1, array

def body_border_y(idx, array):
    array = array.write(tf.cast(idx, tf.int32), 1e8*tf.ones(shape=(N, )))
    return idx+1, array

_, r_array = tf.while_loop(cond_boder_x, body_border_x, (1, r_array))
_, r_array = tf.while_loop(cond_boder_y, body_border_y, (1, r_array))


def cond(idx, array):
    return idx < (T1+1) * (T2+1)

def body(idx, array):
    i = tf.cast(tf.divide(idx, T2+1), tf.int32)  # 行号
    j = tf.math.floormod(tf.cast(idx, tf.int32), T2+1)  # 列号

    def inner_func_v1():
        """ Parallel Tacotron2's version """
        gamma = 0.001
        warp = 0

        b = (array.read((i-1)*(T2+1)+(j-1)))
        a = (warp+array.read((i-1)*(T2+1)+(j)))
        c = (warp+array.read((i)*(T2+1)+(j-1)))

        a /= -gamma
        b /= -gamma
        c /= -gamma

        # maximum, minimum
        max1 = tf.math.maximum(a, b)
        max2 = tf.math.maximum(max1, c)

        z1 = (a - max2)
        z2 = (b - max2)
        z3 = (c - max2)

        #z1 = -1./gamma * (array.read((i-1)*(T2+1)+(j-1)) + r_array.read((i-1)*(T2+1)+(j-1)))
        #z2 = -1./gamma * (warp+array.read((i-1)*(T2+1)+(j)) + r_array.read((i-1)*(T2+1)+(j)))
        #z3 = -1./gamma * (warp+array.read((i)*(T2+1)+(j-1)) + r_array.read((i)*(T2+1)+(j-1)))
        soft_min_value = -gamma * (tf.math.reduce_logsumexp([z1, z2, z3], axis=0)+ max2)
        #mn = delta_matrix[:, j-1, j-1]
        mn = d_array.read(i * (T2 + 1)+j - T2 - i - 1)
        #mn = tf.squeeze(mn, -1)
        #mn = tf.gather_nd(delta_matrix,[0,(i-1),(j-1)])
        #mn = tf.map_fn(tf.diag_part, delta_matrix, parallel_iterations = N)
        soft_min_value = mn + soft_min_value
        r_value = tf.cast(soft_min_value, tf.float32)

        return array.write(idx, tf.cast(r_value, tf.float32))

    def outer_func():

        return array

    array = tf.cond(tf.less(i, 1) | tf.less(j, 1),
        true_fn=outer_func,
        false_fn=inner_func_v1)

    return idx+1, array

_, r_array = tf.while_loop(cond, body, (0, r_array))
r_matrix = r_array.stack()

r_matrix = tf.transpose(r_matrix, [1, 0])
#  最终的soft-DTW距离
r_matrix1 = tf.reshape(r_matrix, (N, T1+1, T2+1))
#r_matrix1 = tf.transpose(r_matrix1, [2, 0, 1])
r_matrix_v1 = tf.identity(tf.cast(r_matrix1, tf.float32), "r_matrix_v1")
out = r_matrix1[:, -1, -1]
#re = tf.transpose(D, (2, 0, 1))
res = tf.matrix_diag_part(r_matrix_v1)

loss = tf.reduce_mean(out, -1)

pre = pd.read_csv('/data1/1-PDOS_Case/3-Models/2_multi_cluster_capsules/1205/multi_cluster_caps_1.31/Results/pre_data/pre_data_0-0.csv', header = None)
real = pd.read_csv('/data1/1-PDOS_Case/3-Models/2_multi_cluster_capsules/1205/multi_cluster_caps_1.31/Results/pre_data/real_data_0-0.csv', header = None)

pre = np.array(pre).reshape(-1)
real = np.array(real).reshape(-1)

x = pre[:51000].reshape(1000, 51, 1)
y = real[:51000].reshape(1000, 51, 1)


sess = tf.Session()
feed_dict = {X: x, Y: y}
sess.run(tf.global_variables_initializer())
cur_D = sess.run(delta_matrix, feed_dict=feed_dict)
cur_dtw = sess.run(out, feed_dict=feed_dict)
loss1 = sess.run(r_matrix7, feed_dict=feed_dict)

cur_dtw = np.mean(cur_dtw)
data = np.array(cur_D)
cur_dtw = np.array(cur_dtw)
confuse_matrix = data[1]
cur_dtw2 = cur_dtw[0]
res1 = np.diagonal(confuse_matrix)
#dtw_1 = cur_dtw2[51, 51]

res1_mean = np.mean(res1)
#dtw_1_mean = dtw_1[-1]
mae = np.mean(np.abs(x[0].reshape(-1) - y[0].reshape(-1)))

plt.plot(res1, "g")
#plt.plot(dtw_1, "y")
plt.plot(x[1].reshape(-1), "r")
plt.plot(y[1].reshape(-1), "b")
plt.show()


ax = plt.subplot(111)
plt.imshow(confuse_matrix, origin='lower', interpolation='nearest')
#labels = ['a', 'b', 'c', 'd', 'e', 'g', 'h', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 'u', 'v', 'w', 'y', 'z']
#plt.xticks(range(20))
#plt.yticks(range(20))
#ax.set_xticklabels(labels)
#ax.set_yticklabels(labels)
plt.show()


print("A")


