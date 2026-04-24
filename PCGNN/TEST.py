

import tensorflow.compat.v1 as tf
tf.experimental.output_all_intermediates(True)
tf.disable_eager_execution()
import numpy as np
import pandas as pd


a = 0
b = 0
c = a|b


sess = tf.Session()

X = tf.placeholder(tf.float32, shape = (None, 51), name="a")
Y = tf.placeholder(tf.float32, shape = (None, 51), name="b")

dist_mats = tf.squared_difference(X, Y)
dist_mats = tf.sqrt(dist_mats)
dist_mats = tf.transpose(dist_mats, (1,0))
batch_size, max_time = tf.shape(X)[0], tf.shape(X)[1]

d_array = tf.TensorArray(tf.float32, size=max_time * max_time, clear_after_read=False)
d_array = d_array.unstack(dist_mats)  # read(t) returns an [N,] array at t timestep

D = tf.TensorArray(tf.float32, size=(max_time + 1) * (max_time + 1), clear_after_read=False)

D = D.write(0, tf.zeros(shape=(batch_size,)))

# initalize
def cond_boder(idx, res):
    return idx < max_time + 1


def body_border_x(idx, res):
    res = res.write(tf.to_int32(idx * (max_time + 1)), 10000 * tf.ones(shape=(batch_size,)))
    return idx + 1, res


def body_border_y(idx, res):
    res = res.write(tf.to_int32(idx), 10000 * tf.ones(shape=(batch_size,)))
    return idx + 1, res


_, D = tf.while_loop(cond_boder, body_border_x, (1, D))
_, D1 = tf.while_loop(cond_boder, body_border_y, (1, D))
e1 = D1.stack()

def cond(idx, res):
    return idx < (max_time + 1) * (max_time + 1)


def body(idx, res):
    i = tf.to_int32(tf.divide(idx, max_time + 1))
    j = tf.mod(tf.to_int32(idx), max_time + 1)

    def f1():
        dt = d_array.read(i * (max_time + 1) + j - max_time - i - 1)
        min_v = tf.minimum(res.read((i - 1) * (max_time + 1) + j), res.read(i * (max_time + 1) + j - 1))
        min_v = tf.minimum(min_v, res.read((i - 1) * (max_time + 1) + j - 1))
        return res.write(idx, min_v + dt)

    def f2():
        return res

    a = tf.less(i, 1)
    b = tf.less(j, 1)
    c = a | b
    res = tf.cond(a | b,
                  true_fn=f2,
                  false_fn=f1)
    return idx + 1, res


_, D2 = tf.while_loop(cond, body, (0, D1))

D2 = D2.stack()
D3 = tf.reshape(D2, (max_time + 1, max_time + 1, batch_size))  # [T+1, T+1, N]

#re = tf.transpose(D, (2, 0, 1))
res = tf.matrix_diag_part(D3)

loss = tf.reduce_mean(res, -1)

pre = pd.read_csv('/data1/1-PDOS_Case/3-Models/2_multi_cluster_capsules/1205/multi_cluster_caps_1.31/Results/pre_data/pre_data_75-0.csv', header = None)
real = pd.read_csv('/data1/1-PDOS_Case/3-Models/2_multi_cluster_capsules/1205/multi_cluster_caps_1.31/Results/pre_data/real_data_0-0.csv', header = None)

pre = np.array(pre).reshape(-1)
real = np.array(real).reshape(-1)

x = pre[:510].reshape(10, 51)
y = real[:510].reshape(10, 51)

feed_dict = {X: x, Y: y}
cur_D = sess.run(loss, feed_dict=feed_dict)




print("A")


