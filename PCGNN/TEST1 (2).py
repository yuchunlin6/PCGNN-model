

import tensorflow.compat.v1 as tf
#tf.experimental.output_all_intermediates(True)
tf.disable_eager_execution()
#tf.reset_default_graph()
import numpy as np
import pandas as pd





ind = tf.range(1, 7, 5, dtype = tf.float32)

a = tf.math.log(ind)
b = tf.exp(a)
ind1 = tf.reshape(ind, (-1, 1))
ind2 = tf.tile(ind1, [1,2])
ind3 = tf.reshape(ind2, (-1,))

sess = tf.Session()

sess.run(tf.global_variables_initializer())
cur_D = sess.run(a)
cur_D1 = sess.run(b)
cur_D2 = sess.run(ind2)
cur_D3 = sess.run(ind3)

print("A")


