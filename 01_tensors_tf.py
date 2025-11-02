# pip install tensorflow
import tensorflow as tf

# TensorFlow 2: eager execution is enabled by default
print("Eager execution:", tf.executing_eagerly())

# 1) Tensor creation
a = tf.constant([[1, 2], [3, 4]], dtype=tf.int32)
b = tf.ones((2, 2), dtype=tf.int32)
print("a:\n", a.numpy())
print("b:\n", b.numpy())

# 2) Tensor manipulation
c = a + b
d = tf.transpose(c)
print("c (a+b):\n", c.numpy())
print("d (transpose):\n", d.numpy())

# 3) Computation graph via tf.function
@tf.function
def matmul_and_sum(x, y):
    z = tf.matmul(x, y)
    return tf.reduce_sum(z)

# Call the function: first call traces and creates a graph
res = matmul_and_sum(tf.cast(a, tf.float32), tf.cast(b, tf.float32))
print("matmul_and_sum result:", res.numpy())

# 4) Demonstrate dynamic computation under eager mode
x = tf.Variable(0.0)
for i in range(3):
    x.assign_add(tf.constant(1.0))
    print(f"i={i}, x={x.numpy()}")


