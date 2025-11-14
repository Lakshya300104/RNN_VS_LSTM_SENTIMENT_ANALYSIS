import tensorflow as tf
print("GPUs Available:", tf.config.list_physical_devices("GPU"))

tf.debugging.set_log_device_placement(True)

# Test operation
a = tf.constant([[1.0, 2.0]])
b = tf.constant([[3.0, 4.0]])
c = tf.matmul(a, b, transpose_b=True)
print("Result:", c)
