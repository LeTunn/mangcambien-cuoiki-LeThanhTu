import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer, Dropout, Conv1D, Flatten, Reshape, MaxPooling1D
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

# 1. Khai báo giấy thông hành cho Focal Loss
@tf.keras.utils.register_keras_serializable()
def focal_loss_custom(y_true, y_pred):
    gamma = 2.
    alpha = 0.25
    pt_1 = tf.where(tf.equal(y_true, 1), y_pred, tf.ones_like(y_pred))
    pt_0 = tf.where(tf.equal(y_true, 0), y_pred, tf.zeros_like(y_pred))
    return -K.mean(alpha * K.pow(1. - pt_1, gamma) * K.log(pt_1 + K.epsilon())) - K.mean((1 - alpha) * K.pow(pt_0, gamma) * K.log(1. - pt_0 + K.epsilon()))

# 2. Khai báo giấy thông hành cho Attention
@tf.keras.utils.register_keras_serializable()
class Attention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(name='att_weight', shape=(input_shape[-1], 1), initializer='random_normal', trainable=True)
        self.b = self.add_weight(name='att_bias', shape=(input_shape[1], 1), initializer='zeros', trainable=True)
        super(Attention, self).build(input_shape)
    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)
    def get_config(self):
        config = super(Attention, self).get_config()
        return config

# 3. Cấu trúc Mô hình
model = Sequential()
model.add(InputLayer(input_shape=(input_length, ), name='x_input'))

# Ép Keras tự động tính chiều không gian với -1
model.add(Reshape((-1, 13)))

model.add(Conv1D(8, kernel_size=3, activation='relu', padding='same'))
model.add(MaxPooling1D(pool_size=2, padding='same'))

# Chèn Attention 
model.add(Attention())

model.add(Dense(32, activation='relu'))
model.add(Dropout(0.25))
model.add(Dense(classes, activation='softmax', name='y_pred'))

# 4. Compile mô hình
opt = Adam(learning_rate=0.005)
model.compile(loss=focal_loss_custom, optimizer=opt, metrics=['accuracy'])

# Đóng gói dữ liệu (Batching)
BATCH_SIZE = 32
train_dataset = train_dataset.batch(BATCH_SIZE, drop_remainder=False)
validation_dataset = validation_dataset.batch(BATCH_SIZE, drop_remainder=False)

# 5. Bắt đầu Train 100 vòng
model.fit(train_dataset, epochs=100, validation_data=validation_dataset, verbose=2, callbacks=callbacks)