import tensorflow as tf
from tensorflow.keras.layers import Layer # type: ignore
from tensorflow.keras import backend as K # type: ignore


class AttentionLayer(Layer):
    """
    This class implements Bahdanau attention.
    """

    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        assert isinstance(input_shape, list)
        encoder_dim = input_shape[0][2]  # Kích thước hidden của encoder
        decoder_dim = input_shape[1][2]  # Kích thước hidden của decoder

        self.W_a = self.add_weight(name='W_a',
                                   shape=(encoder_dim, encoder_dim),
                                   initializer='uniform',
                                   trainable=True)
        self.U_a = self.add_weight(name='U_a',
                                   shape=(decoder_dim, encoder_dim),
                                   initializer='uniform',
                                   trainable=True)
        self.V_a = self.add_weight(name='V_a',
                                   shape=(encoder_dim, 1),
                                   initializer='uniform',
                                   trainable=True)

        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs, verbose=False):
        """
        inputs: [encoder_output_sequence, decoder_output_sequence]
        """
        assert isinstance(inputs, list)
        encoder_out_seq, decoder_out_seq = inputs

        # Lấy số bước thời gian
        T_enc = encoder_out_seq.shape[1]
        T_dec = decoder_out_seq.shape[1]

        # Tính toán attention scores
        W_a_dot_s = K.dot(encoder_out_seq, self.W_a)  # Shape: (batch_size, T_enc, encoder_dim)
        U_a_dot_h = K.dot(decoder_out_seq, self.U_a)  # Shape: (batch_size, T_dec, encoder_dim)

        # Mở rộng U_a_dot_h để khớp với số bước thời gian của encoder
        U_a_dot_h = K.expand_dims(U_a_dot_h, axis=2)  # (batch_size, T_dec, 1, encoder_dim)
        U_a_dot_h = K.tile(U_a_dot_h, [1, 1, T_enc, 1])  # (batch_size, T_dec, T_enc, encoder_dim)

        # Mở rộng W_a_dot_s để có thể cộng với U_a_dot_h
        W_a_dot_s = K.expand_dims(W_a_dot_s, axis=1)  # (batch_size, 1, T_enc, encoder_dim)
        W_a_dot_s = K.tile(W_a_dot_s, [1, T_dec, 1, 1])  # (batch_size, T_dec, T_enc, encoder_dim)

        # Tính attention scores
        e_ij = K.tanh(W_a_dot_s + U_a_dot_h)  # (batch_size, T_dec, T_enc, encoder_dim)
        e_ij = K.dot(e_ij, self.V_a)  # (batch_size, T_dec, T_enc, 1)
        e_ij = K.squeeze(e_ij, axis=-1)  # (batch_size, T_dec, T_enc)
        e_ij = K.softmax(e_ij, axis=-1)  # Chuẩn hóa theo encoder step

        # Tính context vector
        context_vector = K.batch_dot(e_ij, encoder_out_seq)  # (batch_size, T_dec, encoder_dim)

        return context_vector, e_ij

    def compute_output_shape(self, input_shape):
        return [
            (input_shape[1][0], input_shape[1][1], input_shape[0][2]),  # context vector
            (input_shape[1][0], input_shape[1][1], input_shape[0][1])  # attention weights
        ]
