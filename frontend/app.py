import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model  # type: ignore
from tkinter import Tk, Label, Text, Button, Frame, END
from attention_layer  import AttentionLayer
from tensorflow.keras.utils import custom_object_scope # type: ignore

# Load model đã lưu
encoder_model = load_model("models/encoder_model.h5")
with custom_object_scope({'AttentionLayer': AttentionLayer}):
    decoder_model = load_model("models/decoder_model.h5")

# Load tokenizer
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer_data = pickle.load(f)  # Load dictionary

# Truy xuất từng biến từ dictionary
target_word_index = tokenizer_data['target_word_index']
reverse_target_word_index = tokenizer_data['reverse_target_word_index']
reverse_source_word_index = tokenizer_data['reverse_source_word_index']


# Hàm tóm tắt văn bản
def decode_sequence(input_seq):
    e_out, e_h, e_c = encoder_model.predict(input_seq)

    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = target_word_index["sostok"]

    stop_condition = False
    decoded_sentence = ""
    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq] + [e_out, e_h, e_c])
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_token = reverse_target_word_index[sampled_token_index]

        if sampled_token != "eostok":
            decoded_sentence += " " + sampled_token

        if sampled_token == "eostok" or len(decoded_sentence.split()) >= 20:
            stop_condition = True

        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index

        e_h, e_c = h, c

    return decoded_sentence

# Giao diện ứng dụng
def summarize():
    input_text = text_input.get("1.0", END).strip()
    if not input_text:
        summary_label.config(text="⚠ Vui lòng nhập văn bản!", fg="red")
        return
    
    # Chuyển văn bản thành chuỗi số dựa trên từ điển
    input_seq = [[tokenizer_data['target_word_index'].get(word, 1)] for word in input_text.split()]  # 1 là token mặc định nếu từ không có trong từ điển
    input_seq = tf.keras.preprocessing.sequence.pad_sequences([input_seq], maxlen=30, padding="post")

    # Dự đoán tóm tắt
    summary = decode_sequence(input_seq)
    summary_label.config(text="📌 Tóm tắt:\n" + summary, fg="black")


# # Tạo cửa sổ giao diện
root = Tk()
root.title("📖 Ứng dụng Tóm tắt Văn bản")
root.geometry("600x400")
root.configure(bg="#E8F0FE")

# Khung chính
frame = Frame(root, bg="white", padx=20, pady=20, relief="raised", borderwidth=2)
frame.pack(pady=20)

Label(frame, text="✍ Nhập văn bản:", font=("Arial", 12, "bold"), bg="white").pack(anchor="w")

# Ô nhập văn bản
text_input = Text(frame, height=6, width=60, font=("Arial", 12), wrap="word", relief="solid", borderwidth=1)
text_input.pack(pady=5)

# Nút bấm với hiệu ứng hover
def on_enter(e):
    summarize_button.config(bg="#1565C0", fg="white")
def on_leave(e):
    summarize_button.config(bg="#1976D2", fg="white")

summarize_button = Button(frame, text="✨ Tóm tắt ngay", command=summarize, font=("Arial", 12, "bold"),
                          bg="#1976D2", fg="white", relief="raised", borderwidth=2, padx=10, pady=5)
summarize_button.pack(pady=10)

summarize_button.bind("<Enter>", on_enter)
summarize_button.bind("<Leave>", on_leave)

# Nhãn hiển thị kết quả
summary_label = Label(frame, text="", font=("Arial", 12), wraplength=500, justify="left", bg="white")
summary_label.pack(pady=10)

root.mainloop()
