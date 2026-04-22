import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import math
import re
import unicodedata

torch.manual_seed(23)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
MAX_SEQ_LEN = 64


class PositionalEmbedding(nn.Module):         #sinusoidal positional encoding

    def __init__(self, d_model, max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        pos_embed_matrix = torch.zeros(max_seq_len, d_model)
        token_pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pos_embed_matrix[:, 0::2] = torch.sin(token_pos * div_term)
        pos_embed_matrix[:, 1::2] = torch.cos(token_pos * div_term)

        pos_embed_matrix = pos_embed_matrix.unsqueeze(0).transpose(0, 1) # [seq_len, 1, d_model]

        self.register_buffer("pos_embed_matrix", pos_embed_matrix)

    def forward(self, x):
        return x + self.pos_embed_matrix[:x.size(1), :].transpose(0,1)  # [1, seq_len, d_model]
             # x -> [batch_size, seq_len, d_model]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=256, num_heads=4):
        super().__init__()
        assert d_model % num_heads == 0, 'Embedding size not compatible with num heads'

        self.d_v = d_model // num_heads
        self.d_k = self.d_v
        self.num_heads = num_heads

        self.W_q = nn.Linear(d_model, d_model) # transformacion de búsqueda/consultas
        self.W_k = nn.Linear(d_model, d_model) # transformacion de respuestas
        self.W_v = nn.Linear(d_model, d_model) # transformacion de significados
        self.W_o = nn.Linear(d_model, d_model) # mezclar info entre heads

    def forward(self, Q, K, V, mask=None):
        # Q = K = V = x (para decoder)
        # x -> [batch_size, seq_len, num_heads*d_k = d_model]
        # x -> [32, 64, 256]
        batch_size = Q.size(0)

        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Q -> K -> V -> [batch_size, num_heads, seq_len, d_k]
        # Q -> K -> V -> [32, 4, 64, 64]
        weighted_values, attention = self.scale_dot_product(Q, K, V, mask)
        weighted_values = weighted_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        # weighted_values -> [32,64,256]
        weighted_values = self.W_o(weighted_values)
        # weighted_values -> [32,64,256]
        return weighted_values, attention

    def scale_dot_product(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        #scores -> [32, 4, 64, 64]
        if mask is not None: # Para decoder
            scores = scores.masked_fill(mask == 0, -1e9)
        attention = F.softmax(scores, dim=-1)
        weighted_values = torch.matmul(attention, V)

        return weighted_values, attention


class PositionFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)  #W1 -> posibles características a considerar
        self.linear2 = nn.Linear(d_ff, d_model)  #W2 -> extracción de características esenciales

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


class EncoderSubLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.droupout1 = nn.Dropout(dropout)
        self.droupout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attention_score, _ = self.self_attn(x, x, x, mask)
        x = x + self.droupout1(attention_score) # actualizacion de embedding + contexto
        x = self.norm1(x)
        x = x + self.droupout2(self.ffn(x))
        return self.norm2(x)


class Encoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderSubLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderSubLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)


    def forward(self, x, encoder_output, target_mask=None, encoder_mask=None):
        attention_score, _ = self.self_attn(x, x, x, target_mask)
        x = x + self.dropout1(attention_score)
        x = self.norm1(x)

        encoder_attn, _ = self.cross_attn(x, encoder_output, encoder_output, encoder_mask)
        x = x + self.dropout2(encoder_attn)
        x = self.norm2(x)

        ff_output = self.feed_forward(x)
        x = x + self.dropout3(ff_output)
        return self.norm3(x)


class Decoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([DecoderSubLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, target_mask, encoder_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, target_mask, encoder_mask)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers,
                 input_vocab_size, target_vocab_size,
                 max_len=MAX_SEQ_LEN, dropout=0.1):
        super().__init__()
        self.encoder_embedding = nn.Embedding(input_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(target_vocab_size, d_model)
        self.pos_embedding = PositionalEmbedding(d_model, max_len)
        self.encoder = Encoder(d_model, num_heads, d_ff, num_layers, dropout)  #[32, 64, 256]
        self.decoder = Decoder(d_model, num_heads, d_ff, num_layers, dropout)  #[32, 64, 256]
        self.output_layer = nn.Linear(d_model, target_vocab_size, bias=False)
        self.output_layer.weight = self.decoder_embedding.weight               #[32, 64, 48000]

    def forward(self, source, target):
        source_mask, target_mask = self.mask(source, target)
        source = self.encoder_embedding(source) * math.sqrt(self.encoder_embedding.embedding_dim)
        source = self.pos_embedding(source)
        encoder_output = self.encoder(source, source_mask)
        target = self.decoder_embedding(target) * math.sqrt(self.decoder_embedding.embedding_dim)
        target = self.pos_embedding(target)
        output = self.decoder(target, encoder_output, target_mask, source_mask)
        return self.output_layer(output)

    def mask(self, source, target):
        # Encoder mask
        source_mask = (source != 0).unsqueeze(1).unsqueeze(2)
        # Padding mask
        target_pad_mask = (target != 0).unsqueeze(1).unsqueeze(2)

        seq_len = target.size(1)
        look_ahead_mask = torch.tril(
            torch.ones((seq_len, seq_len), device=target.device)
        ).bool()

        look_ahead_mask = look_ahead_mask.unsqueeze(0).unsqueeze(1)
        target_mask = target_pad_mask & look_ahead_mask

        return source_mask, target_mask



def preprocess_sentence(sentence):
    sentence = sentence.lower().strip()
    sentence = unicodedata.normalize('NFD', sentence)
    sentence = ''.join(c for c in sentence if unicodedata.category(c) != 'Mn')
    sentence = re.sub(r'[^a-z]+', ' ', sentence)

    # eliminar espacios múltiples
    sentence = re.sub(r'\s+', ' ', sentence).strip()
    return f"<sos> {sentence} <eos>"

def build_vocab(sentences):
    words = [word for sentence in sentences for word in sentence.split()]
    word_count = Counter(words)
    sorted_word_counts = sorted(word_count.items(), key=lambda x:x[1], reverse=True)
    word2idx = {word: idx for idx, (word, _) in enumerate(sorted_word_counts, 2)}
    word2idx['<pad>'] = 0
    word2idx['<unk>'] = 1
    idx2word = {idx: word for word, idx in word2idx.items()}
    return word2idx, idx2word


class EngSpaDataset(Dataset):
    def __init__(self, eng_data, spa_data):
        self.eng_data = eng_data
        self.spa_data = spa_data

    def __len__(self):
        return len(self.eng_data)

    def __getitem__(self, idx):
        return self.eng_data[idx], self.spa_data[idx]

def collate_fn(batch):
    eng_batch, spa_batch = zip(*batch)
    eng_batch = [seq[:MAX_SEQ_LEN].clone().detach() for seq in eng_batch]
    spa_batch = [seq[:MAX_SEQ_LEN].clone().detach() for seq in spa_batch]
    eng_batch = torch.nn.utils.rnn.pad_sequence(eng_batch, batch_first=True, padding_value=0)
    spa_batch = torch.nn.utils.rnn.pad_sequence(spa_batch, batch_first=True, padding_value=0)
    return eng_batch, spa_batch


def train(model, dataloader, loss_function, optimiser,scheduler, epochs):
    accumulation_steps = 2  # 8 / 4  (batch 32)
    model.train()
    best_loss = float('inf')
    for epoch in range(epochs):
        total_loss = 0
        optimiser.zero_grad()
        for i, (eng_batch, spa_batch) in enumerate(dataloader):
            eng_batch = eng_batch.to(device)
            spa_batch = spa_batch.to(device)
            target_input = spa_batch[:, :-1]  # (shifted right)
            target_output = spa_batch[:, 1:].contiguous().view(-1) #[32 * 64]
            output = model(eng_batch, target_input)
            output = output.view(-1, output.size(-1)) #output -> [32 * 64, 48000]
            loss = loss_function(output, target_output)
            loss = loss / accumulation_steps
            loss.backward()

            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(dataloader):
                optimiser.step()
                scheduler.step()
                optimiser.zero_grad()

            total_loss += loss.item() * accumulation_steps

        avg_loss = total_loss / len(dataloader)
        print(f'Epoch: {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}')
        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimiser.state_dict(),
                "loss": avg_loss,
                "scheduler_state": scheduler.state_dict()
            }
            torch.save(checkpoint, "tf2.pth")

d_model = 256
warmup_steps = 1000

def lr_lambda(step):
    step = max(step, 1)
    return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))

PATH = r'D:\Sentence pairs in English-Spanish - 2026-04-08.tsv'

if __name__ == "__main__":
    with open(PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    eng_spa_pairs = [line.strip().split('\t') for line in lines if '\t' in line]

    eng_sentences = [pair[1] for pair in eng_spa_pairs]
    spa_sentences = [pair[3] for pair in eng_spa_pairs]

    eng_sentences = [preprocess_sentence(sentence) for sentence in eng_sentences]
    spa_sentences = [preprocess_sentence(sentence) for sentence in spa_sentences]

    eng_word2idx, eng_idx2word = build_vocab(eng_sentences)
    spa_word2idx, spa_idx2word = build_vocab(spa_sentences)
    eng_vocab_size = len(eng_word2idx)
    spa_vocab_size = len(spa_word2idx)


    eng_data = [
        [eng_word2idx.get(word, eng_word2idx['<unk>']) for word in sentence.split()]
        for sentence in eng_sentences
    ]

    spa_data = [
        [spa_word2idx.get(word, spa_word2idx['<unk>']) for word in sentence.split()]
        for sentence in spa_sentences
    ]

    eng_data = [torch.tensor(seq) for seq in eng_data]
    spa_data = [torch.tensor(seq) for seq in spa_data]

    BATCH_SIZE = 16
    dataset = EngSpaDataset(eng_data, spa_data)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )
    model = Transformer(d_model=256, num_heads=4, d_ff=1024, num_layers=4,
                        input_vocab_size=eng_vocab_size, target_vocab_size=spa_vocab_size,
                        max_len=MAX_SEQ_LEN, dropout=0.1)
    model = model.to(device)
    loss_function = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    optimiser = optim.Adam(model.parameters(),lr=1.0, betas=(0.9, 0.98),eps=1e-9)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)
    train(model, dataloader, loss_function, optimiser, scheduler,epochs = 5)
