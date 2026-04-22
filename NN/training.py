import transformer
import torch
import torch.optim as optim
import torch.nn as nn


PATH = r'D:\Sentence pairs in English-Spanish - 2026-04-08.tsv'
MAX_SEQ_LEN = 64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open(PATH, 'r', encoding='utf-8') as f:
    lines = f.readlines()
eng_spa_pairs = [line.strip().split('\t') for line in lines if '\t' in line]

eng_sentences = [pair[1] for pair in eng_spa_pairs]
spa_sentences = [pair[3] for pair in eng_spa_pairs]

eng_sentences = [transformer.preprocess_sentence(sentence) for sentence in eng_sentences]
spa_sentences = [transformer.preprocess_sentence(sentence) for sentence in spa_sentences]

eng_word2idx, eng_idx2word =transformer.build_vocab(eng_sentences)
spa_word2idx, spa_idx2word = transformer.build_vocab(spa_sentences)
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
dataset = transformer.EngSpaDataset(eng_data, spa_data)
dataloader = transformer.DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=transformer.collate_fn,
)

model = transformer.Transformer(
    d_model=256,
    num_heads=4,
    d_ff=1024,
    num_layers=4,
    input_vocab_size=eng_vocab_size,
    target_vocab_size=spa_vocab_size,
    max_len=MAX_SEQ_LEN,
    dropout=0.1
)

model.to(device)

optimiser = optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, transformer.lr_lambda)
checkpoint = torch.load("tf2.pth", map_location=device)

model.load_state_dict(checkpoint["model_state"])
optimiser.load_state_dict(checkpoint["optimizer_state"])
scheduler.load_state_dict(checkpoint["scheduler_state"])

start_epoch = checkpoint["epoch"]
loss = checkpoint["loss"]
print(loss)
loss_function = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)

transformer.train(model, dataloader, loss_function, optimiser, scheduler, epochs=5)