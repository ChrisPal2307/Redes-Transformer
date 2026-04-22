import transformer
import torch

MAX_SEQ_LEN = 64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PATH = r'D:\Sentence pairs in English-Spanish - 2026-04-08.tsv'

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

def sentence_to_indices(sentence, word2idx):
    return [word2idx.get(word, word2idx['<unk>']) for word in sentence.split()]

def indices_to_sentence(indices, idx2word):
    return ' '.join([idx2word[idx] for idx in indices if idx in idx2word and idx2word[idx] != '<pad>'])

def translate_sentence(model, sentence, eng_word2idx, spa_idx2word, max_len=MAX_SEQ_LEN, device='cpu'):
    model.eval()
    sentence = transformer.preprocess_sentence(sentence)
    input_indices = sentence_to_indices(sentence, eng_word2idx)
    input_tensor = torch.tensor(input_indices).unsqueeze(0).to(device)

    tgt_indices = [spa_word2idx['<sos>']]
    tgt_tensor = torch.tensor(tgt_indices).unsqueeze(0).to(device)

    #inferencia:
    with torch.no_grad():
        for _ in range(max_len):
            output = model(input_tensor, tgt_tensor)
            output = output.squeeze(0)
            next_token = output.argmax(dim=-1)[-1].item()
            tgt_indices.append(next_token)
            tgt_tensor = torch.tensor(tgt_indices).unsqueeze(0).to(device)
            if next_token == spa_word2idx['<eos>']:
                break

    return indices_to_sentence(tgt_indices, spa_idx2word)

def evaluate_translations(model, sentences, eng_word2idx, spa_idx2word, max_len=MAX_SEQ_LEN, device='cpu'):
    for sentence in sentences:
        translation = translate_sentence(model, sentence, eng_word2idx, spa_idx2word, max_len, device)
        print(f'Input sentence: {sentence}')
        print(f'Traducción: {translation}')
        print()

test_sentences = [
    "Hello, how are you?",
    "Good morning",
    "Good night",

    "I am learning artificial intelligence",
    "She is reading a book",
    "They are playing soccer",

    "The translator is working correctly",
    "This model is learning very fast",
    "I like programming and machine learning",

    "Artificial intelligence is transforming the world in many ways",
    "Tomorrow will be a very important day for the project",

    "Can you help me with this problem?",
    "What is your name?",
    "Where are you going?",

    "I love this!",
    "I really love this!",
    "I do not like this at all",
]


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

model.load_state_dict(torch.load("tf2.pth", map_location=device)["model_state"])
model.to(device)

evaluate_translations(model, test_sentences, eng_word2idx, spa_idx2word, max_len=MAX_SEQ_LEN, device=device)

