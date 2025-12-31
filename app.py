from flask import Flask, render_template, request
from nltk.corpus import movie_reviews
from nltk import FreqDist  # Keep this
from collections import defaultdict
import nltk
import string
nltk.download('movie_reviews', quiet=True)

app = Flask(__name__)

# Get all words from the corpus
words = list(movie_reviews.words())

# ✅ Manually create bigrams
bigram_list = [(words[i], words[i+1]) for i in range(len(words) - 1)]
bigram_freq = FreqDist(bigram_list)

# Also get word frequency (unigrams)
word_freq = FreqDist(words)

def get_top_predictions(word, top_n=5):
    candidates = defaultdict(float)
    for (w1, w2), count in bigram_freq.items():
        if w1 == word:
            # Filter out punctuation
            if w2 not in string.punctuation:
                candidates[w2] = count / word_freq[w1]
    
    sorted_preds = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return sorted_preds

# Your existing sentence generation
def generate_sentence_from_phrase(start_phrase, max_len=10):
    tokens = start_phrase.strip().lower().split()
    if not tokens:
        return "Please enter a valid phrase."

    sentence = tokens[:]
    current_word = tokens[-1]

    for _ in range(max_len - len(tokens)):
        next_words = get_top_predictions(current_word, top_n=1)
        if not next_words:
            break
        current_word = next_words[0][0]
        sentence.append(current_word)

    return ' '.join(sentence)

# Flask route (no changes needed)
@app.route('/', methods=['GET', 'POST'])
def index():
    predictions = []
    generated_sentence = ""
    input_phrase = ""

    if request.method == 'POST':
        input_phrase = request.form['word'].strip().lower()
        last_word = input_phrase.split()[-1] if input_phrase else ""

        if last_word in word_freq:
            predictions = get_top_predictions(last_word)
            generated_sentence = generate_sentence_from_phrase(input_phrase)
        else:
            generated_sentence = "Last word not found in corpus. Try a common phrase like 'i like' or 'the movie'."

    return render_template('index.html', word=input_phrase, predictions=predictions, sentence=generated_sentence)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

