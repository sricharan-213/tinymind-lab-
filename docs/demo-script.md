# 60-second demo script — TinyMind Lab

Open the Prediction Lab. Keep the prompt "First Citizen:" on screen.

**0-10s — the question**
"TinyMind is a tiny language model I built from scratch. The question
is: how does it decide what comes next? This screen shows its answer."

**10-30s — the prediction chart**
"For the prompt 'First Citizen:', here are its top 5 guesses for the
next character, with probabilities. The most likely is a newline —
Shakespeare starts a new line after a speaker's name. That is not a
guess from nowhere; it is the model's output layer after reading the
whole prompt."

**30-45s — generate one character**
"Now I press Generate one character. It samples one character from
that distribution and appends it. Watch the chart change — the model
now reads the longer prompt and makes a new prediction. Press it a
few times and you can watch a line of Shakespeare grow, one decision
at a time."

**45-55s — temperature**
"Move the temperature slider. The prompt and the weights do not
change — only the probabilities flatten or sharpen. Low temperature
is careful, high temperature is creative. That is the whole trick:
the model only ever predicts the next character."

**55-60s — close**
"Below, the attention heatmap shows which earlier characters each
position looks at. The full training results, loss curves and
evaluation against unigram, bigram and trigram baselines are on the Training results page."
