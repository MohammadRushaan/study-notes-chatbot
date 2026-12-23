""" Shows which words dominate the first sentence"""

from collections import Counter

docs = ["Brown Brown fox quick dog",
        "lazy dog jump quickly",
        "bright fox and quick dog"]

tokens = [d.split() for d in docs]
tf0 = Counter(tokens[0])

print(tf0.most_common(3))

""" """

from math import log

df = Counter(w for t in tokens for w in set(t)) # Counting in how many documents each token appears

idf = {w:1+log((len(tokens)+1)/(c+1)) for w,c in df.items()} # Smooth inverse document freq formula

top = sorted(idf, key = lambda w: (-idf[w], w)) [:3] # Sorting by strongest idf values and then alphabetically

print([(w, round(idf[w], 2)) for w in top]) # Shows rare terms across corpus

""" Document scoring for query by summing term freq * idf for matching word"""

q = "brown fox".split() # query terms list

tfs = [Counter(t) for t in tokens] # counter list  for each doc

scores = [(i, sum(idf.get(w,0) * tf.get(w,0) for w in q )) for i,tf in enumerate(tfs)] # sums idf*term freq

top = sorted(scores, key =lambda x: (-x[1], x[0]))[:3] # sorting by descending score then by index gives detrministic ranking

print([(i, round(s, 2)) for i,s in top]) # tuples showijg document indices with tf idf match

""" Filtering noise by filtering stop words and recompute rarity"""

stop = {"and"} # noise words to remove from calc

tokens = [[ w for w in t if w not in stop] for t in tokens]

df = Counter(w for t in tokens for w in set(t))

idf = {w:1+log((len(tokens)+1)/(c+1)) for w,c in df.items()} 

top = sorted(idf, key = lambda w: (-idf[w], w)) [:3]

print([(w, round(idf[w], 2)) for w in top])

""" Top K search"""
k = 2

q = "lazy dog".split()

tfs = [Counter(t) for t in tokens] 

scores = [(i, sum(idf.get(w,0) * tf.get(w,0) for w in q )) for i,tf in enumerate(tfs)] 

top = sorted(scores, key =lambda x: (-x[1], x[0]))[:k]

print([(i, round(s, 2)) for i,s in top])