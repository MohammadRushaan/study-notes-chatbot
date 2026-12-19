from itertools import batched

data : list[int] = [1,2,3,4,5,6,7,8,9]

batch: batched = batched(data, n=3) # n determines bacth size

print(batch) # returns Object reference 

print(next(batch)) #  prints batch 1

print(list(batch)) # grouped list of batch