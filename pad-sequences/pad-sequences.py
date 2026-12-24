import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = 0 for an empty batch. Otherwise use max_len or, if omitted, the longest sequence length.
    """
    # Your code here
    if not seqs:
        return np.zeros((0,0),dtype=int)
    elif max_len is None :
        max = 0
        for i in seqs:
            if len(i) > max:
                max = len(i)
        for list in seqs:
            if len(list) != max:
                for _ in range(max-len(list)):
                    list.append(pad_value)
    else:
        for list in seqs:
            if len(list) < max_len:
                for _ in range(max_len-len(list)):
                    list.append(pad_value)
            elif len(list) > max_len:
                for _ in range(len(list)-max_len):
                    del list[-1]
    return np.asarray(seqs,dtype=int)