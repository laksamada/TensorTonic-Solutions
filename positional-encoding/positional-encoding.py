import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    pos = np.arange(seq_len).reshape(-1,1)
    i = np.arange((d_model+1)//2)
    freq = np.pow(base,2*i/d_model).reshape(1,-1)
    broad = pos / freq 
    slice = np.zeros((seq_len,d_model))
    slice[:,0::2] = np.sin(broad)
    slice[:,1::2] = np.cos(broad[:,:d_model//2])
    return slice
    