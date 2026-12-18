"""Option parsing and Khatri-Rao helpers for the subspace power method.

Adapted from python/utils.py in the SPM repository by Joao M. Pereira and Joe Kileel,
https://github.com/joaompereira/SPM (MIT License, Copyright (c) 2022 Joao M
Pereira, Joe Kileel; the full notice is in this package's LICENSE).
"""
import numpy as np
from argparse import Namespace
from scipy.linalg import lapack
from ._compile import compiler_decorator, norm

pos = lambda x: x>0
isbool = lambda x: isinstance(x, bool)

def option_parser(kwargs, *args):

    opts = {}
    for option_name, default_val, test in args:
        val = kwargs.get(option_name, default_val)
        assert isinstance(option_name, str), f'{repr(option_name)} is not a valid string'
        if test is not None:
            assert test(val), f'Test failed for option {option_name}'
        opts[option_name] = val

    return Namespace(**opts)

@compiler_decorator
def khatri_rao_product(A, B):
    k = A.shape[1]

    AB = A.reshape((-1,1,k)) * B.reshape((1,-1,k))

    return AB.reshape((-1, k))

@compiler_decorator
def khatri_rao_power(A, n):
    if n == 1:
        return A
    elif n == 2:
        return khatri_rao_product(A, A)
    else:
        n2 = n // 2
        An = khatri_rao_power(A, n2)
        if n % 2:
            An = khatri_rao_product(An, khatri_rao_product(An, A))
        else:
            An = khatri_rao_product(An, An)
        return An


def generate_lowrank_tensor(X, n, lbd = None):

    d, k = X.shape
    if lbd is None:
        lbd = np.ones((1, k))

    assert n == abs(round(n - 1)) + 1, f'The input {n} is not a positive integer.'

    if n == 1:
        return np.dot(X, lbd)

    n2 = n // 2
    X_pow = khatri_rao_power(X, n2)
    if n % 2:
        X_pow1 = khatri_rao_product(X_pow, X)
    else:
        X_pow1 = X_pow
    X_pow1 = X_pow1 * lbd.reshape(1, k)
    out = np.dot(X_pow1, X_pow.T)
    return out.reshape([d]*n)


def dormqr(side, transpose, qr, tau, a, overwrite_c=0):
    lwork = lapack.dormqr(side, transpose, qr, tau, a, -1, overwrite_c)[1][0]
    return lapack.dormqr(side, transpose, qr, tau, a, lwork, overwrite_c)
