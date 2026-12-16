function [A,B, filler] = hogsvd(T,r,pi_val)
    if nargin < 3
        pi_val = 0.001;
    end
    k = size(T,3);
    n = size(T,1);
    A_list = cell(1, k);
    for i = 1:k
        A_list{i} = T(:, :, i);
    end

    % Regularized HO-GSVD (Kempf, Goulart & Duncan 2022, arXiv:2102.09822):
    % D_i = M_i + pi * sum_j M_j, so each D_i is invertible on the shared
    % subspace even when the individual M_i are rank deficient.
    M_bar = zeros(n,n);
    for i = 1:k
        M_bar = M_bar + A_list{i};
    end
    D_list = cell(1,k);
    for i = 1:k
        D_list{i} = A_list{i} + pi_val * M_bar;
    end

    % form S = 1/(k(k-1)) sum_{i<j} (D_i D_j^+ + D_j D_i^+).
    % pinv, not inv: D_i is singular outside the shared rank-r subspace.
    % Each pinv(D_i) is computed once and reused in the pair loop.
    Dpinv_list = cell(1,k);
    for i = 1:k
        Dpinv_list{i} = pinv(D_list{i});
    end
    S = zeros(n,n);
    for i = 1:k
        for j = i+1:k
            D_i = D_list{i};
            D_j = D_list{j};
            S = S+ 1/(k*(k-1))*(D_i*Dpinv_list{j}+ D_j*Dpinv_list{i});
        end
    end

    [eVec, eVal] = eig(S);
    % S is not symmetric in general: keep the real part and sort
    % explicitly; A is the eigenvectors of the r largest eigenvalues.
    [~, idx] = sort(real(diag(eVal)), 'descend');
    A = real(eVec(:,idx(1:r)));

    Ainv = pinv(A);
    % (A^T)^+ = (A^+)^T
    AinvT = Ainv';
    B = zeros(k,r);
    for i = 1:k
        B(i,:)= diag(Ainv*A_list{i}*AinvT);
    end
    filler = S;
end
