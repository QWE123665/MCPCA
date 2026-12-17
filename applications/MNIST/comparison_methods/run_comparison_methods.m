% Runs HOGSVD, Jennrich, SVD, PCA-STACK, FFDIAG (ortho + non-ortho),
% QRJ1D, and (if Tensorlab is available) ALS/NLS/MINF on the MNIST
% digit-blend covariance tensor at rank 18, saving each method's (A, B)
% to result_<method>.mat for make_figures.py.
%
% Before running:
%   1. Run ../mnist_mcpca_rank18.ipynb; it writes MNIST_cov_tensor.mat here.
%   2. For ALS/NLS/MINF, download Tensorlab (https://www.tensorlab.net/) and
%      set the environment variable TENSORLAB_PATH to its folder. Without it
%      those three methods are skipped with a warning.
%
% Run from this folder:  matlab -batch run_comparison_methods

TENSORLAB_PATH = getenv('TENSORLAB_PATH');
rng(1, 'twister');

addpath(pwd);
if ~isempty(TENSORLAB_PATH) && exist(TENSORLAB_PATH, 'dir')
    addpath(TENSORLAB_PATH);
end

load('MNIST_cov_tensor.mat', 'T');  % T: (784, 784, 3)
r = 18;
p = size(T, 1);
k = size(T, 3);
fprintf('Loaded T: %dx%dx%d, running every method at rank %d\n', p, p, k, r);

% ---- rank-aware methods: call directly with r ----

fprintf('hogsvd...\n');
[A, B, ~] = hogsvd(T, r);
save('result_hogsvd.mat', 'A', 'B');

fprintf('jennrich...\n');
[A, B, ~] = jennrich_21(T, r);
save('result_jennrich.mat', 'A', 'B');

fprintf('svd_ortho...\n');
[A, B, ~] = svd_ortho(T, r);
save('result_svd.mat', 'A', 'B');

fprintf('pca_stack (pca_u)...\n');
[A, B, ~] = pca_u(T, r);
save('result_pca_stack.mat', 'A', 'B');

% ---- full-rank-only methods: compute full diagonalizer, then keep the
%      top-r components by total |loading| across contexts ----

fprintf('ffdiag_ortho...\n');
[A_full, B_full, ~] = ffdiag_ortho(T);
[A, B] = truncate_to_rank(A_full, B_full, r);
save('result_ffdiag_ortho.mat', 'A', 'B');

fprintf('ffdiag_nonortho...\n');
[A_full, B_full, ~] = ffdiag_nonortho(T);
[A, B] = truncate_to_rank(A_full, B_full, r);
save('result_ffdiag_nonortho.mat', 'A', 'B');

fprintf('qrj1d...\n');
[A_full, B_full, ~] = qrj1d(T);
[A, B] = truncate_to_rank(A_full, B_full, r);
save('result_qrj1d.mat', 'A', 'B');

% ---- Tensorlab-dependent methods (need TENSORLAB_PATH set above) ----

if exist('cpd_als', 'file')
    fprintf('tensorlab_als...\n');
    [A, B, ~] = tensorlab_als(T, r);
    save('result_tensorlab_als.mat', 'A', 'B');

    fprintf('tensorlab_nls...\n');
    [A, B, ~] = tensorlab_nls(T, r);
    save('result_tensorlab_nls.mat', 'A', 'B');

    fprintf('tensorlab_minf...\n');
    [A, B, ~] = tensorlab_minf(T, r);
    save('result_tensorlab_minf.mat', 'A', 'B');
else
    warning('Tensorlab not found -- skipped ALS/NLS/MINF. Set TENSORLAB_PATH and rerun.');
end

fprintf('Saved result_*.mat in this folder.\n');

% ---- local functions (must come after all script code in a MATLAB script) ----

function [A_r, B_r] = truncate_to_rank(A_full, B_full, r)
    % A_full: (p, p), B_full: (k, p) -- keep the r columns of A_full
    % (and matching columns of B_full) with the largest total absolute
    % loading across all k contexts.
    importance = sum(abs(B_full), 1);  % (1, p)
    [~, order] = sort(importance, 'descend');
    keep = order(1:r);
    A_r = A_full(:, keep);
    B_r = B_full(:, keep);
end
