function run_matlab_fits(idx, out_dir)
% Reconstruction error, MATLAB side: fits Tensorlab NLS with random, SVD
% and Jennrich initialisation (rank 60) 20 times each on ONE of the 18
% sample sizes and saves every fit to
% <out_dir>/fits_<method>_N<idx>.mat (As: p x r x reps, Bs: k x r x reps,
% tm: runtimes). Repeat rep is seeded with rng(10000*idx + 100*m + rep),
% m = 1, 2, 3 for the three methods. Skips files already saved.
%
%   matlab -batch "run_matlab_fits(<N_idx 0-17>)"
%
% Needs Tensorlab 2016-03-28: set the TENSORLAB_PATH environment variable
% or edit the default below.

HERE = fileparts(mfilename('fullpath'));
if nargin < 2, out_dir = fullfile(HERE, 'results', 'fits'); end
tensorlab = getenv('TENSORLAB_PATH');
if isempty(tensorlab), tensorlab = fullfile(getenv('HOME'), 'MATLAB', 'tensorlab_2016-03-28'); end
BENCHMARKS = fullfile(HERE, '..', '..', '..');
addpath(tensorlab);
addpath(fullfile(BENCHMARKS, 'methods'));
addpath(fullfile(BENCHMARKS, '..', 'applications', 'MNIST', 'comparison_methods'));

R = 60; N_REPS = 20;
METHODS = {'tensorlab_nls', 'tensorlab_nls_svdinit', 'tensorlab_nls_jennrichinit'};

d = load(fullfile(HERE, '..', 'data', 'trials', sprintf('trial_N%d.mat', idx)));
T = d.T;
if ~isfolder(out_dir), mkdir(out_dir); end
for m = 1:numel(METHODS)
    f = fullfile(out_dir, sprintf('fits_%s_N%d.mat', METHODS{m}, idx));
    if isfile(f), continue, end
    fh = str2func(METHODS{m});
    As = zeros(size(T, 1), R, N_REPS); Bs = zeros(size(T, 3), R, N_REPS); tm = zeros(N_REPS, 1);
    for rep = 1:N_REPS
        rng(10000*idx + 100*m + rep - 1);
        tic; [A, B, ~] = fh(T, R); tm(rep) = toc;
        As(:, :, rep) = A; Bs(:, :, rep) = B;
        fprintf('N_idx=%d %s rep %d: %.1fs\n', idx, METHODS{m}, rep - 1, tm(rep));
    end
    save(f, 'As', 'Bs', 'tm');
end
end
