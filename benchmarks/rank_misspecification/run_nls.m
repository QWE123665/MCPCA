function run_nls()
% Tensorlab NLS (ccpd_nls, via tensorlab_nls.m in
% applications/MNIST/comparison_methods) on every trial in data/trials/
% at r_fit = 20:2:40. Saves A_hat and the runtime of each fit to
% results/matlab_nls_raw/Ahat_r<r_fit>_t<trial>.mat; merge_and_score.py
% scores them. Each fit is seeded with rng(100*trial + r_fit), the same seed
% run_python_methods.py uses, so reruns give identical fits. Resumable:
% skips fits whose output file exists.
%
%   matlab -batch "run_nls"
%
% Needs Tensorlab 2016-03-28: set the TENSORLAB_PATH environment variable to its
% folder, or install it at ~/MATLAB/tensorlab_2016-03-28.

TENSORLAB_PATH = getenv('TENSORLAB_PATH');
if isempty(TENSORLAB_PATH), TENSORLAB_PATH = fullfile(getenv('HOME'), 'MATLAB', 'tensorlab_2016-03-28'); end
if ~isfolder(TENSORLAB_PATH)
    error('Tensorlab not found at %s; set TENSORLAB_PATH to your Tensorlab 2016-03-28 folder.', TENSORLAB_PATH);
end
HERE = fileparts(mfilename('fullpath'));
addpath(TENSORLAB_PATH);
addpath(fullfile(HERE, '..', '..', 'applications', 'MNIST', 'comparison_methods'));

TRIALS_DIR = fullfile(HERE, 'data', 'trials');
OUT_DIR = fullfile(HERE, 'results', 'matlab_nls_raw');
if ~isfolder(OUT_DIR)
    mkdir(OUT_DIR);
end

R_FITS = 20:2:40;
N_TRIALS = 50;

t0 = tic;
n_done = 0;
n_total = numel(R_FITS) * N_TRIALS;
for ti = 0:N_TRIALS-1
    trial_path = fullfile(TRIALS_DIR, sprintf('trial_%d.mat', ti));
    d = [];  % lazy-load only if this trial has work to do
    for r_fit = R_FITS
        out_path = fullfile(OUT_DIR, sprintf('Ahat_r%d_t%d.mat', r_fit, ti));
        if isfile(out_path)
            n_done = n_done + 1;
            continue
        end
        if isempty(d)
            d = load(trial_path);
        end
        rng(100*ti + r_fit, 'twister');
        tic;
        [A_hat, ~, ~] = tensorlab_nls(d.T, r_fit);
        elapsed = toc;
        save(out_path, 'A_hat', 'elapsed');
        n_done = n_done + 1;
        fprintf('r_fit=%d trial=%d: %.2fs (%d/%d, %.1fs elapsed total)\n', ...
            r_fit, ti, elapsed, n_done, n_total, toc(t0));
    end
end
fprintf('DONE_NLS\n');
end
