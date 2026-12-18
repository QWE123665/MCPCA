function run_matlab_methods(idx, out_dir, n_reps)
% Sample complexity, MATLAB side: Tensorlab NLS (ccpd_nls) with random,
% SVD and Jennrich initialisation, and Tensorlab MINF (ccpd_minf), on ONE of
% the 18 sample sizes (one SLURM array task), 20 repeats each, rank r=60. Scores
% each fit by Ascore against the true A.
%
% Every call is seeded with rng(seed(N_idx, method, rep)), the same seed
% scheme as run_python_methods.py, so reruns give identical fits.
% Appends to <out_dir>/matlab_N<idx>.csv (N_idx,N,method,rep,time,ascore);
% resumable, skips (method, rep) rows already written.
%
%   matlab -batch "run_matlab_methods(<N_idx 0-17>)"
%   matlab -batch "run_matlab_methods(<N_idx>, '<out_dir>', <n_reps>)"
%
% Needs Tensorlab 2016-03-28: set the TENSORLAB_PATH environment variable
% or edit the default below.

HERE = fileparts(mfilename('fullpath'));
if nargin < 2 || isempty(out_dir), out_dir = fullfile(HERE, 'results', 'raw'); end
if nargin < 3, n_reps = 20; end
tensorlab = getenv('TENSORLAB_PATH');
if isempty(tensorlab), tensorlab = fullfile(getenv('HOME'), 'MATLAB', 'tensorlab_2016-03-28'); end
BENCHMARKS = fullfile(HERE, '..', '..', '..');
addpath(tensorlab);
addpath(fullfile(BENCHMARKS, 'methods'));                                   % ascore.m, NLS warm starts
addpath(fullfile(BENCHMARKS, '..', 'applications', 'MNIST', 'comparison_methods'));  % tensorlab_nls.m, tensorlab_minf.m

R = 60;
% Same list (and order) as ALL_METHODS in run_python_methods.py; position sets the seed.
ALL_METHODS = {'MCPCA', 'ALS', 'Jennrich', 'PCA/SVD', 'HOGSVD', 'FFDIAG-nonortho', 'QRJ1D', ...
               'PCA-STACK', 'PCA-C', ...
               'tensorlab_nls', 'tensorlab_minf', 'tensorlab_nls_svdinit', 'tensorlab_nls_jennrichinit'};
METHODS = ALL_METHODS(10:13);

d = load(fullfile(HERE, '..', 'data', 'trials', sprintf('trial_N%d.mat', idx)));
T = d.T; A_true = d.A_true; N = double(d.N);

if ~isfolder(out_dir), mkdir(out_dir); end
out_csv = fullfile(out_dir, sprintf('matlab_N%d.csv', idx));
done = {};
if isfile(out_csv)
    prev = readtable(out_csv, 'Delimiter', ',');
    done = strcat(prev.method, '_', string(prev.rep));
end
fid = fopen(out_csv, 'a');
if isempty(done), fprintf(fid, 'N_idx,N,method,rep,time,ascore\n'); end

for m = 1:numel(METHODS)
    name = METHODS{m};
    fh = str2func(name);
    for rep = 0:n_reps-1
        if any(done == string(sprintf('%s_%d', name, rep))), continue, end
        rng(10000*idx + 100*(find(strcmp(ALL_METHODS, name)) - 1) + rep);
        tic; [A_hat, ~, ~] = fh(T, R); elapsed = toc;
        score = ascore(A_true, A_hat);
        fprintf(fid, '%d,%d,%s,%d,%.6f,%.6f\n', idx, N, name, rep, elapsed, score);
        fprintf('N_idx=%d %s rep %d: ascore=%.5f, %.1fs\n', idx, name, rep, score, elapsed);
    end
end
fclose(fid);
end
