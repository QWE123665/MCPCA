function run_matlab_methods(trial)
% Orthogonal A, Ascore vs runtime (Supplementary Figure S2B), MATLAB side.
% Fits the five Tensorlab methods (NLS, MINF, ALS, NLS SVD-init,
% NLS Jennrich-init) at r=60 on data/trials/tensor_trial<trial>.mat, the
% tensor run_python_methods.py saved for the same trial. Writes
% results/raw/results_matlab_trial<trial>.csv (method, trial, time, ascore).
% Resumable: methods already in that file are skipped.
%
%   matlab -batch "run_matlab_methods(<trial 0-39>)"
%
% Set the TENSORLAB_PATH environment variable to a Tensorlab 2016-03-28 install.

HERE = fileparts(mfilename('fullpath'));
addpath(getenv('TENSORLAB_PATH'));
addpath(fullfile(HERE, '..', '..', '..', 'methods'));   % ascore.m, tensorlab_nls_*init.m
addpath(fullfile(HERE, '..', '..', '..', '..', 'applications', 'MNIST', 'comparison_methods'));

data = load(fullfile(HERE, 'data', 'trials', sprintf('tensor_trial%d.mat', trial)));
r = double(data.r);
T = double(data.T);
A_true = double(data.A_true);

RAW_DIR = fullfile(HERE, 'results', 'raw');
if ~isfolder(RAW_DIR)
    mkdir(RAW_DIR);
end
out_csv = fullfile(RAW_DIR, sprintf('results_matlab_trial%d.csv', trial));

METHODS = {'tensorlab_nls', 'tensorlab_minf', 'tensorlab_als', ...
           'tensorlab_nls_svdinit', 'tensorlab_nls_jennrichinit'};

done = {};
if isfile(out_csv)
    prev = readtable(out_csv, 'TextType', 'char');
    done = prev.method;
end
fid = fopen(out_csv, 'a');
if isempty(done)
    fprintf(fid, 'method,trial,time,ascore\n');
end
for m = 1:numel(METHODS)
    name = METHODS{m};
    if any(strcmp(done, name))
        continue
    end
    fit = str2func(name);
    tic;
    [A_hat, ~, ~] = fit(T, r);
    elapsed = toc;
    score = ascore(A_true, A_hat);
    fprintf(fid, '%s,%d,%.6f,%.6f\n', name, trial, elapsed, score);
    fprintf('  %s: ascore=%.5f time=%.2fs\n', name, score, elapsed);
end
fclose(fid);
end
