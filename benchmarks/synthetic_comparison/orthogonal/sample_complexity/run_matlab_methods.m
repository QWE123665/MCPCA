function run_matlab_methods(idx)
% Orthogonal A, sample complexity (Supplementary Figure S2C), MATLAB side.
% Fits the five Tensorlab methods (NLS, MINF, ALS, NLS SVD-init,
% NLS Jennrich-init) at r=60 to data/trials/trial_N<idx>.mat, 20 repeats
% each. Writes results/raw/matlab_results_N<idx>.csv (N_idx, N, method,
% rep, time, ascore). Resumable: (method, rep) pairs already in that file
% are skipped.
%
%   matlab -batch "run_matlab_methods(<N_idx 0-17>)"
%
% Set the TENSORLAB_PATH environment variable to a Tensorlab 2016-03-28 install.

HERE = fileparts(mfilename('fullpath'));
addpath(getenv('TENSORLAB_PATH'));
addpath(fullfile(HERE, '..', '..', '..', 'methods'));   % ascore.m, tensorlab_nls_*init.m
addpath(fullfile(HERE, '..', '..', '..', '..', 'applications', 'MNIST', 'comparison_methods'));

N_REPS = 20;
R = 60;
METHODS = {'tensorlab_nls', 'tensorlab_minf', 'tensorlab_als', ...
           'tensorlab_nls_svdinit', 'tensorlab_nls_jennrichinit'};

data = load(fullfile(HERE, 'data', 'trials', sprintf('trial_N%d.mat', idx)));
T = data.T;
A_true = data.A_true;
N = double(data.N);

RAW_DIR = fullfile(HERE, 'results', 'raw');
if ~isfolder(RAW_DIR)
    mkdir(RAW_DIR);
end
out_csv = fullfile(RAW_DIR, sprintf('matlab_results_N%d.csv', idx));

done = {};
if isfile(out_csv)
    prev = readtable(out_csv, 'TextType', 'char');
    for i = 1:height(prev)
        done{end+1} = sprintf('%s_%d', prev.method{i}, prev.rep(i)); %#ok<AGROW>
    end
end
fid = fopen(out_csv, 'a');
if isempty(done)
    fprintf(fid, 'N_idx,N,method,rep,time,ascore\n');
end
for m = 1:numel(METHODS)
    name = METHODS{m};
    fit = str2func(name);
    for rep = 0:N_REPS-1
        if any(strcmp(done, sprintf('%s_%d', name, rep)))
            continue
        end
        tic;
        [A_hat, ~, ~] = fit(T, R);
        elapsed = toc;
        score = ascore(A_true, A_hat);
        fprintf(fid, '%d,%d,%s,%d,%.6f,%.6f\n', idx, N, name, rep, elapsed, score);
        fprintf('  %s rep %d: ascore=%.5f time=%.2fs\n', name, rep, score, elapsed);
    end
end
fclose(fid);
end
