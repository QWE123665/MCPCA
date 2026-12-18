function run_matlab_methods(task, out_dir)
% p, k, r sweep, MATLAB side: Tensorlab NLS (ccpd_nls) with random, SVD and
% Jennrich initialisation, Tensorlab MINF (ccpd_minf) and Tensorlab ALS
% (cpd_als) on ONE (sweep, value) point (one SLURM array task), at the true
% rank, on the 40 tensors run_python_methods.py saved for that point. Scores
% each fit by Ascore against the true A.
%
% Appends to <out_dir>/results_matlab_<sweep>_<value>.csv
% (sweep,value,method,trial,time,ascore); resumable, skips (method, trial)
% rows already written.
%
%   matlab -batch "run_matlab_methods(<task 0-32>)"
%   matlab -batch "run_matlab_methods(<task>, '<out_dir>')"
%
% Needs Tensorlab 2016-03-28: set the TENSORLAB_PATH environment variable
% or edit the default below.

HERE = fileparts(mfilename('fullpath'));
if nargin < 2 || isempty(out_dir), out_dir = fullfile(HERE, 'results', 'raw'); end
tensorlab = getenv('TENSORLAB_PATH');
if isempty(tensorlab), tensorlab = fullfile(getenv('HOME'), 'MATLAB', 'tensorlab_2016-03-28'); end
BENCHMARKS = fullfile(HERE, '..', '..');
addpath(tensorlab);
addpath(fullfile(BENCHMARKS, 'methods'));                                   % ascore.m, NLS warm starts
addpath(fullfile(BENCHMARKS, '..', 'applications', 'MNIST', 'comparison_methods'));  % tensorlab_nls.m, _minf.m, _als.m

% Same task -> (sweep, value) order as ALL_POINTS in run_python_methods.py.
SWEEP = [repmat({'p'}, 1, 10), repmat({'k'}, 1, 11), repmat({'r'}, 1, 12)];
VALUE = [60 80 100 125 150 200 250 300 350 400, ...
         10 20 35 50 75 100 150 200 300 400 800, ...
         10 15 20 25 30 40 50 60 70 80 90 100];
sweep = SWEEP{task + 1};
value = VALUE(task + 1);

% CSV method name -> MATLAB function
METHODS = {'tensorlab_nls', 'tensorlab_nls'; 'tensorlab_minf', 'tensorlab_minf'; 'ALS', 'tensorlab_als'; ...
           'tensorlab_nls_svdinit', 'tensorlab_nls_svdinit'; 'tensorlab_nls_jennrichinit', 'tensorlab_nls_jennrichinit'};

d = load(fullfile(out_dir, sprintf('tensors_%s_%d.mat', sweep, value)));
n_trials = size(d.T, 1);
r = double(d.r);

out_csv = fullfile(out_dir, sprintf('results_matlab_%s_%d.csv', sweep, value));
done = strings(0);
if isfile(out_csv)
    prev = readtable(out_csv, 'Delimiter', ',');
    done = strcat(string(prev.method), '_', string(prev.trial));
end
fid = fopen(out_csv, 'a');
if isempty(done), fprintf(fid, 'sweep,value,method,trial,time,ascore\n'); end

for m = 1:size(METHODS, 1)
    name = METHODS{m, 1};
    fh = str2func(METHODS{m, 2});
    for trial = 0:n_trials-1
        if any(done == string(sprintf('%s_%d', name, trial))), continue, end
        T = double(squeeze(d.T(trial + 1, :, :, :)));
        A_true = double(squeeze(d.A_true(trial + 1, :, :)));
        tic; [A_hat, ~, ~] = fh(T, r); elapsed = toc;
        score = ascore(A_true, A_hat);
        fprintf(fid, '%s,%d,%s,%d,%.6f,%.6f\n', sweep, value, name, trial, elapsed, score);
        fprintf('%s=%d %s trial %d: ascore=%.5f, %.1fs\n', sweep, value, name, trial, score, elapsed);
    end
end
fclose(fid);
end
