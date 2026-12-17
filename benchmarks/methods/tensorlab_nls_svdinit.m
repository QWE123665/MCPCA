function [A,B,filler] = tensorlab_nls_svdinit(T, r)
    % Same as tensorlab_nls.m, but warm-starts the 'u' variable with
    % svd_ortho's own A estimate instead of randn(n,r) -- tests whether a
    % structured initial guess helps NLS converge to a better optimum
    % than its default random init.
    n  = size(T,1);
    k = size(T,3);
    [A0, ~, ~] = svd_ortho(T, r);
    model=struct;
    model.variables.u = A0;
    model.variables.v = randn(k,r);
    model.factors.U='u';
    model.factors.V='v';
    model.factorizations.myfac.data = T;
    model.factorizations.myfac.cpd={'U','U','V'};
    sol = ccpd_nls(model);
    A = sol{1};
    B = sol{2}.* vecnorm(A).^2;
    A = A./vecnorm(A);
    filler = [];
end
